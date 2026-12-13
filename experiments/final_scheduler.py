"""Final-run scheduler (seeds 3-7, FROZEN_CONFIG.json final_protocol). Every heavy step runs through the CPU guard
(research/common/cpu_guard.py, --mode shared), at most 3 of my jobs at once, each with D3_NJOBS = 2 workers
(OMP/MKL/OPENBLAS threads 1, torch threads 1). Resumable: a task is skipped if its output exists; jobs still
running from a previous scheduler instance are recognised by their guard tag (from the running processes' command
lines, not from the guard registry, so a reused pid after a reboot is not mistaken for a job).
Interruption safety (added 2026-12-12 during the run; results unchanged): every job runs with D3_RESUME=1, i.e.
with the checkpoints and the job cache of final_resume.py, so a task that was interrupted (reboot, power loss,
killed process) continues from its last checkpoint when it is launched again. A task that ends without its output
is relaunched (resuming) up to MAX_RETRY times before it counts as failed; a job of a previous scheduler instance
that ends without output is requeued in the same way. Only one scheduler runs at a time (lock file
results/final/scheduler.lock with the pid). Task logs and, with --log, the scheduler log are appended, never
overwritten. Start it detached from any terminal or session with experiments/start_final_detached.ps1.
Before anything is launched, a preflight imports the job dependencies in the job environment and the scheduler
exits if that fails; three tasks in a row that fail within 60 s also stop it (no retries are burnt on a broken
environment).
Budget: after every finished job the summed job time (guard history) plus the estimate of the remaining tasks
(scaled by the measured/estimated ratio of the finished ones) is logged; if this projection exceeds PAUSE_JOB_H
(28 job-h) no new task is launched (the running ones finish) and the scheduler stops with "PAUSED".
Run from research/:
  .venv/Scripts/python.exe -E D3_causal_rl/experiments/final_scheduler.py --log D3_causal_rl/results/final_scheduler_log.txt
  --smoke: pipeline check on development seed 0 with tiny sizes in $D3_SMOKE_DIR (tags d3_fsmoke_*)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

from scheduler import ENV, GUARD, PY, RESEARCH

SMOKE = "--smoke" in sys.argv
D3 = RESEARCH / "D3_causal_rl"
DEV_RES = D3 / "results"
FROZEN = json.loads((DEV_RES / "FROZEN_CONFIG.json").read_text(encoding="utf-8"))
assert FROZEN["status"].startswith("FROZEN")
RUN = "D3_causal_rl/experiments/final_run.py"
AGG = "D3_causal_rl/experiments/final_aggregate.py"
MAX_JOBS = 3
MAX_RETRY = 2
LOGF = None
if "--log" in sys.argv:
    LOGF = open(RESEARCH / sys.argv[sys.argv.index("--log") + 1], "a", encoding="utf-8")
PAUSE_JOB_H = 28.0
VARIANTS = ["P-scalar", "P-dec", "P-cm-M1", "P-cm-learned", "P-cm-oracle", "P-tucker"]
E7_MODELS = ["none", "d2_original", "perfect", "d2_refined_drift"]
GROUPS = (["P-scalar", "P-dec"], ["P-cm-M1", "P-cm-learned"], ["P-cm-oracle", "P-tucker"])
if SMOKE:
    FINAL = Path(os.environ["D3_SMOKE_DIR"])
    SEEDS = [0]
    PFX = "d3_fsmoke_"
    EXTRA = ["--smoke"]
else:
    FINAL = DEV_RES / "final"
    SEEDS = list(FROZEN["final_seeds"])
    PFX = "d3_final_"
    EXTRA = []
LOGS = FINAL / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
JOB_ENV = dict(ENV, D3_SMOKE_DIR=str(FINAL)) if SMOKE else dict(ENV)
JOB_ENV["D3_RESUME"] = "1"
LOCK = FINAL / "scheduler.lock"

# estimated job-seconds per task (development wall times, 2 workers; FROZEN_CONFIG final_run_estimate_job_h)
EST = {"e3": 1140, "e2": 620, "e4": 630, "e4eval": 300, "e5": 450, "kstep": 720, "e6": 5470, "e7": 800,
       "e7eval": 640, "hoa": 1320, "hob": 680}


def ex(*names):
    return lambda: all((FINAL / n).exists() for n in names)


def e4m(v, s):
    return f"e4_runs/{v}_seed{s}/meta.json"


def e7m(m, s):
    return f"e7_runs/{m}_seed{s}/meta.json"


def T(kind, tag, args, ready, out, prio):
    return {"kind": kind, "tag": PFX + tag, "args": [str(x) for x in args], "ready": ready, "out": out, "prio": prio}


TASKS = (
    [T("e3", f"e3_s{s}", ["e3", s], ex("e6_config.json"), f"e3_seed{s}.json", 0) for s in SEEDS]
    + [T("e4", f"e4_P-cm-M1_s{s}", ["e4", "P-cm-M1", s], ex(f"e3_seed{s}.json"), e4m("P-cm-M1", s), 1) for s in SEEDS]
    + [T("e6", f"e6_s{s}", ["e6", s], ex(e4m("P-cm-M1", s)), f"e6_runs/seed{s}/log.json", 2) for s in SEEDS]
    + [T("e2", f"e2_s{s}", ["e2", s], ex("e6_config.json"), f"e2_meta_seed{s}.json", 3) for s in SEEDS]
    + [T("e4", f"e4_{v}_s{s}", ["e4", v, s], ex(f"e3_seed{s}.json"), e4m(v, s), 4)
       for s in SEEDS for v in VARIANTS if v != "P-cm-M1"]
    + [T("e7", f"e7_{m}_s{s}", ["e7", m, s], ex(e4m("P-cm-M1", s)), e7m(m, s), 5) for s in SEEDS for m in E7_MODELS]
    + [T("e4eval", f"e4eval_s{s}", ["e4eval", s], ex(*[e4m(v, s) for v in VARIANTS]),
         f"e4_eval_episodes_seed{s}.csv", 6) for s in SEEDS]
    + [T("hoa", f"hoa_s{s}", ["hoa", s], ex(*[e4m(v, s) for v in VARIANTS]), f"heldout_a_seed{s}_meta.json", 6)
       for s in SEEDS]
    + [T("e7eval", f"e7eval_s{s}", ["e7eval", s], ex(*[e7m(m, s) for m in E7_MODELS], e4m("P-cm-M1", s)),
         f"e7_eval_episodes_seed{s}.csv", 6) for s in SEEDS]
    + [T("hob", f"hob_s{s}", ["hob", s], ex(f"e6_runs/seed{s}/log.json", *[e7m(m, s) for m in E7_MODELS]),
         f"heldout_b_seed{s}_meta.json", 6) for s in SEEDS]
    + [T("e5", f"e5_{i}", ["e5", *vs], ex(*[e4m(v, s) for v in vs for s in SEEDS]), f"e5_part_{'_'.join(vs)}.json", 7)
       for i, vs in enumerate(GROUPS)]
    + [T("kstep", f"kstep_{i}", ["kstep", *vs], ex(*[e4m(v, s) for v in vs for s in SEEDS]),
         f"r12_kstep_part_{'_'.join(vs)}.json", 7) for i, vs in enumerate(GROUPS)]
)


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    if LOGF is not None:
        LOGF.write(line + "\n")
        LOGF.flush()


def guard_tags(prefix="d3_"):
    """Tags of the CPU-guard jobs that are running now (from process command lines)."""
    tags = set()
    for p in psutil.process_iter(["cmdline"]):
        c = p.info.get("cmdline") or []
        if any(str(x).endswith("cpu_guard.py") for x in c) and "--tag" in c:
            i = c.index("--tag")
            if i + 1 < len(c) and c[i + 1].startswith(prefix):
                tags.add(c[i + 1])
    return tags


def is_scheduler(pid):
    try:
        return pid != os.getpid() and any("final_scheduler.py" in x for x in psutil.Process(pid).cmdline())
    except (psutil.Error, ValueError):
        return False


def take_lock():
    if LOCK.exists():
        try:
            pid = int(LOCK.read_text(encoding="utf-8").split()[0])
        except (ValueError, IndexError):
            pid = -1
        if is_scheduler(pid):
            log(f"another final scheduler is running (pid {pid}); this one exits")
            sys.exit(0)
    LOCK.write_text(f"{os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')}\n", encoding="utf-8")


def drop_lock():
    try:
        if LOCK.read_text(encoding="utf-8").split()[0] == str(os.getpid()):
            LOCK.unlink()
    except (OSError, IndexError):
        pass


def job_seconds():
    """Summed elapsed time of my finished final-run jobs (guard history), by tag."""
    out = {}
    hist = RESEARCH / ".locks" / "history.jsonl"
    for ln in hist.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(ln)
        except Exception:
            continue
        if e.get("event") == "end" and str(e.get("tag", "")).startswith(PFX):
            out[e["tag"]] = out.get(e["tag"], 0.0) + float(e.get("elapsed_s", 0.0))
    return out


def projection(pending_kinds, running_kinds):
    js = job_seconds()
    done = sum(js.values())
    by_kind = {t["kind"]: [0.0, 0.0] for t in TASKS}
    for t in TASKS:
        if t["tag"] in js and (FINAL / t["out"]).exists():
            by_kind[t["kind"]][0] += js[t["tag"]]
            by_kind[t["kind"]][1] += EST[t["kind"]]
    tot_a = sum(v[0] for v in by_kind.values())
    tot_e = sum(v[1] for v in by_kind.values())
    glob = tot_a / tot_e if tot_e else 1.0

    def scale(k):
        a, e = by_kind[k]
        return a / e if e else glob
    rest = sum(EST[k] * scale(k) for k in pending_kinds) + sum(0.5 * EST[k] * scale(k) for k in running_kinds)
    return done / 3600, (done + rest) / 3600


def run_inline(args, name):
    with open(LOGS / f"{name}.log", "a", encoding="utf-8") as f:
        return subprocess.run([PY, "-E", *args], cwd=RESEARCH, env=JOB_ENV, stdout=f, stderr=subprocess.STDOUT).returncode


def preflight():
    code = (f"import sys; sys.path.insert(0, {str(D3 / 'experiments')!r}); import final_env; final_env.fix_user_site(); "
            "import numpy, pandas, scipy, torch, joblib, psutil, tensorly, dateutil, pytz")
    r = subprocess.run([PY, "-E", "-c", code], cwd=RESEARCH,
                       env=JOB_ENV, capture_output=True, text=True)
    if r.returncode != 0:
        log("PREFLIGHT FAILED: the job environment cannot import the dependencies; nothing launched. "
            + (r.stderr.strip().splitlines() or ["?"])[-1])
        return False
    return True


def main():
    take_lock()
    if not preflight():
        drop_lock()
        sys.exit(2)
    try:
        loop()
    finally:
        drop_lock()


def loop():
    if not (FINAL / "e6_config.json").exists():
        rc = run_inline([RUN, "setup", *EXTRA], "setup")
        log(f"setup rc={rc}")
    ext = {t for t in guard_tags() if t.startswith(PFX)}
    pending = [t for t in TASKS if not (FINAL / t["out"]).exists() and t["tag"] not in ext]
    ext_tasks = [t for t in TASKS if t["tag"] in ext and not (FINAL / t["out"]).exists()]
    retries = {}
    pending.sort(key=lambda t: t["prio"])
    log(f"start: {'SMOKE ' if SMOKE else ''}{len(TASKS)} tasks, {len(pending)} pending, running elsewhere: "
        f"{sorted(ext)}, output {FINAL}")
    running, failed, paused = {}, [], False
    fast_fails = 0
    t_start = time.time()
    while True:
        for tag, (p, t, f) in list(running.items()):
            if p.poll() is not None:
                f.close()
                ok = (FINAL / t["out"]).exists()
                running.pop(tag)
                fast_fails = fast_fails + 1 if not ok and time.time() - t["t_launch"] < 60 else 0
                if fast_fails >= 3:
                    paused = True
                    log("STOPPED: three tasks in a row failed within 60 s (environment problem?); no new task is "
                        "launched; fix the cause and start the scheduler again")
                if not ok:
                    if retries.get(tag, 0) < MAX_RETRY and fast_fails < 3:
                        retries[tag] = retries.get(tag, 0) + 1
                        pending.append(t)
                        pending.sort(key=lambda x: x["prio"])
                        log(f"requeued {tag} (retry {retries[tag]} of {MAX_RETRY}, resumes from its checkpoints)")
                    else:
                        failed.append(tag)
                d, pr = projection([x["kind"] for x in pending], [x[1]["kind"] for x in running.values()])
                log(f"finished {tag} rc={p.returncode} output={'ok' if ok else 'MISSING'}; "
                    f"job-h done {d:.2f}, projected total {pr:.1f}")
                if pr > PAUSE_JOB_H and not paused and not SMOKE:
                    paused = True
                    log(f"PAUSED: projected total {pr:.1f} job-h > {PAUSE_JOB_H}; no new task is launched")
        live = guard_tags()
        ext_alive = live & ext
        for t in list(ext_tasks):
            if t["tag"] not in live:
                ext_tasks.remove(t)
                if not (FINAL / t["out"]).exists():
                    retries[t["tag"]] = retries.get(t["tag"], 0) + 1
                    pending.append(t)
                    pending.sort(key=lambda x: x["prio"])
                    log(f"requeued {t['tag']}: the job of a previous scheduler ended without output")
        launched = False
        if not paused:
            for t in list(pending):
                if not t["ready"]():
                    continue
                if len(running) + len(ext_alive) >= MAX_JOBS or len(guard_tags()) >= MAX_JOBS:
                    break
                f = open(LOGS / f"{t['tag']}.log", "a", encoding="utf-8")
                f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} launch {t['tag']}\n")
                f.flush()
                p = subprocess.Popen([PY, "-E", GUARD, "--mode", "shared", "--tag", t["tag"], "--",
                                      PY, "-E", RUN, *t["args"], *EXTRA], cwd=RESEARCH, env=JOB_ENV, stdout=f,
                                     stderr=subprocess.STDOUT)
                t["t_launch"] = time.time()
                running[t["tag"]] = (p, t, f)
                pending.remove(t)
                log(f"launched {t['tag']} pid={p.pid}")
                launched = True
                break
        if not running and not ext_alive:
            if not pending or paused:
                break
            if not any(t["ready"]() for t in pending):
                log("stuck: remaining tasks not ready: " + ", ".join(t["tag"] for t in pending))
                break
        time.sleep(5 if launched else 20)
    d, pr = projection([x["kind"] for x in pending], [])
    log(f"failed: {failed}; pending: {[t['tag'] for t in pending]}; job-h {d:.2f}; wall {(time.time() - t_start) / 3600:.2f} h")
    if not pending and not failed and not paused and not SMOKE and (D3 / "experiments" / "final_aggregate.py").exists():
        rc = run_inline([AGG], "aggregate")
        log(f"inline aggregate rc={rc}")
    log("PAUSED" if paused else "scheduler done")


if __name__ == "__main__":
    main()
