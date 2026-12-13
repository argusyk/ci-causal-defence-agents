"""Post-E4 job scheduler for Phase 2 (development seeds 0-2): runs every heavy step through the CPU guard,
at most 3 of my jobs at once, each task when its inputs exist. Light aggregation steps run inline.
Run from research/:  ./.venv/Scripts/python.exe D3_causal_rl/experiments/scheduler.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

RESEARCH = Path(__file__).resolve().parents[2]
D3 = RESEARCH / "D3_causal_rl"
RES = D3 / "results"
PY = str(RESEARCH / ".venv" / "Scripts" / "python.exe")
GUARD = str(RESEARCH / "common" / "cpu_guard.py")
EXP = "D3_causal_rl/experiments/"
MAX_JOBS = 3
VARIANTS = ["P-scalar", "P-dec", "P-cm-M1", "P-cm-learned", "P-cm-oracle", "P-tucker"]
SEEDS = [0, 1, 2]
ENV = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", D3_NJOBS="2")


def my_tags():
    out = subprocess.run([PY, GUARD, "--status"], capture_output=True, text=True, cwd=RESEARCH).stdout
    return [ln.split()[1] for ln in out.splitlines() if " d3_" in ln and len(ln.split()) > 1]


def my_jobs():
    return len(my_tags())


# E4 run queues started by orchestrate_e4.sh (one job slot each); a queue holds its slot until all its runs are done
E4_QUEUES = [["P-scalar:1", "P-dec:1", "P-cm-M1:1", "P-cm-learned:1", "P-cm-oracle:1"],
             ["P-cm-learned:0", "P-cm-oracle:0", "P-tucker:0", "P-tucker:1", "P-scalar:2"],
             ["P-dec:2", "P-cm-M1:2", "P-cm-learned:2", "P-cm-oracle:2", "P-tucker:2"]]


def active_queues():
    return sum(1 for q in E4_QUEUES
               if not all((RES / "e4_runs" / f"{it.split(':')[0]}_seed{it.split(':')[1]}" / "meta.json").exists()
                          for it in q))


def e4_done(s=None):
    seeds = SEEDS if s is None else [s]
    return all((RES / "e4_runs" / f"{v}_seed{x}" / "model_final.pt").exists() for v in VARIANTS for x in seeds)


def has(*names):
    return lambda: all((RES / n).exists() for n in names)


E7_MODELS = ["none", "d2_original", "perfect", "d2_refined_drift"]
TASKS = (
    [{"tag": f"d3_e4_eval_s{s}", "args": [EXP + "e4_learning.py", "--evaluate", str(s)],
      "ready": (lambda s=s: e4_done(s)), "out": f"e4_eval_episodes_seed{s}.csv"} for s in SEEDS]
    + [{"tag": "inline_e4_aggregate", "inline": [EXP + "e4_learning.py", "--aggregate"],
        "ready": has(*[f"e4_eval_episodes_seed{s}.csv" for s in SEEDS]), "out": "e6_config.json"}]
    + [{"tag": f"d3_e6_s{s}", "args": [EXP + "e6_adversary.py", "--seed", str(s)], "ready": has("e6_config.json"),
        "out": f"e6_eval_seed{s}.csv"} for s in SEEDS]
    + [{"tag": f"d3_e7_{m}_s{s}", "args": [EXP + "e7_detector.py", "--train", m, "--seed", str(s)],
        "ready": has("e6_config.json"), "out": f"e7_runs/{m}_seed{s}/model_final.pt"}
       for s in SEEDS for m in E7_MODELS]
    + [{"tag": f"d3_e5_{i}", "args": [EXP + "e5_attribution.py", "--variants", *vs], "ready": (lambda: e4_done()),
        "out": f"e5_samples_{vs[-1]}.csv"}
       for i, vs in enumerate((["P-scalar", "P-dec"], ["P-cm-M1", "P-cm-learned"], ["P-cm-oracle", "P-tucker"]))]
    + [{"tag": "d3_b1_alarm", "args": [EXP + "e2_b1_alarm.py"], "ready": (lambda: True), "out": "e2_b1_alarm.csv"}]
    + [{"tag": "d3_e4_pilot_eval", "args": [EXP + "e4_learning.py", "--evaluate-pilot"],
        "ready": (lambda: e4_done()), "out": "e4_pilot_eval.csv"}]
    + [{"tag": f"d3_e7_eval_s{s}", "args": [EXP + "e7_detector.py", "--evaluate", str(s)],
        "ready": has(*[f"e7_runs/{m}_seed{s}/model_final.pt" for m in E7_MODELS]),
        "out": f"e7_eval_episodes_seed{s}.csv"} for s in SEEDS]
    + [{"tag": "inline_e5_aggregate", "inline": [EXP + "e5_attribution.py", "--aggregate"],
        "ready": has(*[f"e5_samples_{v}.csv" for v in VARIANTS]), "out": "e5_attribution.json"},
       {"tag": "inline_e6_aggregate", "inline": [EXP + "e6_adversary.py", "--aggregate"],
        "ready": has(*[f"e6_eval_seed{s}.csv" for s in SEEDS]), "out": "e6_adversary.json"},
       {"tag": "inline_e7_aggregate", "inline": [EXP + "e7_detector.py", "--aggregate"],
        "ready": has(*[f"e7_eval_episodes_seed{s}.csv" for s in SEEDS]), "out": "e7_detector.json"}]
)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main():
    ext = set(my_tags())               # tasks still running from a previous scheduler instance
    pending = [t for t in TASKS if not (RES / t["out"]).exists() and t["tag"] not in ext]
    pending.sort(key=lambda t: 0 if "inline" in t else 1)     # stable: aggregates first when ready
    log(f"start: {len(pending)} pending, running elsewhere: {sorted(ext)}")
    running = {}
    while pending or running or (set(my_tags()) & ext):
        for tag, (p, t) in list(running.items()):
            if p.poll() is not None:
                ok = (RES / t["out"]).exists()
                log(f"finished {tag} rc={p.returncode} output={'ok' if ok else 'MISSING'}")
                running.pop(tag)
                if not ok:
                    log(f"task {tag} failed; dependants will wait (see results/sched_{tag}.log)")
        launched = False
        for t in list(pending):
            if not t["ready"]():
                continue
            if "inline" in t:
                log(f"inline {t['tag']}")
                with open(RES / f"sched_{t['tag']}.log", "w", encoding="utf-8") as f:
                    rc = subprocess.run([PY, *t["inline"]], cwd=RESEARCH, env=ENV, stdout=f, stderr=subprocess.STDOUT
                                        ).returncode
                log(f"inline {t['tag']} rc={rc}")
                pending.remove(t)
                launched = True
                break
            if active_queues() + len(running) >= MAX_JOBS or my_jobs() >= MAX_JOBS:
                break
            f = open(RES / f"sched_{t['tag']}.log", "w", encoding="utf-8")
            p = subprocess.Popen([PY, GUARD, "--mode", "shared", "--tag", t["tag"], "--", PY, *t["args"]],
                                 cwd=RESEARCH, env=ENV, stdout=f, stderr=subprocess.STDOUT)
            running[t["tag"]] = (p, t)
            pending.remove(t)
            log(f"launched {t['tag']} pid={p.pid}")
            launched = True
            break
        time.sleep(15 if launched else 30)
        if not running and pending and not any(t["ready"]() for t in pending) and e4_done() is False:
            continue
        if not running and pending and e4_done() and not any(t["ready"]() for t in pending) \
                and not (set(my_tags()) & ext):
            log("stuck: remaining tasks not ready: " + ", ".join(t["tag"] for t in pending))
            break
    log("scheduler done")


if __name__ == "__main__":
    main()
