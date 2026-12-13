"""R12 scheduler (development seeds 0-2; pre-registered in results/ROUNDS.md): every heavy step through the CPU
guard, at most 3 of my jobs at once, each task when its inputs exist; aggregates inline.
Run from research/:  ./.venv/Scripts/python.exe D3_causal_rl/experiments/r12_scheduler.py
"""
from __future__ import annotations

import subprocess
import time

from scheduler import ENV, EXP, GUARD, MAX_JOBS, PY, RES, RESEARCH, SEEDS, my_jobs, my_tags

BASES = ["P-scalar", "P-dec", "P-cm-M1", "P-cm-learned", "P-cm-oracle"]
KS_ORIG = (["P-scalar", "P-dec"], ["P-cm-M1", "P-cm-learned"], ["P-cm-oracle", "P-tucker"])
KS_WS = (["P-scalar-ws", "P-dec-ws"], ["P-cm-M1-ws", "P-cm-learned-ws"], ["P-cm-oracle-ws"])


def has(*names):
    return lambda: all((RES / n).exists() for n in names)


def ws_model(b, s):
    return f"r12_runs/{b}-ws_seed{s}/meta.json"


TASKS = (
    [{"tag": "d3_r12_bc", "args": [EXP + "r12_warmstart.py", "--bc-data", "0", "1", "2"], "ready": has(),
      "out": "r12_runs/bc_data_seed2.npz"}]
    + [{"tag": f"d3_r12_ks_orig{i}", "args": [EXP + "r12_kstep.py", "--variants", *vs], "ready": has(),
        "out": f"r12_kstep_samples_{vs[-1]}.csv"} for i, vs in enumerate(KS_ORIG)]
    + [{"tag": f"d3_r12_ws_{b}_s{s}", "args": [EXP + "r12_warmstart.py", "--train", b, "--seed", str(s)],
        "ready": has(f"r12_runs/bc_data_seed{s}.npz"), "out": ws_model(b, s)} for s in SEEDS for b in BASES]
    + [{"tag": f"d3_r12_eval_s{s}", "args": [EXP + "r12_warmstart.py", "--evaluate", str(s)],
        "ready": has(*[ws_model(b, s) for b in BASES]), "out": f"r12_eval_episodes_seed{s}.csv"} for s in SEEDS]
    + [{"tag": f"d3_r12_ks_ws{i}", "args": [EXP + "r12_kstep.py", "--variants", *vs],
        "ready": has(*[ws_model(v[:-3], s) for v in vs for s in SEEDS]), "out": f"r12_kstep_samples_{vs[-1]}.csv"}
       for i, vs in enumerate(KS_WS)]
    + [{"tag": "inline_r12_ws_aggregate", "inline": [EXP + "r12_warmstart.py", "--aggregate"],
        "ready": has(*[f"r12_eval_episodes_seed{s}.csv" for s in SEEDS]), "out": "r12_warmstart.json"},
       {"tag": "inline_r12_ks_aggregate", "inline": [EXP + "r12_kstep.py", "--aggregate"],
        "ready": has(*[f"r12_kstep_samples_{vs[-1]}.csv" for vs in KS_ORIG + KS_WS]), "out": "r12_kstep.json"}]
)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main():
    (RES / "r12_runs").mkdir(exist_ok=True)
    ext = set(my_tags())
    pending = [t for t in TASKS if not (RES / t["out"]).exists() and t["tag"] not in ext]
    pending.sort(key=lambda t: 0 if "inline" in t else 1)
    log(f"start: {len(pending)} pending, running elsewhere: {sorted(ext)}")
    running = {}
    while pending or running:
        for tag, (p, t) in list(running.items()):
            if p.poll() is not None:
                ok = (RES / t["out"]).exists()
                log(f"finished {tag} rc={p.returncode} output={'ok' if ok else 'MISSING'}")
                running.pop(tag)
        launched = False
        for t in list(pending):
            if not t["ready"]():
                continue
            if "inline" in t:
                log(f"inline {t['tag']}")
                with open(RES / f"sched_{t['tag']}.log", "w", encoding="utf-8") as f:
                    rc = subprocess.run([PY, *t["inline"]], cwd=RESEARCH, env=ENV, stdout=f,
                                        stderr=subprocess.STDOUT).returncode
                log(f"inline {t['tag']} rc={rc}")
                pending.remove(t)
                launched = True
                break
            if len(running) >= MAX_JOBS or my_jobs() >= MAX_JOBS:
                break
            f = open(RES / f"sched_{t['tag']}.log", "w", encoding="utf-8")
            p = subprocess.Popen([PY, GUARD, "--mode", "shared", "--tag", t["tag"], "--", PY, *t["args"]],
                                 cwd=RESEARCH, env=ENV, stdout=f, stderr=subprocess.STDOUT)
            running[t["tag"]] = (p, t)
            pending.remove(t)
            log(f"launched {t['tag']} pid={p.pid}")
            launched = True
            break
        if not running and pending and not any(t["ready"]() for t in pending):
            log("stuck: remaining tasks not ready: " + ", ".join(t["tag"] for t in pending))
            break
        time.sleep(10 if launched else 30)
    log("scheduler done")


if __name__ == "__main__":
    main()
