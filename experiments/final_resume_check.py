"""Check that interrupted-and-resumed final-run tasks give exactly the results of uninterrupted ones (smoke sizes).

Runs the smoke pipeline twice in <dir>/ref (D3_RESUME unset: the original code path) and <dir>/res (D3_RESUME=1,
checkpoint after every PPO batch). In res every heavy task is first killed hard (os._exit) by fault injection,
some twice (during training and during evaluation), then rerun to completion. Afterwards every output file of
ref is compared with res: arrays, tensors, CSV columns and JSON values must be equal exactly; only timing fields
(t_*, *_s, wall, share_of_training) and environment records are ignored.
Run from research/ (through the CPU guard):
  .venv/Scripts/python.exe -E common/cpu_guard.py --mode shared --tag d3_fsmoke_resume -- \
      .venv/Scripts/python.exe -E D3_causal_rl/experiments/final_resume_check.py <scratch dir>
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from scheduler import ENV, PY, RESEARCH

RUN = "D3_causal_rl/experiments/final_run.py"
ROOT = Path(sys.argv[1])
REF, RES = ROOT / "ref", ROOT / "res"
SEQ = [["setup"], ["e3", "0"], ["e4", "P-cm-M1", "0"], ["e4", "P-tucker", "0"], ["e6", "0"], ["e2", "0"]]
# faults per task: list of env additions, each run must end with the given exit code; a final clean run follows
FAULTS = {"e3": [({"D3_FAIL_AFTER_JOBS": "3"}, 92)],
          "e4 P-cm-M1": [({"D3_FAIL_AFTER_CKPT": "1"}, 91)],
          "e4 P-tucker": [({"D3_FAIL_AFTER_CKPT": "1"}, 91)],
          "e6": [({"D3_FAIL_AFTER_CKPT": "4"}, 91), ({"D3_FAIL_AFTER_CKPT": "3"}, 91), ({"D3_FAIL_AFTER_JOBS": "5"}, 92)],
          "e2": [({"D3_FAIL_AFTER_JOBS": "7"}, 92), ({"D3_FAIL_AFTER_JOBS": "20"}, 92)]}


def run(d, args, extra):
    env = dict(ENV, D3_SMOKE_DIR=str(d), D3_CKPT_EVERY_S="0", **extra)
    (d / "logs").mkdir(parents=True, exist_ok=True)
    with open(d / "logs" / "check.log", "a", encoding="utf-8") as f:
        f.write(f"\n=== {' '.join(args)} {extra}\n")
        f.flush()
        return subprocess.run([PY, "-E", RUN, *args, "--smoke"], cwd=RESEARCH, env=env, stdout=f,
                              stderr=subprocess.STDOUT).returncode


def timing(k):
    k = str(k)
    return k.startswith("t_") or k.endswith("_s") or "wall" in k or "share_of_training" in k or k in ("env", "time")


def same(a, b, path=""):
    import torch
    if isinstance(a, dict):
        if not isinstance(b, dict) or set(a) != set(b):
            return [f"{path}: keys differ"]
        out = []
        for k in a:
            if not timing(k):
                out += same(a[k], b[k], f"{path}.{k}")
        return out
    if isinstance(a, (list, tuple)):
        if not isinstance(b, (list, tuple)) or len(a) != len(b):
            return [f"{path}: length differs"]
        return [m for i, (x, y) in enumerate(zip(a, b)) for m in same(x, y, f"{path}[{i}]")]
    if isinstance(a, torch.Tensor):
        return [] if torch.equal(a, b) else [f"{path}: tensor differs"]
    if isinstance(a, np.ndarray):
        return [] if a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == "f") else [f"{path}: array differs"]
    if isinstance(a, float) and np.isnan(a):
        return [] if isinstance(b, float) and np.isnan(b) else [f"{path}: nan vs {b}"]
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def compare():
    import torch
    bad, n = [], 0
    for p in sorted(REF.rglob("*")):
        rel = p.relative_to(REF)
        if p.is_dir() or rel.parts[0] in ("logs", "_resume") or p.name == "resume_events.jsonl":
            continue
        q = RES / rel
        n += 1
        if not q.exists():
            bad.append(f"{rel}: missing in res")
            continue
        if p.suffix == ".json":
            m = same(json.loads(p.read_text(encoding="utf-8")), json.loads(q.read_text(encoding="utf-8")))
        elif p.suffix == ".csv":
            a, b = pd.read_csv(p), pd.read_csv(q)
            keep = [c for c in a.columns if not timing(c)]
            m = [] if list(a.columns) == list(b.columns) and a[keep].equals(b[keep]) else ["csv differs"]
        elif p.suffix == ".npz":
            za, zb = np.load(p, allow_pickle=True), np.load(q, allow_pickle=True)
            m = same({k: za[k] for k in za.files}, {k: zb[k] for k in zb.files})
        elif p.suffix == ".npy":
            m = same(np.load(p, allow_pickle=True), np.load(q, allow_pickle=True))
        elif p.suffix == ".pt":
            m = same(torch.load(p, weights_only=False), torch.load(q, weights_only=False))
        else:
            m = [] if p.read_bytes() == q.read_bytes() else ["bytes differ"]
        bad += [f"{rel}: {x}" for x in m]
    return n, bad


def main():
    for d in (REF, RES):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    ok = True
    for args in SEQ:
        rc = run(REF, args, {})
        print("ref", " ".join(args), "rc", rc, flush=True)
        ok &= rc == 0
        key = " ".join(args[:2]) if args[0] == "e4" else args[0]
        for extra, want in FAULTS.get(key, []):
            rc = run(RES, args, dict(extra, D3_RESUME="1"))
            print("res", " ".join(args), extra, "rc", rc, "(expected", want, ")", flush=True)
            ok &= rc == want
        rc = run(RES, args, {"D3_RESUME": "1"})
        print("res", " ".join(args), "final rc", rc, flush=True)
        ok &= rc == 0
    ev = [json.loads(x) for x in (RES / "resume_events.jsonl").read_text(encoding="utf-8").splitlines()]
    print("resume events:", len(ev), sorted({e["event"] for e in ev}))
    left = [p.name for p in (RES / "_resume").iterdir()] if (RES / "_resume").exists() else []
    print("checkpoint folders left after completion:", left)
    n, bad = compare()
    print(f"compared {n} output files; differences: {len(bad)}")
    for b in bad[:30]:
        print("  ", b)
    print("RESULT:", "IDENTICAL" if ok and not bad and not left else "FAILED")


if __name__ == "__main__":
    main()
