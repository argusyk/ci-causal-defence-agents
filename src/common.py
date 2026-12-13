"""Shared helpers: paths, thread limits, JSON writer, environment record, code hashes."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
CACHE = RES / "cache"
for _p in (RES, FIG, CACHE):
    _p.mkdir(exist_ok=True)


def limit_threads(n: int = 1):
    """Set BLAS/OpenMP thread limits (call before heavy numpy/torch work; env vars are inherited by workers)."""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = str(n)
    try:
        import torch
        torch.set_num_threads(n)
    except Exception:
        pass


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    if hasattr(o, "__dict__"):
        return o.__dict__
    raise TypeError(type(o))


def _clean(x):
    if isinstance(x, float):
        return None if not np.isfinite(x) else x
    if isinstance(x, list):
        return [_clean(v) for v in x]
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    return x


def save_json(obj, name):
    p = RES / name
    p.write_text(json.dumps(_clean(json.loads(json.dumps(obj, default=_default))), indent=1,
                            ensure_ascii=False), encoding="utf-8")
    return p


def env_info():
    import scipy
    import psutil
    info = {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(), "logical_cpus": psutil.cpu_count(),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "cpu_percent_at_start": psutil.cpu_percent(interval=0.5)}
    for mod in ("joblib", "torch", "tensorly", "pandas", "matplotlib"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    return info


def code_hashes():
    out = {}
    for sub in ("src", "experiments"):
        for p in sorted((ROOT / sub).glob("*.py")):
            out[f"{sub}/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t0
