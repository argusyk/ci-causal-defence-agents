"""E1 throughput (timing; run in EXCLUSIVE mode through common/cpu_guard.py).

Episodes per second for w = 1..6 joblib workers (w = 1: in-process; w > 1: loky process pool warmed before
timing, start-up excluded) and decision epochs Delta in {60, 120, 240, 300} s, horizon 2 h, rtol 1e-4.
Workload (fixed list of 24 episodes, dev seed 0): red cycles random / S3 / switcher, blue alternates
randomised interventions / playbook B2 -- representative of early PPO training (frequent action changes).
Real-time factor = simulated horizon / wall time per episode (w = 1).
Output: results/e1_throughput.json, results/e1_throughput.csv, figures/e1_throughput_{en,uk}.png
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import limit_threads  # noqa: E402

limit_threads(1)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from src.baselines import Playbook, RandomBlue  # noqa: E402
from src.common import RES, env_info, save_json, code_hashes  # noqa: E402
from src.config import EnvConfig  # noqa: E402
from src.env import DefenceEnv, run_episode, base_data  # noqa: E402
from src.red import make_red  # noqa: E402

DELTAS = [float(x) for x in os.environ.get("E1_DELTAS", "60,120,240,300").split(",")]
WORKERS = [1, 2, 3, 4, 5, 6]
N_EP = int(os.environ.get("E1_NEP", "24"))
REDS = ["random", "S3", "switcher"]
_ENVS = {}


def one(Delta, i):
    if Delta not in _ENVS:
        _ENVS[Delta] = DefenceEnv(EnvConfig(Delta=Delta), seed=0)
    env = _ENVS[Delta]
    pol = RandomBlue() if i % 2 == 0 else Playbook()
    t0 = time.perf_counter()
    o = run_episode(env, pol, i, make_red(REDS[i % 3]))
    return {"wall": time.perf_counter() - t0, "L_sum": o["L_sum"], "pid": os.getpid()}


def warm(Delta):
    base_data()
    if Delta not in _ENVS:
        _ENVS[Delta] = DefenceEnv(EnvConfig(Delta=Delta), seed=0)
    time.sleep(0.2)
    return os.getpid()


if __name__ == "__main__":
    out = {"env": env_info(), "code_sha256": code_hashes(),
           "settings": {"deltas": DELTAS, "workers": WORKERS, "n_episodes": N_EP, "horizon_s": 7200.0,
                        "rtol": 1e-4, "atol": 1e-5, "workload": "red random/S3/switcher x blue random/B2",
                        "threads_per_worker": 1, "backend": "joblib loky"}}
    rows = []
    for D in DELTAS:
        one(D, 0)   # warm-up in the main process (excluded)
        Lref = None
        for w in WORKERS:
            if w == 1:
                t0 = time.perf_counter()
                res = [one(D, i) for i in range(N_EP)]
                wall = time.perf_counter() - t0
                startup = 0.0
            else:
                with Parallel(n_jobs=w, backend="loky") as par:
                    t0 = time.perf_counter()
                    par(delayed(warm)(D) for _ in range(3 * w))
                    startup = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    res = par(delayed(one)(D, i) for i in range(N_EP))
                    wall = time.perf_counter() - t0
            Ls = np.array([r["L_sum"] for r in res])
            if Lref is None:
                Lref = Ls
            rows.append({"Delta": D, "K": int(7200 / D), "w": w, "wall_s": wall, "pool_startup_s": startup,
                         "episodes_per_s": N_EP / wall, "decisions_per_s": N_EP * 7200 / D / wall,
                         "mean_episode_wall_s": float(np.mean([r["wall"] for r in res])),
                         "max_abs_dL_vs_w1": float(np.abs(Ls - Lref).max())})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    for D in DELTAS:
        m = df.Delta == D
        df.loc[m, "speedup"] = df[m & (df.w == 1)].wall_s.iloc[0] / df[m].wall_s
    df["efficiency"] = df.speedup / df.w
    df["real_time_factor_w1"] = 7200.0 / df.mean_episode_wall_s
    df.to_csv(RES / "e1_throughput.csv", index=False)
    out["timing"] = df.to_dict(orient="records")
    save_json(out, "e1_throughput.json")
    print(df.to_string())
    from e1_figures import fig_throughput  # noqa: E402
    fig_throughput()
