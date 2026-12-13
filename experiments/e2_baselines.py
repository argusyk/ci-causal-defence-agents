"""E2 Baselines B0-B2 against the development reds (S1, S2, S3, random, switcher) on development seeds 0-2.

Step 1 (B2 tuning, RNG stream "tune"; 6 episodes per (seed, red); criterion = mean scalar return, equal
channel weights, over all seeds and reds).
  Round 1 (results/e2_b2_tuning_round1.csv): n_harden = 1, n_iso in {2, 3, never} x m_quiet in {1, 2, 4};
  best on the grid edge (never isolate, m_quiet = 4) and every configuration spent ~ the full budget, largely on
  hardening / restoring after false alarms -> Round 2: n_harden in {1, 2, 3} x n_iso in {3, never}
  x m_quiet in {4, 8, never} (results/e2_*_round2.*).
  Round 3 (this script): round-2 grid plus n_iso = 2, after the cost recalibration (harden 1, isolate 0.125/min,
  restore 0.5; experiments/e2_action_calibration.py).
Step 2 (evaluation, RNG stream "eval", common random numbers across baselines): B0, B1, B2(tuned) x 5 reds x
3 seeds x N_EVAL episodes. Observation model: D2-refined (default).
Outputs: results/e2_b2_tuning.csv, results/e2_episodes.csv, results/e2_baselines.json,
figures/e2_loss_by_red_{en,uk}.png, figures/e2_channels_S3_{en,uk}.png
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

from src.baselines import NoDefence, Playbook  # noqa: E402
from src.common import RES, code_hashes, env_info, save_json  # noqa: E402
from src.config import CHANNELS, DEV_SEEDS, STREAMS, EnvConfig  # noqa: E402
from src.env import DefenceEnv, run_episode  # noqa: E402
from src.red import DEV_REDS, make_red  # noqa: E402

NJOBS = int(os.environ.get("D3_NJOBS", "2"))
N_TUNE = int(os.environ.get("E2_NTUNE", "6"))
N_EVAL = int(os.environ.get("E2_NEVAL", "20"))
GRID = [(h, n, m) for h in (1, 2, 3) for n in (2, 3, 99) for m in (4, 8, 99)]   # (n_harden, n_iso, m_quiet)
_ENVS = {}


def _env(seed, adaptive, stream):
    key = (seed, adaptive, stream)
    if key not in _ENVS:
        _ENVS[key] = DefenceEnv(EnvConfig(adaptive=adaptive), seed=seed, stream=stream)
    return _ENVS[key]


def run_block(policy_spec, seed, red, episodes, stream):
    """policy_spec: ('B0',) | ('B1',) | ('B2', n_harden, n_iso, m_quiet)."""
    name = policy_spec[0]
    env = _env(seed, name == "B1", stream)
    out = []
    for ep in episodes:
        pol = Playbook(n_harden=policy_spec[1], n_iso=policy_spec[2], m_quiet=policy_spec[3]) \
            if name == "B2" else NoDefence()
        t0 = time.perf_counter()
        o = run_episode(env, pol, ep, make_red(red))
        row = {"policy": name if name != "B2" else
               f"B2(n_harden={policy_spec[1]},n_iso={policy_spec[2]},m_quiet={policy_spec[3]})",
               "base": name, "seed": seed, "red": red, "episode": ep, "L_sum": o["L_sum"], "cost": o["cost"],
               "return_scalar": o["return_scalar"], "red_effort": o["red_effort"],
               "n_harden": int(o["n_actions"][1]), "n_isolate": int(o["n_actions"][2]),
               "n_restore": int(o["n_actions"][3]), "wall_s": time.perf_counter() - t0,
               "t_rec_max_s": float(np.nanmax(o["t_rec"])) if np.isfinite(o["t_rec"]).any() else np.nan,
               "n_not_recovered": int(np.isnan(o["t_rec"]).sum())}
        for j, ch in enumerate(CHANNELS[:12]):
            row[f"L_{ch}"] = float(o["L"][j])
        out.append(row)
    return out


def run_all(specs, stream, n_ep):
    jobs = [delayed(run_block)(spec, s, red, list(range(n_ep)), stream)
            for spec in specs for s in DEV_SEEDS for red in DEV_REDS]
    res = Parallel(n_jobs=NJOBS, batch_size=1)(jobs)
    return pd.DataFrame([r for block in res for r in block])


if __name__ == "__main__":
    t_start = time.perf_counter()
    out = {"env": env_info(), "code_sha256": code_hashes(), "config": EnvConfig().to_dict(),
           "settings": {"dev_seeds": DEV_SEEDS, "reds": DEV_REDS, "n_tune": N_TUNE, "n_eval": N_EVAL,
                        "grid": GRID, "tuning_criterion": "mean scalar return over seeds x reds",
                        "streams": STREAMS}}
    # ---- step 1: tune B2
    tune = run_all([("B2", h, n, m) for h, n, m in GRID], STREAMS["tune"], N_TUNE)
    tune.to_csv(RES / "e2_b2_tuning.csv", index=False)
    g = tune.groupby("policy").agg(return_mean=("return_scalar", "mean"), L_sum=("L_sum", "mean"),
                                   cost=("cost", "mean")).sort_values("return_mean", ascending=False)
    best = g.index[0]
    n_harden = int(best.split("n_harden=")[1].split(",")[0])
    n_iso = int(best.split("n_iso=")[1].split(",")[0])
    m_quiet = int(best.split("m_quiet=")[1].rstrip(")"))
    out["b2_tuning"] = g.reset_index().to_dict(orient="records")
    out["b2_selected"] = {"n_harden": n_harden, "n_iso": n_iso, "m_quiet": m_quiet, "policy": best}
    print(g.to_string(), flush=True)
    # ---- step 2: evaluate
    ev = run_all([("B0",), ("B1",), ("B2", n_harden, n_iso, m_quiet)], STREAMS["eval"], N_EVAL)
    ev.to_csv(RES / "e2_episodes.csv", index=False)
    summ = ev.groupby(["base", "red"]).agg(
        L_sum_mean=("L_sum", "mean"), L_sum_sd=("L_sum", "std"), cost_mean=("cost", "mean"),
        return_mean=("return_scalar", "mean"), return_sd=("return_scalar", "std"),
        t_rec_max_mean_s=("t_rec_max_s", "mean"), not_recovered_mean=("n_not_recovered", "mean"),
        n_harden=("n_harden", "mean"), n_isolate=("n_isolate", "mean"), n_restore=("n_restore", "mean"),
        n=("L_sum", "size")).reset_index()
    pooled = ev.groupby("base").agg(L_sum_mean=("L_sum", "mean"), cost_mean=("cost", "mean"),
                                    return_mean=("return_scalar", "mean"),
                                    return_sd=("return_scalar", "std")).reset_index()
    # per-seed means (the unit for later seed-level comparisons)
    per_seed = ev.groupby(["base", "seed"]).agg(return_mean=("return_scalar", "mean"),
                                                L_sum_mean=("L_sum", "mean")).reset_index()
    chan = ev.groupby(["base", "red"])[[f"L_{c}" for c in CHANNELS[:12]]].mean().reset_index()
    out["summary_by_red"] = summ.to_dict(orient="records")
    out["summary_pooled"] = pooled.to_dict(orient="records")
    out["per_seed"] = per_seed.to_dict(orient="records")
    out["L_channels_by_red"] = chan.to_dict(orient="records")
    out["wall_s"] = time.perf_counter() - t_start
    save_json(out, "e2_baselines.json")
    print(summ.to_string())
    print(pooled.to_string())
    from e2_figures import make_figures  # noqa: E402
    make_figures()
    print(f"E2 done in {out['wall_s']:.0f} s")
