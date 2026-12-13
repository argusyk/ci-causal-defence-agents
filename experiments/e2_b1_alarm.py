"""Rule-based comparators of B1 (coordinator request, Phase 2; development seeds 0-2).

B1 (D1 adaptive defence) drives alpha_a from the TRUE per-asset compromise c_a (alpha_a' = eta (sigmoid((c_a - c_th)
/ eps) - alpha_a), all 27 assets): an oracle-informed rule that no blue policy can observe. Two comparators:
  B1-alarm   : same alpha dynamics (eta_on = 1/300 s^-1, p_a = p0_a + (p_max - p0_a) alpha_a) driven by the per-group
               alarm indicator of the previous epoch (the alarms the blue observes): alpha_a' = eta (alarm_g(k-1) -
               alpha_a) for the assets of managed group g; no adaptive protection on the other assets.
               Evaluated under each E7 observation model (none = no alarms: alpha decays to 0).
  B1-managed : D1's c-driven rule restricted to the 3 managed groups (sigmoid target set to 0 elsewhere); separates
               the restriction to the managed groups from the information gap.
Both priced with B1's imputed cost (protection increase x time at the harden rate, managed groups; see
e2_b1_imputed.py). Same evaluation episodes as E2/E4 (stream "eval", 20 per seed x development red; paired).
Output: results/e2_b1_alarm.csv, results/e2_b1_alarm.json.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import limit_threads  # noqa: E402

limit_threads(1)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.integrate import simpson  # noqa: E402

from src.common import RES, code_hashes, env_info, save_json  # noqa: E402
from src.config import CHANNELS, DEV_SEEDS, STREAMS, EnvConfig  # noqa: E402
from src.env import DefenceEnv  # noqa: E402
from src.red import DEV_REDS, make_red  # noqa: E402

NJOBS = int(os.environ.get("D3_NJOBS", "2"))
N_EVAL = 20
MODELS = ["none", "d2_original", "d2_refined", "perfect", "d2_refined_drift"]


def block(rule, obs_model, seed, red, episodes):
    cfg = EnvConfig(adaptive=True, obs_model=obs_model)
    env = DefenceEnv(cfg, seed=seed, stream=STREAMS["eval"])
    m = env.model
    dpmax = m.pmax - env.p0
    managed = np.zeros(m.na)
    for idx in env.gidx:
        managed[idx] = 1.0
    rows = []
    for ep in episodes:
        env.reset(ep, make_red(red))
        R = np.zeros((cfg.K, 13))
        integ = np.zeros(m.na)
        for k in range(cfg.K):
            if rule == "B1-alarm":
                drive = np.zeros(m.na)
                al = env.st["alarms"][0]                       # alarms of epoch k-1 (zeros at k = 0)
                for gi, idx in enumerate(env.gidx):
                    drive[idx] = float(al[gi])
                m.alpha_drive = drive
            else:
                m.alpha_mask = managed
            _, r, _, _ = env.step(np.zeros(3, np.int64))
            R[k] = r
            tt = k * cfg.Delta + np.linspace(0.0, cfg.Delta, 9)
            integ += simpson(env.last_solution.sol(tt)[:, m.oal:m.os], x=tt, axis=0)
        m.alpha_drive = None
        m.alpha_mask = None
        dp_int = dpmax * integ
        unit = cfg.dp_harden * cfg.H_h_s
        cost = sum(dp_int[idx].mean() for idx in env.gidx) / unit * cfg.cost_harden
        L = -R[:, :12].sum(0)
        row = {"variant": rule, "obs_model": obs_model, "seed": seed, "red": red, "episode": ep,
               "L_sum": float(L.sum()), "cost": float(cost), "return_scalar": float(-L.sum() - cost / cfg.B_blue),
               "return_free": float(-L.sum()), "over_budget": bool(cost > cfg.B_blue)}
        for j, ch in enumerate(CHANNELS[:12]):
            row[f"L_{ch}"] = float(L[j])
        rows.append(row)
    return rows


if __name__ == "__main__":
    jobs = [delayed(block)("B1-alarm", om, s, red, list(range(N_EVAL))) for om in MODELS for s in DEV_SEEDS
            for red in DEV_REDS]
    jobs += [delayed(block)("B1-managed", "d2_refined", s, red, list(range(N_EVAL))) for s in DEV_SEEDS
             for red in DEV_REDS]
    res = Parallel(n_jobs=NJOBS, batch_size=1)(jobs)
    df = pd.DataFrame([r for b in res for r in b])
    df.to_csv(RES / "e2_b1_alarm.csv", index=False)
    per_seed = df.groupby(["variant", "obs_model", "seed"]).agg(ret=("return_scalar", "mean"), L=("L_sum", "mean"),
                                                               cost=("cost", "mean")).reset_index()
    summ = per_seed.groupby(["variant", "obs_model"]).agg(ret_mean=("ret", "mean"), ret_min=("ret", "min"),
                                                          ret_max=("ret", "max"), L=("L", "mean"),
                                                          cost=("cost", "mean")).reset_index()
    print(summ.round(3).to_string())
    save_json({"rule": __doc__, "summary": summ.to_dict(orient="records"), "per_seed": per_seed.to_dict(orient="records"),
               "env": env_info(), "code_sha256": code_hashes()}, "e2_b1_alarm.json")
