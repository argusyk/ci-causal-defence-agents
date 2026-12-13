"""E2 addendum: B1 (D1 adaptive defence) with an imputed cost (coordinator decision, Phase 2).

B1 raises protection without paying for it. Imputed cost = protection increase x time, priced at the harden rate
(harden: delta p = 0.2 on every asset of a group for 20 min = cost_harden = 1 unit):
  main (managed groups):  cost = sum_g [ mean_{a in g} int (p_a(t) - p0_a) dt ] / (dp_harden * H_h_s) * cost_harden
  supplementary (all 27 assets, priced per asset at the rate of an average managed group, n = 4 assets):
                          cost_all = sum_a int (p_a - p0_a) dt / (dp_harden * H_h_s * 4) * cost_harden
with p_a - p0_a = (p_max - p0_a) alpha_a(t) (D1 adaptive-defence state), integrated by Simpson's rule on 9 dense-
output points per epoch. Same evaluation episodes as E2 (stream "eval", 20 per seed x red; paired).
Output: results/e2_b1_imputed.csv, results/e2_b1_imputed.json.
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


def block(seed, red, episodes):
    cfg = EnvConfig(adaptive=True)
    env = DefenceEnv(cfg, seed=seed, stream=STREAMS["eval"])
    m = env.model
    dpmax = m.pmax - env.p0
    rows = []
    for ep in episodes:
        env.reset(ep, make_red(red))
        R = np.zeros((cfg.K, 13))
        integ = np.zeros(m.na)
        for k in range(cfg.K):
            _, r, _, _ = env.step(np.zeros(3, np.int64))
            R[k] = r
            tt = k * cfg.Delta + np.linspace(0.0, cfg.Delta, 9)
            al = env.last_solution.sol(tt)[:, m.oal:m.os]            # (9, na)
            integ += simpson(al, x=tt, axis=0)
        dp_int = dpmax * integ                                        # int (p_a - p0_a) dt  per asset
        unit = cfg.dp_harden * cfg.H_h_s
        cost = sum(dp_int[idx].mean() for idx in env.gidx) / unit * cfg.cost_harden
        cost_all = dp_int.sum() / (unit * 4.0) * cfg.cost_harden
        L = -R[:, :12].sum(0)
        row = {"variant": "B1-imputed", "seed": seed, "red": red, "episode": ep, "L_sum": float(L.sum()),
               "cost": float(cost), "cost_all_assets": float(cost_all),
               "return_scalar": float(-L.sum() - cost / cfg.B_blue),
               "return_all_assets": float(-L.sum() - cost_all / cfg.B_blue),
               "over_budget": bool(cost > cfg.B_blue)}
        for j, ch in enumerate(CHANNELS[:12]):
            row[f"L_{ch}"] = float(L[j])
        rows.append(row)
    return rows


if __name__ == "__main__":
    res = Parallel(n_jobs=NJOBS, batch_size=1)(delayed(block)(s, red, list(range(N_EVAL)))
                                               for s in DEV_SEEDS for red in DEV_REDS)
    df = pd.DataFrame([r for b in res for r in b])
    df.to_csv(RES / "e2_b1_imputed.csv", index=False)
    e2 = pd.read_csv(RES / "e2_episodes.csv")
    b1 = e2[e2.base == "B1"].merge(df, on=["seed", "red", "episode"], suffixes=("_e2", ""))
    check = float(np.abs(b1.L_sum_e2 - b1.L_sum).max())
    summ = df.groupby("red").agg(L_sum=("L_sum", "mean"), cost=("cost", "mean"), cost_all=("cost_all_assets", "mean"),
                                 ret=("return_scalar", "mean"), ret_all=("return_all_assets", "mean"),
                                 over_budget=("over_budget", "mean")).reset_index()
    pooled = {"L_sum": float(df.L_sum.mean()), "cost": float(df.cost.mean()), "cost_all": float(df.cost_all_assets.mean()),
              "return": float(df.return_scalar.mean()), "return_all": float(df.return_all_assets.mean()),
              "per_seed_return": df.groupby("seed").return_scalar.mean().tolist()}
    print(summ.round(3).to_string())
    print(pooled, "max |dL| vs E2 B1:", check)
    save_json({"rule": __doc__, "by_red": summ.to_dict(orient="records"), "pooled": pooled,
               "max_abs_dL_vs_e2_B1": check, "env": env_info(), "code_sha256": code_hashes()},
              "e2_b1_imputed.json")
