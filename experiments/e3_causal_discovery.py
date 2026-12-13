"""E3 Causal discovery of the action-group x channel mask from randomised interventions (C3).

Per development seed (environment draw) s:
  * interventional rollouts (RNG stream "interv"): open-loop random-campaign red; blue acts i.i.d. per group and
    epoch with P(no-op, harden, isolate, restore) = (0.55, 0.15, 0.15, 0.15); no blue budget (B_blue -> inf, the
    cost channel is tested on the raw cost); N_MAX episodes;
  * learned mask for n in {50, 100, 200, 400, 800} episodes (disjoint subsets of the 800, at most 8 per n):
    randomisation test (src/causal.py) with window W = 10 epochs (20 min) and B = 1999 permutations,
    Benjamini-Hochberg q = 0.05 over all 3 x 13 hypotheses; SHD / precision / recall against
      (i)  the structural first-order mask M1 (ground truth of SPEC C3; derived from the model structure),
      (ii) the full structural reachability (all ones: the twin is strongly connected),
      (iii) the oracle total-effect mask from exact paired counterfactuals (below);
    window sensitivity W in {1, 5, 10, 20} at n = 800;
  * oracle: for N_ORACLE (episode, epoch) states, exact effects of each action type of each group on the W-epoch
    window outcome by re-simulation from the checkpoint with common random numbers (all other actions and the
    red identical); paired t-tests per (g, action, c), Bonferroni over the 3 action types, BH q = 0.05.
Usage:  e3_causal_discovery.py --seeds 0 1 2     (per-seed results: results/e3_seed{s}.json, e3_rollouts_seed{s}.npz)
        e3_causal_discovery.py --aggregate        (results/e3_causal_discovery.json, e3_discovery.csv, figures)
"""
from __future__ import annotations

import argparse
import json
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
from scipy import stats  # noqa: E402

from src import causal as CZ  # noqa: E402
from src.baselines import RandomBlue  # noqa: E402
from src.common import RES, code_hashes, env_info, save_json  # noqa: E402
from src.config import CHANNELS, DEV_SEEDS, STREAMS, EnvConfig  # noqa: E402
from src.env import DefenceEnv  # noqa: E402
from src.red import make_red  # noqa: E402

NJOBS = int(os.environ.get("D3_NJOBS", "2"))
N_MAX = int(os.environ.get("E3_NMAX", "800"))
NS = [n for n in (50, 100, 200, 400, 800) if n <= N_MAX]
W_MAIN = 10
WS = [1, 5, 10, 20]
N_PERM = int(os.environ.get("E3_NPERM", "1999"))
N_ORACLE = int(os.environ.get("E3_NORACLE", "50"))
Q = 0.05
PROBS = (0.55, 0.15, 0.15, 0.15)


def cfg_interv():
    return EnvConfig(B_blue=1e9)


def rollout_block(seed, episodes):
    env = DefenceEnv(cfg_interv(), seed=seed, stream=STREAMS["interv"])
    m, K = env.model, env.cfg.K
    pol = RandomBlue(PROBS)
    n = len(episodes)
    A = np.zeros((n, K, 3), np.int8)
    R = np.zeros((n, K, 13))
    S0 = np.zeros((n, K, 12))
    RED = np.zeros((n, K, 3), np.int8)
    for i, ep in enumerate(episodes):
        obs = env.reset(ep, make_red("random"))
        for k in range(K):
            S0[i, k] = env.st["X"][m.os:m.n]
            a = pol.act(obs, env)
            obs, r, done, info = env.step(a)
            A[i, k] = info["blue"]
            R[i, k] = r
            R[i, k, 12] = -info["cost"]          # raw cost (no budget normalisation)
            RED[i, k] = info["red_levels"]
    return A, R, S0, RED


def oracle_block(seed, episodes, W):
    env = DefenceEnv(cfg_interv(), seed=seed, stream=STREAMS["interv"])
    K = env.cfg.K
    pol = RandomBlue(PROBS)
    out = np.zeros((len(episodes), 3, 3, 13))
    ks = []
    for i, ep in enumerate(episodes):
        k0 = int(np.random.default_rng([seed, 99, ep]).integers(0, K - W + 1))
        ks.append(k0)
        obs = env.reset(ep, make_red("random"))
        for k in range(k0):
            obs, *_ = env.step(pol.act(obs, env))
        cp = env.get_state()
        Y = np.zeros((3, 4, 13))
        for g in range(3):
            for a in range(4):
                env.set_state(cp)
                o = env.obs()
                act = pol.act(o, env)
                act[g] = a
                y = np.zeros(13)
                for j in range(W):
                    o, r, done, info = env.step(act)
                    r = r.copy()
                    r[12] = -info["cost"]
                    y += r
                    if j < W - 1:
                        act = pol.act(o, env)
                Y[g, a] = y
        out[i] = Y[:, 1:] - Y[:, :1]
    return out, ks


def per_seed(seed):
    t0 = time.perf_counter()
    res = {"seed": seed}
    env = DefenceEnv(cfg_interv(), seed=seed)
    M1, Mfull, direct, edges = CZ.structural_masks(env)
    res.update({"M1": M1, "Mfull": Mfull, "direct_inputs": direct, "edges": edges})
    # ---- rollouts
    chunks = np.array_split(np.arange(N_MAX), max(1, 4 * NJOBS))
    out = Parallel(n_jobs=NJOBS, batch_size=1)(delayed(rollout_block)(seed, list(c)) for c in chunks)
    A = np.concatenate([o[0] for o in out])
    R = np.concatenate([o[1] for o in out])
    S0 = np.concatenate([o[2] for o in out])
    RED = np.concatenate([o[3] for o in out])
    np.savez_compressed(RES / f"e3_rollouts_seed{seed}.npz", A=A, R=R.astype(np.float32),
                        S0=S0.astype(np.float32), RED=RED)
    res["t_rollouts_s"] = time.perf_counter() - t0
    # ---- oracle
    t1 = time.perf_counter()
    chunks = np.array_split(np.arange(N_ORACLE), max(1, 2 * NJOBS))
    out = Parallel(n_jobs=NJOBS, batch_size=1)(delayed(oracle_block)(seed, list(c), W_MAIN) for c in chunks)
    EFF = np.concatenate([o[0] for o in out])            # (n_states, g, a, c)
    np.save(RES / f"e3_oracle_effects_seed{seed}.npy", EFF)
    mean = EFF.mean(0)
    se = EFF.std(0, ddof=1) / np.sqrt(len(EFF))
    with np.errstate(divide="ignore", invalid="ignore"):
        tstat = np.where(se > 0, mean / se, np.where(np.abs(mean) > 0, np.inf, 0.0))
    p = 2 * stats.t.sf(np.abs(tstat), df=len(EFF) - 1)
    p_gc = np.minimum(1.0, 3 * p.min(axis=1))            # Bonferroni over the action types
    M_or = CZ.bh(p_gc, Q).astype(int)
    rel = np.abs(mean).max(axis=1)                       # (g, c) max over action types
    rel_norm = rel[:, :12] / rel[:, :12].max(axis=1, keepdims=True)
    res.update({"oracle_mean_effect": mean, "oracle_se": se, "oracle_p_gc": p_gc, "M_oracle": M_or,
                "oracle_rel_magnitude": rel_norm, "oracle_n_states": len(EFF),
                "t_oracle_s": time.perf_counter() - t1})
    # ---- learned masks
    t2 = time.perf_counter()
    rows = []
    for W in WS:
        Y, T, deficit, redw = CZ.build_design(A, R, S0, RED, W)
        Kw = A.shape[1] - W + 1
        sizes = NS if W == W_MAIN else [N_MAX]
        for n in sizes:
            n_sub = min(N_MAX // n, 8)
            for sub in range(n_sub):
                ep_idx = np.arange(sub * n, (sub + 1) * n)
                rows_idx = (ep_idx[:, None] * Kw + np.arange(Kw)[None, :]).ravel()
                P, st = CZ.perm_test(Y[rows_idx], T[:, rows_idx], np.column_stack([deficit[rows_idx], redw[rows_idx]]),
                                     n_perm=N_PERM, seed=1000 * seed + 10 * sub + W)
                Mhat = CZ.bh(P, Q).astype(int)
                rec = {"seed": seed, "W": W, "n": n, "subset": sub, "mask": "".join(map(str, Mhat.ravel())),
                       "p_values": P.ravel().tolist()}
                for tag, Mt in (("M1", M1), ("full", Mfull), ("oracle", M_or)):
                    for k_, v in CZ.shd(Mhat, Mt).items():
                        rec[f"{k_}_vs_{tag}"] = v
                rows.append(rec)
                print(f"seed {seed} W={W} n={n} sub={sub}: SHD(M1)={rec['shd_vs_M1']} "
                      f"SHD(oracle)={rec['shd_vs_oracle']} edges={int(Mhat[:, :12].sum())}", flush=True)
    res["discovery"] = rows
    res["t_discovery_s"] = time.perf_counter() - t2
    res["wall_s"] = time.perf_counter() - t0
    res["code_sha256"] = code_hashes()
    res["env"] = env_info()
    save_json(res, f"e3_seed{seed}.json")
    return res


TAUS = [0.01, 0.02, 0.05, 0.1]
TAU_MAIN = 0.05


def posthoc_relevance(per, df):
    """POST HOC (added after inspecting seeds 0-1): the oracle total-effect mask is almost all-ones (strongly
    connected twin), so significance alone converges to the full mask as n grows. Relevance-thresholded masks:
      oracle   M_rel(tau) = M_oracle AND rel_oracle >= tau   (rel = |effect| / largest effect of that group)
      learned  Mhat_rel   = Mhat (BH)  AND rel_hat    >= tau   (rel_hat from FWL least-squares effects)
    SHD of Mhat and Mhat_rel against M_rel(tau) and M1, by n (W = W_MAIN); edges counted over the 12 resilience
    channels."""
    rows = []
    for p in per:
        seed = p["seed"]
        z = np.load(RES / f"e3_rollouts_seed{seed}.npz")
        Y, T, deficit, redw = CZ.build_design(z["A"], z["R"].astype(float), z["S0"].astype(float), z["RED"], W_MAIN)
        Kw = z["A"].shape[1] - W_MAIN + 1
        M1 = np.array(p["M1"])
        Mor = np.array(p["M_oracle"])
        rel_or = np.array(p["oracle_rel_magnitude"])
        d = df[(df.seed == seed) & (df.W == W_MAIN)]
        for _, r in d.iterrows():
            ep_idx = np.arange(r.subset * r.n, (r.subset + 1) * r.n)
            ri = (ep_idx[:, None] * Kw + np.arange(Kw)[None, :]).ravel()
            B = CZ.effect_estimates(Y[ri], T[:, ri], np.column_stack([deficit[ri], redw[ri]]))
            rel_hat = CZ.relevance(B)
            Mhat = np.array([int(c) for c in r["mask"]]).reshape(3, 13)
            for tau in TAUS:
                Mrel = Mor.copy()
                Mrel[:, :12] &= (rel_or >= tau).astype(int)
                Mhr = Mhat.copy()
                Mhr[:, :12] &= (rel_hat >= tau).astype(int)
                rec = {"seed": seed, "n": int(r.n), "subset": int(r.subset), "tau": tau,
                       "edges_Mrel": int(Mrel[:, :12].sum()), "edges_Mhat": int(Mhat[:, :12].sum()),
                       "edges_Mhat_rel": int(Mhr[:, :12].sum())}
                for tag, Mh in (("Mhat", Mhat), ("Mhat_rel", Mhr)):
                    for tgt, Mt in (("Mrel", Mrel), ("M1", M1)):
                        for k_, v in CZ.shd(Mh, Mt).items():
                            rec[f"{k_}_{tag}_vs_{tgt}"] = v
                rows.append(rec)
    ph = pd.DataFrame(rows)
    ph.to_csv(RES / "e3_posthoc_relevance.csv", index=False)
    summ = ph.groupby(["tau", "n"]).mean(numeric_only=True).drop(columns=["seed", "subset"]).reset_index()
    print("POST HOC relevance masks:")
    print(summ[["tau", "n", "edges_Mrel", "edges_Mhat", "edges_Mhat_rel", "shd_Mhat_vs_Mrel",
                "shd_Mhat_rel_vs_Mrel", "shd_Mhat_rel_vs_M1"]].round(2).to_string())
    Mrel_main, Mhr800 = {}, {}
    for p in per:
        sub = ph[(ph.seed == p["seed"]) & (ph.n == N_MAX) & (ph.subset == 0)]
        z = np.load(RES / f"e3_rollouts_seed{p['seed']}.npz")
        Y, T, deficit, redw = CZ.build_design(z["A"], z["R"].astype(float), z["S0"].astype(float), z["RED"],
                                              W_MAIN)
        B = CZ.effect_estimates(Y, T, np.column_stack([deficit, redw]))
        Mh = np.array([int(c) for c in [r for r in p["discovery"] if r["W"] == W_MAIN and r["n"] == N_MAX][0]
                       ["mask"]]).reshape(3, 13)
        Mh[:, :12] &= (CZ.relevance(B) >= TAU_MAIN).astype(int)
        Mhr800[p["seed"]] = Mh
        del sub
        Mrel = np.array(p["M_oracle"])
        Mrel[:, :12] &= (np.array(p["oracle_rel_magnitude"]) >= TAU_MAIN).astype(int)
        Mrel_main[p["seed"]] = Mrel
    return {"note": "post hoc; see docstring of posthoc_relevance", "taus": TAUS, "tau_main": TAU_MAIN,
            "summary": summ.to_dict(orient="records"), "M_rel_tau_main_by_seed": Mrel_main,
            "learned_rel_mask_n800_by_seed": Mhr800}


def aggregate():
    seeds = [s for s in DEV_SEEDS if (RES / f"e3_seed{s}.json").exists()]
    per = [json.loads((RES / f"e3_seed{s}.json").read_text(encoding="utf-8")) for s in seeds]
    rows = [r for p in per for r in p["discovery"]]
    df = pd.DataFrame(rows).drop(columns=["p_values"])
    df.to_csv(RES / "e3_discovery.csv", index=False)
    main = df[df.W == W_MAIN]
    by_n = main.groupby("n").agg(**{f"{m}_{t}_{s}": (f"{m}_vs_{t}", s) for m in ("shd", "precision", "recall")
                                    for t in ("M1", "oracle") for s in ("mean", "std")},
                                 n_runs=("shd_vs_M1", "size")).reset_index()
    byW = df[df.n == N_MAX].groupby("W").agg(shd_M1=("shd_vs_M1", "mean"), shd_oracle=("shd_vs_oracle", "mean"),
                                             prec_M1=("precision_vs_M1", "mean"),
                                             rec_M1=("recall_vs_M1", "mean")).reset_index()
    M1 = np.array(per[0]["M1"])
    learned800 = {p["seed"]: [r["mask"] for r in p["discovery"] if r["W"] == W_MAIN and r["n"] == N_MAX][0]
                  for p in per}
    out = {"seeds": seeds, "settings": {"N_MAX": N_MAX, "NS": NS, "W_main": W_MAIN, "WS": WS, "n_perm": N_PERM,
                                        "q_BH": Q, "blue_probs": PROBS, "n_oracle_states": N_ORACLE,
                                        "red": "random campaign (open loop)"},
           "channels": CHANNELS, "M1_structural_first_order": M1, "M_full_structural": per[0]["Mfull"],
           "M1_same_for_all_seeds": all(np.array_equal(np.array(p["M1"]), M1) for p in per),
           "M_oracle_by_seed": {p["seed"]: p["M_oracle"] for p in per},
           "oracle_rel_magnitude_by_seed": {p["seed"]: p["oracle_rel_magnitude"] for p in per},
           "oracle_mean_effect_by_seed": {p["seed"]: p["oracle_mean_effect"] for p in per},
           "learned_mask_n800_W10_by_seed": learned800,
           "by_n_W10": by_n.to_dict(orient="records"), "by_W_n800": byW.to_dict(orient="records"),
           "direct_inputs": per[0]["direct_inputs"], "edges": per[0]["edges"],
           "wall_s_by_seed": {p["seed"]: p["wall_s"] for p in per}}
    out["posthoc_relevance"] = posthoc_relevance(per, df)
    save_json(out, "e3_causal_discovery.json")
    print(by_n.to_string())
    print(byW.to_string())
    from e3_figures import make_figures  # noqa: E402
    make_figures()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    for s in a.seeds:
        assert s in DEV_SEEDS, "development seeds only"
        per_seed(s)
    if a.aggregate:
        aggregate()
