"""E5 Attribution fidelity with exact counterfactuals (C4).

For every E4 variant and development seed: N_PER sampled (state, a, a') with
  state  = epoch k0 ~ U{0..K-2} of an episode (RNG stream "attr" = 4, red = development red e mod 5) reached by the
           variant's own stochastic policy;
  a      = the policy's sampled action at k0;   a' = a with one group's action replaced (group and alternative
           drawn uniformly);
  truth  = per-channel discounted return difference (gamma = 0.99, from k0 to the episode end) between re-simulating
           from the checkpoint with a and with a', the policy continuing in both branches with common random
           numbers (same red, alarm/telemetry noise and policy draws);
  predicted = per-channel one-step TD advantage difference of the variant's critic,
           [r_c(a) - r_c(a')]_{k0} + gamma [V_c(o'_a) - V_c(o'_a')]   (the quantity PPO's advantage uses);
           P-dec / P-cm-*: the 13 value heads; P-tucker: V_c = sum_l U[c, l] V_l (latent heads back-projected);
           P-scalar: post hoc per-channel critics (13 heads, same architecture) fitted by regression on the
           variant's own final training data (last 10 iterations = 160 episodes).
Metrics per sample over the 12 resilience channels (and over 13 incl. cost): Spearman rho, sign agreement (channels
with |truth| > TOL = 1e-6), top-channel agreement (argmax |.|); samples with no channel above TOL are null
interventions and are counted separately (metrics NaN). Output: results/e5_samples.csv, results/e5_attribution.json.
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
from scipy.stats import spearmanr  # noqa: E402

from src.agents import HP, NumpyPolicy, build_red, disc_returns, get_env, mlp, to_numpy  # noqa: E402
from src.common import RES, code_hashes, env_info, save_json  # noqa: E402
from src.config import DEV_SEEDS, EnvConfig  # noqa: E402
from src.env import OBS_DIM  # noqa: E402
from src.red import DEV_REDS  # noqa: E402

NJOBS = int(os.environ.get("D3_NJOBS", "2"))
N_PER = int(os.environ.get("E5_NPER", "70"))           # per variant and seed -> 210 per variant
STREAM_ATTR = 4
VARIANTS = ["P-scalar", "P-dec", "P-cm-M1", "P-cm-learned", "P-cm-oracle", "P-tucker"]
GAMMA = HP["gamma"]


def sample_plan(seed, n):
    plan = []
    for e in range(n):
        rng = np.random.default_rng([seed, STREAM_ATTR, e, 99])
        plan.append((e, DEV_REDS[e % len(DEV_REDS)], int(rng.integers(0, 59)), int(rng.integers(3)),
                     int(rng.integers(3))))
    return plan


def attr_block(Wb, cfg_dict, seed, plan):
    env = get_env(cfg_dict, seed, STREAM_ATTR)
    K = env.cfg.K
    out = []
    for (e, red, k0, g, j) in plan:
        pol = NumpyPolicy(Wb)
        obs = env.reset(e, build_red(red, env.cfg))
        for _ in range(k0):
            obs, *_ = env.step(pol.act(obs, env))
        cp = env.get_state()
        o0 = obs.copy()
        res = {}
        for br in ("a", "b"):
            env.set_state(cp)
            act = pol.act(o0, env)                 # consumes the same policy draws in both branches
            if br == "a":
                a = act.copy()
            else:
                act = a.copy()
                act[g] = (a[g] + 1 + j) % 4
                a_alt = act.copy()
            o1, r, _, _ = env.step(act)
            R = [r]
            o = o1
            for _ in range(k0 + 1, K):
                o, r, _, _ = env.step(pol.act(o, env))
                R.append(r)
            R = np.array(R)
            res[br] = {"o1": o1, "R": R}
        disc = GAMMA ** np.arange(K - k0)
        out.append({"seed": seed, "episode": e, "red": red, "k0": k0, "group": g, "a": a, "a_alt": a_alt,
                    "o0": o0, "oA": res["a"]["o1"], "oB": res["b"]["o1"], "r0A": res["a"]["R"][0],
                    "r0B": res["b"]["R"][0],
                    "true_disc": (disc[:, None] * (res["a"]["R"] - res["b"]["R"])).sum(0),
                    "true_undisc": (res["a"]["R"] - res["b"]["R"]).sum(0)})
    return out


def load_model(variant, seed, root="e4_runs"):
    import torch
    d = torch.load(RES / root / f"{variant}_seed{seed}" / "model_final.pt", weights_only=False)
    pi = mlp(OBS_DIM, 12, 0.01, 0)
    pi.load_state_dict(d["pi"])
    vf = mlp(OBS_DIM, d["n_v"], 1.0, 0)
    vf.load_state_dict(d["vf"])
    return pi, vf, d


def posthoc_critic(variant, seed, root="e4_runs", epochs=300):
    """Per-channel critic (13 heads) fitted on the variant's own final training data (regression on discounted
    per-channel returns, scaled like the training critics)."""
    import torch
    z = np.load(RES / root / f"{variant}_seed{seed}" / "last_data.npz")
    O, R = z["obs"].astype(np.float64), z["rew"]
    Y = disc_returns(R * HP["reward_scale"], GAMMA)
    X = torch.as_tensor(O.reshape(-1, OBS_DIM), dtype=torch.float32)
    T = torch.as_tensor(Y.reshape(-1, R.shape[-1]), dtype=torch.float32)
    net = mlp(OBS_DIM, R.shape[-1], 1.0, 4242 + seed)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    for _ in range(epochs):
        for mb in np.array_split(rng.permutation(n), 8):
            mb = torch.as_tensor(mb)
            loss = ((net(X[mb]) - T[mb]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        r2 = 1 - float(((net(X) - T) ** 2).mean() / T.var(0).mean())
    return net, r2


def channel_values(variant, vf, d, O):
    import torch
    with torch.no_grad():
        V = vf(torch.as_tensor(O, dtype=torch.float32)).numpy().astype(np.float64) / HP["reward_scale"]
    if d["kind"] == "tucker":
        V = V @ np.asarray(d["U"]).T
    return V


TOL = 1e-6   # noise floor of a per-channel discounted return difference (solver rtol 1e-4 x reward scale ~1e-2)


def metrics(pred, true, cols):
    """Spearman rho, sign agreement on channels with |truth| > TOL, top-channel agreement; all NaN when the
    sample has no channel above TOL (a null intervention, e.g. restoring an uncompromised group)."""
    p, t = pred[cols], true[cols]
    ok = np.abs(t) > TOL
    if not ok.any():
        return np.nan, np.nan, np.nan
    rho = spearmanr(p, t).statistic if (np.ptp(p) > 0 and np.ptp(t) > 0) else np.nan
    sign = float((np.sign(p[ok]) == np.sign(t[ok])).mean())
    top = float(np.argmax(np.abs(p)) == np.argmax(np.abs(t)))
    return rho, sign, top


def main(variants):
    t0 = time.perf_counter()
    cfg_dict = EnvConfig().to_dict()
    jobs, keys = [], []
    for v in variants:
        for s in DEV_SEEDS:
            pi, vf, d = load_model(v, s)
            plan = sample_plan(s, N_PER)
            for chunk in np.array_split(np.arange(N_PER), 4):
                jobs.append(delayed(attr_block)(to_numpy(pi), cfg_dict, s, [plan[i] for i in chunk]))
                keys.append(v)
    res = Parallel(n_jobs=NJOBS, batch_size=1)(jobs)
    t_sim = time.perf_counter() - t0
    rows, fits = [], {}
    for v, block in zip(keys, res):
        for smp in block:
            smp["variant"] = v
            rows.append(smp)
    out_rows = []
    for v in variants:
        for s in DEV_SEEDS:
            smps = [r for r in rows if r["variant"] == v and r["seed"] == s]
            pi, vf, d = load_model(v, s)
            if v == "P-scalar":
                net, r2 = posthoc_critic(v, s)
                fits[f"{v}_seed{s}"] = {"posthoc_critic_R2_train": r2}
                vfun = (lambda O, net=net: _np_out(net, O) / HP["reward_scale"])
            else:
                vfun = (lambda O, vf=vf, d=d, v=v: channel_values(v, vf, d, O))
            VA = vfun(np.stack([r["oA"] for r in smps]))
            VB = vfun(np.stack([r["oB"] for r in smps]))
            for i, r in enumerate(smps):
                pred = (r["r0A"] - r["r0B"]) + GAMMA * (VA[i] - VB[i])
                rec = {"variant": v, "seed": s, "episode": r["episode"], "red": r["red"], "k0": r["k0"],
                       "group": r["group"], "a": "".join(map(str, r["a"])), "a_alt": "".join(map(str, r["a_alt"])),
                       "true_norm12": float(np.linalg.norm(r["true_disc"][:12]))}
                for tag, cols in (("12", slice(0, 12)), ("13", slice(0, 13))):
                    rho, sign, top = metrics(pred, r["true_disc"], cols)
                    rec.update({f"rho_{tag}": rho, f"sign_{tag}": sign, f"top_{tag}": top})
                for c in range(13):
                    rec[f"pred_{c}"] = float(pred[c])
                    rec[f"true_{c}"] = float(r["true_disc"][c])
                out_rows.append(rec)
    df = pd.DataFrame(out_rows)
    for v in variants:
        df[df.variant == v].to_csv(RES / f"e5_samples_{v}.csv", index=False)
    save_json({"posthoc_critic_fits": fits, "t_sim_s": t_sim, "wall_s": time.perf_counter() - t0},
              f"e5_part_{'_'.join(variants)}.json")


def aggregate():
    df = pd.concat([pd.read_csv(RES / f"e5_samples_{v}.csv") for v in VARIANTS], ignore_index=True)
    df.to_csv(RES / "e5_samples.csv", index=False)
    fits, walls = {}, {}
    for p in RES.glob("e5_part_*.json"):
        import json
        d = json.loads(p.read_text(encoding="utf-8"))
        fits.update(d["posthoc_critic_fits"])
        walls[p.stem] = d["wall_s"]
    big = df.groupby(["variant", "seed"]).true_norm12.transform(lambda x: x >= x.median())
    summ = df.groupby("variant").agg(n=("rho_12", "size"), rho_12=("rho_12", "mean"), sign_12=("sign_12", "mean"),
                                     top_12=("top_12", "mean"), rho_13=("rho_13", "mean"), sign_13=("sign_13", "mean"),
                                     top_13=("top_13", "mean"), n_null_12=("top_12", lambda x: int(x.isna().sum())),
                                     rho_nan=("rho_12", lambda x: int(x.isna().sum())))
    summ_big = df[big].groupby("variant").agg(rho_12=("rho_12", "mean"), sign_12=("sign_12", "mean"),
                                              top_12=("top_12", "mean"))
    per_seed = df.groupby(["variant", "seed"])[["rho_12", "sign_12", "top_12"]].mean().reset_index()
    diag = {}
    for v in VARIANTS:              # pooled diagnostics (post hoc, added after inspecting the first parts)
        d = df[df.variant == v]
        P = d[[f"pred_{c}" for c in range(13)]].values
        T = d[[f"true_{c}" for c in range(13)]].values
        diag[v] = {"pooled_rho_per_channel_median": float(np.nanmedian([spearmanr(P[:, c], T[:, c]).statistic
                                                                       for c in range(12)])),
                   "rho_sum12_across_samples": float(spearmanr(P[:, :12].sum(1), T[:, :12].sum(1)).statistic),
                   "rho_cost_across_samples": float(spearmanr(P[:, 12], T[:, 12]).statistic),
                   "norm_ratio_pred_true_median": float(np.median(np.linalg.norm(P[:, :12], axis=1) /
                                                                  np.maximum(np.linalg.norm(T[:, :12], axis=1), 1e-12))),
                   "true_abs_median": float(np.median(np.abs(T[:, :12]))),
                   "chance_top": 1 / 12, "chance_sign": 0.5}
    out = {"n_per_variant_seed": N_PER, "diagnostics_posthoc": diag, "summary": summ.reindex(VARIANTS).reset_index().to_dict(orient="records"),
           "summary_large_effect_half_posthoc": summ_big.reindex(VARIANTS).reset_index().to_dict(orient="records"),
           "per_seed": per_seed.to_dict(orient="records"), "posthoc_critic_fits": fits, "gamma": GAMMA,
           "wall_s_parts": walls, "env": env_info(), "code_sha256": code_hashes()}
    save_json(out, "e5_attribution.json")
    print(summ.reindex(VARIANTS).round(3).to_string())
    print(summ_big.reindex(VARIANTS).round(3).to_string())
    print(fits)
    print(pd.DataFrame(diag).T.round(3).to_string())
    from e5_figures import make_figures
    make_figures()


def _np_out(net, O):
    import torch
    with torch.no_grad():
        return net(torch.as_tensor(O, dtype=torch.float32)).numpy().astype(np.float64)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=[])
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.variants:
        main(a.variants)
    if a.aggregate:
        aggregate()
