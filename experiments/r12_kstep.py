"""R12 (b): K-step attribution test (pre-registered in results/ROUNDS.md, block R12-PREREG).

Samples: E5's sample plan extended to 100 states per variant and seed (first 70 = E5), stream 4. Both branches
(a, a' = a with one group's action changed) re-simulated with common random numbers to the episode end.
Primary (critic only):  truth_H,c = sum_{t=1..H-1} g^t dr_c(k0+t);  pred_H,c = g dV_c(o_{k0+1}) - g^H dV_c(o_{k0+H})
Secondary: tail  sum_{t>=H} g^t dr_c  vs  g^H dV_c(o_{k0+H});  full H-step advantage difference vs full effect.
H in {5, 15}; windows truncated at the episode end (terminal value 0).
Usage: r12_kstep.py --variants P-scalar P-dec ... ;  r12_kstep.py --aggregate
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
from scipy.stats import spearmanr  # noqa: E402

from src.agents import NumpyPolicy, build_red, get_env, to_numpy  # noqa: E402
from src.common import RES, code_hashes, env_info, save_json  # noqa: E402
from src.config import DEV_SEEDS, EnvConfig  # noqa: E402
from e5_attribution import GAMMA, STREAM_ATTR, TOL, channel_values, load_model, posthoc_critic, sample_plan, \
    _np_out  # noqa: E402
from src.agents import HP  # noqa: E402

NJOBS = int(os.environ.get("D3_NJOBS", "2"))
N_PER = 100
HS = (5, 15)
ORIG = ["P-scalar", "P-dec", "P-cm-M1", "P-cm-learned", "P-cm-oracle", "P-tucker"]
WS = [f"{b}-ws" for b in ["P-scalar", "P-dec", "P-cm-M1", "P-cm-learned", "P-cm-oracle"]]
ACTS = ["noop", "harden", "isolate", "restore"]


def root_of(v):
    return "r12_runs" if v.endswith("-ws") else "e4_runs"


def branch_block(Wb, cfg_dict, seed, plan):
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
            act = pol.act(o0, env)
            if br == "a":
                a = act.copy()
            else:
                act = a.copy()
                act[g] = (a[g] + 1 + j) % 4
                a_alt = act.copy()
            R, O = [], []
            o, r, _, _ = env.step(act)
            R.append(r)
            O.append(o)
            for _ in range(k0 + 1, K):
                o, r, _, _ = env.step(pol.act(o, env))
                R.append(r)
                O.append(o)
            res[br] = (np.array(R), np.array(O))
        out.append({"seed": seed, "episode": e, "red": red, "k0": k0, "group": g, "a": a, "a_alt": a_alt,
                    "RA": res["a"][0], "RB": res["b"][0], "OA": res["a"][1].astype(np.float32),
                    "OB": res["b"][1].astype(np.float32)})
    return out


def metrics(p, t):
    ok = np.abs(t) > TOL
    if not ok.any():
        return np.nan, np.nan, np.nan
    rho = spearmanr(p, t).statistic if (np.ptp(p) > 0 and np.ptp(t) > 0) else np.nan
    return rho, float((np.sign(p[ok]) == np.sign(t[ok])).mean()), float(np.argmax(np.abs(p)) == np.argmax(np.abs(t)))


def action_class(a, b):
    pair = sorted([int(a), int(b)])
    if pair[0] == 0:
        return f"{ACTS[pair[1]]}-vs-noop"
    return "other"


def main(variants):
    t0 = time.perf_counter()
    cfg_dict = EnvConfig().to_dict()
    jobs, keys = [], []
    for v in variants:
        for s in DEV_SEEDS:
            pi, vf, d = load_model(v, s, root_of(v))
            plan = sample_plan(s, N_PER)
            for chunk in np.array_split(np.arange(N_PER), 5):
                jobs.append(delayed(branch_block)(to_numpy(pi), cfg_dict, s, [plan[i] for i in chunk]))
                keys.append(v)
    res = Parallel(n_jobs=NJOBS, batch_size=1)(jobs)
    t_sim = time.perf_counter() - t0
    rows, fits = [], {}
    by = {}
    for v, block in zip(keys, res):
        for smp in block:
            by.setdefault((v, smp["seed"]), []).append(smp)
    for v in variants:
        for s in DEV_SEEDS:
            smps = by[(v, s)]
            pi, vf, d = load_model(v, s, root_of(v))
            if v.startswith("P-scalar"):
                net, r2 = posthoc_critic(v, s, root=root_of(v))
                fits[f"{v}_seed{s}"] = r2
                vfun = (lambda O, net=net: _np_out(net, O) / HP["reward_scale"])
            else:
                vfun = (lambda O, vf=vf, d=d, v=v: channel_values(v, vf, d, O))
            for r in smps:
                L = len(r["RA"])                                  # K - k0 epochs from the decision on
                VA, VB = vfun(r["OA"].astype(np.float64)), vfun(r["OB"].astype(np.float64))   # V at o_{k0+t}, t=1..L
                dR = r["RA"] - r["RB"]                            # (L, 13)
                dV = VA - VB
                disc = GAMMA ** np.arange(L)
                full_true = (disc[:, None] * dR).sum(0)
                rec = {"variant": v, "seed": s, "episode": r["episode"], "red": r["red"], "k0": r["k0"],
                       "group": r["group"], "a": "".join(map(str, r["a"])), "a_alt": "".join(map(str, r["a_alt"])),
                       "cls": action_class(r["a"][r["group"]], r["a_alt"][r["group"]])}
                for H in HS:
                    Hc = min(H, L)
                    dVH = dV[H - 1] if H < L else np.zeros(13)    # terminal value 0 at/after the episode end
                    dV1 = dV[0] if L > 1 else np.zeros(13)
                    truth = (disc[1:Hc, None] * dR[1:Hc]).sum(0)
                    pred = GAMMA * dV1 - GAMMA ** H * dVH
                    tail_t = (disc[Hc:, None] * dR[Hc:]).sum(0)
                    tail_p = GAMMA ** H * dVH
                    adv_p = (disc[:Hc, None] * dR[:Hc]).sum(0) + GAMMA ** H * dVH
                    wret = (disc[1:Hc, None] * r["RA"][1:Hc]).sum(0)   # branch-a window return (for SNR)
                    for tag, (p_, t_) in {"prim": (pred, truth), "tail": (tail_p, tail_t),
                                          "adv": (adv_p, full_true)}.items():
                        rho, sg, top = metrics(p_[:12], t_[:12])
                        rec.update({f"{tag}{H}_rho": rho, f"{tag}{H}_sign": sg, f"{tag}{H}_top": top})
                    for c in range(12):
                        rec[f"t{H}_{c}"] = float(truth[c])
                        rec[f"p{H}_{c}"] = float(pred[c])
                        rec[f"w{H}_{c}"] = float(wret[c])
                rows.append(rec)
    df = pd.DataFrame(rows)
    tag = "_".join(variants)
    for v in variants:
        df[df.variant == v].to_csv(RES / f"r12_kstep_samples_{v}.csv", index=False)
    save_json({"posthoc_R2": fits, "t_sim_s": t_sim, "wall_s": time.perf_counter() - t0}, f"r12_kstep_part_{tag}.json")


def aggregate():
    vs = [v for v in ORIG + WS if (RES / f"r12_kstep_samples_{v}.csv").exists()]
    df = pd.concat([pd.read_csv(RES / f"r12_kstep_samples_{v}.csv") for v in vs], ignore_index=True)
    df.to_csv(RES / "r12_kstep_samples.csv", index=False)
    cols = [f"{t}{H}_{m}" for t in ("prim", "tail", "adv") for H in HS for m in ("rho", "sign", "top")]
    per_seed = df.groupby(["variant", "seed"])[cols].mean().reset_index()
    summ = per_seed.groupby("variant")[cols].mean().reindex(vs)
    n_null = df.groupby("variant")[[f"prim{H}_top" for H in HS]].apply(lambda x: x.isna().sum()).reindex(vs)
    # pre-registered reading on the primary quantities
    reading = {}
    informative = False
    for v in vs:
        for H in HS:
            d = per_seed[per_seed.variant == v]
            ok = bool(((d[f"prim{H}_top"] >= 2 / 12) & (d[f"prim{H}_rho"] >= 0.3)).all() and len(d) == 3)
            reading[f"{v}_H{H}"] = {"top_per_seed": d[f"prim{H}_top"].tolist(), "rho_per_seed": d[f"prim{H}_rho"].tolist(),
                                    "informative": ok}
            informative |= ok
    by_cls = df.groupby(["cls"])[[f"prim{H}_{m}" for H in HS for m in ("rho", "sign", "top")]].mean()
    n_cls = df.groupby("cls").size()
    snr = {}
    for v in vs:
        d = df[df.variant == v]
        for H in HS:
            T = d[[f"t{H}_{c}" for c in range(12)]].values
            P = d[[f"p{H}_{c}" for c in range(12)]].values
            W = d[[f"w{H}_{c}" for c in range(12)]].values
            rms_t = np.sqrt((T ** 2).mean(0))
            snr[f"{v}_H{H}"] = {"snr_median_over_channels": float(np.median(rms_t / np.maximum(W.std(0), 1e-300))),
                                "snr_per_channel": (rms_t / np.maximum(W.std(0), 1e-300)).tolist(),
                                "critic_error_ratio_median": float(np.median(np.sqrt(((P - T) ** 2).mean(0)) /
                                                                             np.maximum(rms_t, 1e-300))),
                                "true_abs_median": float(np.median(np.abs(T)))}
    fits = {}
    for p in RES.glob("r12_kstep_part_*.json"):
        fits.update(json.loads(p.read_text(encoding="utf-8"))["posthoc_R2"])
    out = {"n_per_variant_seed": N_PER, "horizons": HS, "summary": summ.reset_index().to_dict(orient="records"),
           "per_seed": per_seed.to_dict(orient="records"), "null_samples": n_null.reset_index().to_dict(orient="records"),
           "reading": reading, "attributions_informative": informative,
           "by_action_class": by_cls.reset_index().to_dict(orient="records"), "n_by_class": n_cls.to_dict(),
           "snr": snr, "posthoc_critic_R2": fits, "env": env_info(), "code_sha256": code_hashes()}
    save_json(out, "r12_kstep.json")
    pd.set_option("display.width", 200)
    print(summ[[f"prim{H}_{m}" for H in HS for m in ("rho", "sign", "top")]].round(3).to_string())
    print(summ[[f"tail{H}_{m}" for H in HS for m in ("rho", "top")] + [f"adv{H}_{m}" for H in HS for m in ("rho", "top")]
               ].round(3).to_string())
    print("informative:", informative)
    print(by_cls.round(3).to_string(), n_cls.to_dict())
    print({k: (round(x["snr_median_over_channels"], 3), round(x["critic_error_ratio_median"], 2)) for k, x in snr.items()})
    from r12_figures import kstep_figures
    kstep_figures()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=[])
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.variants:
        main(a.variants)
    if a.aggregate:
        aggregate()
