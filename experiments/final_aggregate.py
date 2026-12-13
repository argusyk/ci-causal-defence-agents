"""Final-run aggregation (seeds 3-7): statistics as pre-registered (SPEC 5.3, FROZEN_CONFIG.final_protocol).

Unit of analysis = seed (environment draw + training seed). Per seed, a policy's value is the mean over its
evaluation episodes (20 per red; the development reds S1, S2, S3, random, switcher unless stated otherwise).
For two policies a, b evaluated on the same episodes (common random numbers): d_s = value_a,s - value_b,s, and
  mean d, exact bootstrap 95% CI of the mean over seeds (all n^n = 3125 ordered resamples of the 5 seeds,
  percentile 2.5 / 97.5; deterministic), k/5 = #seeds with d_s > 0, exact two-sided sign-flip p over the 2^5 = 32
  sign patterns (smallest attainable p = 2/32 = 0.0625, so with 5 seeds the intervals are descriptive).
For returns, d > 0 means a is better; for losses and costs d > 0 means a is higher (worse).
Inputs: results/final/*; outputs: results/final_*.json / .csv (figures: experiments/final_figures.py).
Run from research/:  .venv/Scripts/python.exe -E D3_causal_rl/experiments/final_aggregate.py [--dir D --seeds ...]
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import final_env  # noqa: E402

final_env.fix_user_site()   # same packages outside the Claude app (MSIX-redirected user site; final_env.py)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import src.common as C  # noqa: E402
from src.config import CHANNELS  # noqa: E402
from src.red import DEV_REDS  # noqa: E402

DEV_RES = C.RES
OUT = DEV_RES                       # output directory of the final_* files (--out; scratch for the smoke test)
VARIANTS = ["P-scalar", "P-dec", "P-cm-M1", "P-cm-learned", "P-cm-oracle", "P-tucker"]
BASES = ["B0", "B1", "B1-imputed", "B1-alarm", "B1-managed", "B2"]
HO_REDS = ["H1", "H2", "H3", "H4"]
MODELS = ["none", "d2_original", "d2_refined", "perfect", "d2_refined_drift"]
ODRIFT = "heldout_odrift"
LCOLS = [f"L_{c}" for c in CHANNELS[:12]]
ORACLE_NOTE = "B1, B1-imputed, B1-managed are oracle-informed (true compromise c_a), not observable by any blue policy"


# ------------------------------------------------------------------------------------------ statistics
def boot_ci(x):
    x = np.asarray(x, float)
    n = len(x)
    if n == 0 or np.isnan(x).any():
        return [np.nan, np.nan]
    if n > 7:
        rng = np.random.default_rng(12345)
        m = x[rng.integers(0, n, (20000, n))].mean(1)
    else:
        m = x[np.array(list(itertools.product(range(n), repeat=n)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def signflip_p(d):
    d = np.asarray(d, float)
    n = len(d)
    if n == 0 or np.isnan(d).any():
        return np.nan
    S = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    st = np.abs((S * d).mean(1))
    return float((st >= abs(d.mean()) - 1e-12).mean())


def describe(x):
    x = np.asarray(x, float)
    lo, hi = boot_ci(x)
    return {"mean": float(np.mean(x)), "ci95": [lo, hi], "min": float(np.min(x)), "max": float(np.max(x)),
            "per_seed": [float(v) for v in x], "n_seeds": int(len(x))}


def paired(a, b):
    """a, b: pd.Series indexed by seed (same seeds)."""
    idx = a.index.intersection(b.index)
    d = (a.loc[idx] - b.loc[idx]).astype(float)
    lo, hi = boot_ci(d.values)
    return {"mean": float(d.mean()), "ci95": [lo, hi], "k_pos": int((d > 0).sum()), "n_seeds": int(len(d)),
            "p_signflip": signflip_p(d.values), "per_seed": [float(v) for v in d.values],
            "seeds": [int(s) for s in idx]}


def flat(name, r):
    return {"comparison": name, "mean": r["mean"], "ci_lo": r["ci95"][0], "ci_hi": r["ci95"][1],
            "k_pos": f"{r['k_pos']}/{r['n_seeds']}", "p_signflip": r["p_signflip"]}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------ loaders
class Final:
    def __init__(self, d, seeds):
        self.d, self.seeds = Path(d), list(seeds)

    def cat(self, pattern, **kw):
        fs = [self.d / pattern.format(s=s) for s in self.seeds]
        return pd.concat([pd.read_csv(f, **kw) for f in fs if f.exists()], ignore_index=True)

    def baselines(self):
        """B0 / B1 / B2 (E2), B1-imputed, B1-alarm and B1-managed under D2 refined: development reds, eval stream."""
        e2 = self.cat("e2_episodes_seed{s}.csv").drop(columns=["policy"]).rename(columns={"base": "variant"})
        imp = self.cat("e2_b1_imputed_seed{s}.csv")
        ba = self.cat("e2_b1_alarm_seed{s}.csv")
        b1a = ba[(ba.obs_model == "d2_refined")]
        return pd.concat([e2, imp, b1a], ignore_index=True), ba, imp


def seed_means(df, keys=("variant",), val="return_scalar"):
    return df.groupby(list(keys) + ["seed"])[val].mean()


# ------------------------------------------------------------------------------------------ E3
def agg_e3(F):
    import e3_causal_discovery as E3
    from src.causal import N_LEARN, TAU_REL, W_LEARN, e4_masks
    out = {"settings": {"tau_rel": TAU_REL, "n_learn": N_LEARN, "W": W_LEARN}, "per_seed": {}}
    rows, per = [], []
    for s in F.seeds:
        p = json.loads((F.d / f"e3_seed{s}.json").read_text(encoding="utf-8"))
        per.append(p)
        m = e4_masks(F.d, s)
        M1, Ml, Mo = m["P-cm-M1"], m["P-cm-learned"], m["P-cm-oracle"]
        from src.causal import shd
        rec = {"M1_edges": int(M1[:, :12].sum()), "learned_edges": int(Ml[:, :12].sum()),
               "oracle_rel_edges": int(Mo[:, :12].sum()),
               "oracle_significance_edges": int(np.array(p["M_oracle"])[:, :12].sum()),
               "learned_vs_M1": shd(Ml, M1), "learned_vs_oracle_rel": shd(Ml, Mo), "oracle_rel_vs_M1": shd(Mo, M1),
               "M1_same_as_dev": None, "masks": {"P-cm-M1": M1, "P-cm-learned": Ml, "P-cm-oracle": Mo},
               "wall_s": p["wall_s"]}
        out["per_seed"][s] = rec
        for r in p["discovery"]:
            rows.append({k: v for k, v in r.items() if k != "p_values"})
    dev = json.loads((DEV_RES / "e3_causal_discovery.json").read_text(encoding="utf-8"))
    M1dev = np.array(dev["M1_structural_first_order"])
    for s in F.seeds:
        out["per_seed"][s]["M1_same_as_dev"] = bool(np.array_equal(out["per_seed"][s]["masks"]["P-cm-M1"], M1dev))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "final_e3_discovery.csv", index=False)
    main = df[df.W == 10].copy()
    main["edges"] = main["mask"].map(lambda m: int(np.array([int(c) for c in m]).reshape(3, 13)[:, :12].sum()))
    by_n = main.groupby("n").agg(n_runs=("shd_vs_M1", "size"), edges_mean=("edges", "mean"),
                                 shd_M1_mean=("shd_vs_M1", "mean"), shd_M1_sd=("shd_vs_M1", "std"),
                                 prec_M1=("precision_vs_M1", "mean"), rec_M1=("recall_vs_M1", "mean"),
                                 shd_oracle_mean=("shd_vs_oracle", "mean"),
                                 shd_oracle_sd=("shd_vs_oracle", "std")).reset_index()
    out["by_n_W10"] = by_n.to_dict(orient="records")
    # relevance-filtered masks by n (frozen tau; function from the frozen E3 script, output to results/final)
    E3.RES = F.d
    try:
        rel = E3.posthoc_relevance(per, df)
        out["relevance_filtered_by_n"] = [r for r in rel["summary"] if abs(r["tau"] - TAU_REL) < 1e-12]
    except Exception as e:  # pragma: no cover
        out["relevance_filtered_by_n"] = f"failed: {e!r}"
    for k in ("learned_edges", "oracle_rel_edges", "oracle_significance_edges"):
        out[f"{k}_by_seed"] = [out["per_seed"][s][k] for s in F.seeds]
    out["learned_vs_oracle_rel_shd_by_seed"] = [out["per_seed"][s]["learned_vs_oracle_rel"]["shd"] for s in F.seeds]
    out["learned_vs_M1_shd_by_seed"] = [out["per_seed"][s]["learned_vs_M1"]["shd"] for s in F.seeds]
    out["oracle_rel_vs_M1_shd_by_seed"] = [out["per_seed"][s]["oracle_rel_vs_M1"]["shd"] for s in F.seeds]
    C.save_json(out, "final_e3.json")
    return out


# ------------------------------------------------------------------------------------------ E2 + E4
def agg_e4(F):
    base, ba, imp = F.baselines()
    ev = F.cat("e4_eval_episodes_seed{s}.csv")
    cols = ["variant", "seed", "red", "episode", "L_sum", "cost", "return_scalar"] + LCOLS
    bcols = [c for c in cols + ["t_rec_max_s", "n_not_recovered"] if c in base.columns]
    allv = pd.concat([base[bcols], ev[cols + ["t_rec_max_s", "n_not_recovered", "n_harden", "n_isolate",
                                              "n_restore"]]], ignore_index=True)
    allv.to_csv(OUT / "final_e4_eval_with_baselines.csv", index=False)
    order = BASES + VARIANTS
    R = seed_means(allv)
    Lm = seed_means(allv, val="L_sum")
    Cm = seed_means(allv, val="cost")
    table = []
    for v in order:
        if v not in R.index.get_level_values(0):
            continue
        r = describe(R.loc[v].values)
        table.append({"variant": v, "ret_mean": r["mean"], "ret_ci_lo": r["ci95"][0], "ret_ci_hi": r["ci95"][1],
                      "ret_min": r["min"], "ret_max": r["max"], "L_sum": float(Lm.loc[v].mean()),
                      "cost": float(Cm.loc[v].mean())})
    tab = pd.DataFrame(table)
    ppo = tab[tab.variant.isin(VARIANTS)].sort_values("ret_mean", ascending=False).reset_index(drop=True)
    ppo["rank"] = np.arange(1, len(ppo) + 1)
    tab = tab.merge(ppo[["variant", "rank"]], on="variant", how="left")
    tab.to_csv(OUT / "final_e4_table.csv", index=False)
    # paired comparisons
    comps = {}
    refs = ["P-scalar", "P-dec", "B1-alarm", "B2", "B1-imputed", "B0"]
    for v in VARIANTS:
        for ref in refs:
            if v != ref:
                comps[f"{v} - {ref}"] = paired(R.loc[v], R.loc[ref])
    for a, b in (("P-cm-learned", "P-cm-M1"), ("P-cm-oracle", "P-cm-M1"), ("P-cm-learned", "P-cm-oracle"),
                 ("P-tucker", "P-cm-M1"), ("B1-alarm", "B2"), ("B2", "B0"), ("B1-alarm", "B1-imputed")):
        comps[f"{a} - {b}"] = paired(R.loc[a], R.loc[b])
    comps_L = {f"{v} - {ref}": paired(Lm.loc[v], Lm.loc[ref]) for v in VARIANTS for ref in ("B1-alarm", "B2")}
    comps_C = {f"{v} - {ref}": paired(Cm.loc[v], Cm.loc[ref]) for v in VARIANTS for ref in ("B1-alarm", "B2")}
    # full pairwise matrix (returns)
    mat = []
    for a in order:
        for b in order:
            if a != b and a in R.index.get_level_values(0) and b in R.index.get_level_values(0):
                mat.append(flat(f"{a} - {b}", paired(R.loc[a], R.loc[b])) | {"a": a, "b": b})
    pd.DataFrame(mat).to_csv(OUT / "final_e4_paired_all.csv", index=False)
    pd.DataFrame([flat(k, v) for k, v in comps.items()]).to_csv(OUT / "final_e4_paired.csv", index=False)
    by_red = allv.groupby(["variant", "red"]).return_scalar.mean().unstack().reindex(order)
    by_red_L = allv.groupby(["variant", "red"]).L_sum.mean().unstack().reindex(order)
    chan = allv.groupby("variant")[LCOLS].mean().reindex(order)
    acts = ev.groupby("variant")[["n_harden", "n_isolate", "n_restore"]].mean().reindex(VARIANTS)
    # E2 baseline table by red (final seeds)
    e2_by_red = base.groupby(["variant", "red"]).agg(L_sum=("L_sum", "mean"), cost=("cost", "mean"),
                                                     ret=("return_scalar", "mean")).reset_index()
    e2_by_red.to_csv(OUT / "final_e2_baselines_by_red.csv", index=False)
    chk = base[base.variant == "B1"].merge(imp, on=["seed", "red", "episode"], suffixes=("", "_imp"))
    # training runs
    runs = {}
    for v in VARIANTS:
        for s in F.seeds:
            p = F.d / "e4_runs" / f"{v}_seed{s}" / "meta.json"
            if p.exists():
                m = json.loads(p.read_text(encoding="utf-8"))
                h = pd.read_csv(F.d / "e4_runs" / f"{v}_seed{s}" / "history.csv")
                runs[f"{v}_seed{s}"] = {"episodes": m["episodes"], "wall_s": m["wall_s"], "mask": m.get("mask"),
                                        "t_decomp_per_fit_s": m.get("t_decomp_per_fit_s"),
                                        "decomp_share_of_training": m.get("decomp_share_of_training"),
                                        "train_return_last10": float(h.return_mean.tail(10).mean())}
    cur = []
    for v in VARIANTS:
        for s in F.seeds:
            p = F.d / "e4_runs" / f"{v}_seed{s}" / "history.csv"
            if p.exists():
                h = pd.read_csv(p)
                h["variant"], h["seed"] = v, s
                cur.append(h)
    pd.concat(cur, ignore_index=True).to_csv(OUT / "final_e4_learning_curves.csv", index=False)
    dev = json.loads((DEV_RES / "e4_learning.json").read_text(encoding="utf-8"))
    out = {"seeds": F.seeds, "unit": "seed mean over 100 evaluation episodes (5 development reds x 20, stream eval)",
           "table": tab.to_dict(orient="records"), "ppo_ranking": ppo[["rank", "variant", "ret_mean", "ret_ci_lo",
                                                                     "ret_ci_hi"]].to_dict(orient="records"),
           "paired_return": comps, "paired_L_sum": comps_L, "paired_cost": comps_C,
           "return_by_red": by_red.reset_index().to_dict(orient="records"),
           "L_sum_by_red": by_red_L.reset_index().to_dict(orient="records"),
           "L_channels": chan.reset_index().to_dict(orient="records"),
           "actions_per_episode": acts.reset_index().to_dict(orient="records"),
           "B1_imputed_L_check_max_abs_diff": float(np.abs(chk.L_sum - chk.L_sum_imp).max()) if len(chk) else None,
           "best_ppo_final_descriptive": str(ppo.variant.iloc[0]),
           "development_reference": {"summary_seed_level": dev["summary_seed_level"],
                                     "source": "results/e4_learning.json (development seeds 0-2)"},
           "runs": runs, "note": ORACLE_NOTE}
    C.save_json(out, "final_e4.json")
    e2out = {"by_red": e2_by_red.to_dict(orient="records"),
             "per_seed": base.groupby(["variant", "seed"]).return_scalar.mean().reset_index().to_dict(orient="records"),
             "b1_alarm_by_model": ba.groupby(["variant", "obs_model", "seed"]).return_scalar.mean().reset_index()
             .to_dict(orient="records"), "note": ORACLE_NOTE}
    C.save_json(e2out, "final_e2.json")
    return out, allv


# ------------------------------------------------------------------------------------------ E5 + K-step
def agg_e5(F):
    df = pd.concat([pd.read_csv(F.d / f"e5_samples_{v}.csv") for v in VARIANTS], ignore_index=True)
    df.to_csv(OUT / "final_e5_samples.csv", index=False)
    big = df.groupby(["variant", "seed"]).true_norm12.transform(lambda x: x >= x.median())
    summ = df.groupby("variant").agg(n=("rho_12", "size"), rho_12=("rho_12", "mean"), sign_12=("sign_12", "mean"),
                                     top_12=("top_12", "mean"), rho_13=("rho_13", "mean"),
                                     top_13=("top_13", "mean"),
                                     n_null_12=("top_12", lambda x: int(x.isna().sum()))).reindex(VARIANTS)
    summ_big = df[big].groupby("variant")[["rho_12", "sign_12", "top_12"]].mean().reindex(VARIANTS)
    ps = df.groupby(["variant", "seed"])[["rho_12", "sign_12", "top_12"]].mean()
    seed_level = {v: {m: describe(ps.loc[v][m].values) for m in ("rho_12", "sign_12", "top_12")} for v in VARIANTS}
    vs_scalar = {f"{v} - P-scalar": {m: paired(ps.loc[v][m], ps.loc["P-scalar"][m]) for m in ("rho_12", "top_12")}
                 for v in VARIANTS if v != "P-scalar"}
    vs_chance = {v: {"top_12 - 1/12": paired(ps.loc[v]["top_12"], ps.loc[v]["top_12"] * 0 + 1 / 12),
                     "sign_12 - 0.5": paired(ps.loc[v]["sign_12"], ps.loc[v]["sign_12"] * 0 + 0.5),
                     "rho_12 - 0": paired(ps.loc[v]["rho_12"], ps.loc[v]["rho_12"] * 0)} for v in VARIANTS}
    diag = {}
    for v in VARIANTS:
        d = df[df.variant == v]
        P = d[[f"pred_{c}" for c in range(13)]].values
        T = d[[f"true_{c}" for c in range(13)]].values
        diag[v] = {"pooled_rho_per_channel_median": float(np.nanmedian([spearmanr(P[:, c], T[:, c]).statistic
                                                                       for c in range(12)])),
                   "norm_ratio_pred_true_median": float(np.median(np.linalg.norm(P[:, :12], axis=1) /
                                                                  np.maximum(np.linalg.norm(T[:, :12], axis=1),
                                                                             1e-12))),
                   "true_abs_median": float(np.median(np.abs(T[:, :12])))}
    fits = {}
    for p in F.d.glob("e5_part_*.json"):
        fits.update(json.loads(p.read_text(encoding="utf-8"))["posthoc_critic_fits"])
    # K-step (R12 b, pre-registered reading applied to the final seeds: all seeds must pass)
    HS = (5, 15)
    kd = pd.concat([pd.read_csv(F.d / f"r12_kstep_samples_{v}.csv") for v in VARIANTS], ignore_index=True)
    kd.to_csv(OUT / "final_kstep_samples.csv", index=False)
    cols = [f"{t}{H}_{m}" for t in ("prim", "tail", "adv") for H in HS for m in ("rho", "sign", "top")]
    kps = kd.groupby(["variant", "seed"])[cols].mean()
    reading, informative = {}, False
    for v in VARIANTS:
        for H in HS:
            d = kps.loc[v]
            ok = bool(((d[f"prim{H}_top"] >= 2 / 12) & (d[f"prim{H}_rho"] >= 0.3)).all() and len(d) == len(F.seeds))
            reading[f"{v}_H{H}"] = {"top_per_seed": d[f"prim{H}_top"].tolist(), "rho_per_seed": d[f"prim{H}_rho"].tolist(),
                                    "n_seeds_pass": int(((d[f"prim{H}_top"] >= 2 / 12) & (d[f"prim{H}_rho"] >= 0.3)).sum()),
                                    "informative": ok}
            informative |= ok
    snr = {}
    for v in VARIANTS:
        d = kd[kd.variant == v]
        for H in HS:
            T = d[[f"t{H}_{c}" for c in range(12)]].values
            P = d[[f"p{H}_{c}" for c in range(12)]].values
            W = d[[f"w{H}_{c}" for c in range(12)]].values
            rms_t = np.sqrt((T ** 2).mean(0))
            snr[f"{v}_H{H}"] = {"snr_median_over_channels": float(np.median(rms_t / np.maximum(W.std(0), 1e-300))),
                                "critic_error_ratio_median": float(np.median(np.sqrt(((P - T) ** 2).mean(0)) /
                                                                             np.maximum(rms_t, 1e-300)))}
    ksumm = {v: {f"{t}{H}_{m}": describe(kps.loc[v][f"{t}{H}_{m}"].values) for t in ("prim", "tail", "adv")
                 for H in HS for m in ("rho", "top", "sign")} for v in VARIANTS}
    out = {"one_epoch": {"n_per_variant_seed": int(df.groupby(["variant", "seed"]).size().iloc[0]),
                         "summary_sample_level": summ.reset_index().to_dict(orient="records"),
                         "summary_large_effect_half": summ_big.reset_index().to_dict(orient="records"),
                         "seed_level": seed_level, "vs_P_scalar": vs_scalar, "vs_chance": vs_chance,
                         "diagnostics": diag, "posthoc_critic_fits": fits,
                         "chance": {"top_12": 1 / 12, "sign_12": 0.5, "rho_12": 0.0}},
           "kstep": {"n_per_variant_seed": int(kd.groupby(["variant", "seed"]).size().iloc[0]), "horizons": HS,
                     "seed_level": ksumm, "reading_preregistered": reading,
                     "rule": "informative if top-channel hit >= 1/6 and Spearman rho >= 0.3 in every seed (all 5) "
                             "for at least one variant at one horizon (primary, critic-only quantities)",
                     "attributions_informative": informative, "snr": snr,
                     "null_samples": kd.groupby("variant")[[f"prim{H}_top" for H in HS]].apply(
                         lambda x: x.isna().sum()).reset_index().to_dict(orient="records")}}
    C.save_json(out, "final_e5.json")
    rows = []
    for v in VARIANTS:
        r = {"variant": v}
        for m in ("rho_12", "sign_12", "top_12"):
            r[f"e5_{m}"] = seed_level[v][m]["mean"]
            r[f"e5_{m}_ci_lo"], r[f"e5_{m}_ci_hi"] = seed_level[v][m]["ci95"]
        for H in HS:
            for m in ("rho", "top"):
                x = ksumm[v][f"prim{H}_{m}"]
                r[f"kstep_H{H}_{m}"] = x["mean"]
                r[f"kstep_H{H}_{m}_ci_lo"], r[f"kstep_H{H}_{m}_ci_hi"] = x["ci95"]
            r[f"kstep_H{H}_snr"] = snr[f"{v}_H{H}"]["snr_median_over_channels"]
            r[f"kstep_H{H}_err_ratio"] = snr[f"{v}_H{H}"]["critic_error_ratio_median"]
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "final_e5.csv", index=False)
    return out


# ------------------------------------------------------------------------------------------ held-out data
def heldout_frames(F):
    a = F.cat("heldout_a_seed{s}.csv")
    b = F.cat("heldout_b_seed{s}.csv")
    df = pd.concat([a, b], ignore_index=True)
    cond = df["condition"] if "condition" in df else pd.Series(np.nan, index=df.index)
    om = df["obs_model"] if "obs_model" in df else pd.Series(np.nan, index=df.index)
    df["condition"] = np.where(cond.notna(), cond, np.where(om == ODRIFT, "odrift", "std"))
    df["red_class"] = np.where(df.red.isin(HO_REDS), "heldout", "dev")
    return df


# ------------------------------------------------------------------------------------------ E6
def agg_e6(F, ho):
    df = F.cat("e6_eval_seed{s}.csv")
    df.to_csv(OUT / "final_e6_eval_episodes.csv", index=False)
    df["red_class"] = np.where(df.red.isin(DEV_REDS), "dev", df.red)
    # held-out adversaries (standard observation model): blue_E4 = the E4 P-cm-M1 policy (identical weights)
    h = ho[(ho.condition == "std") & ho.red.isin(HO_REDS)]
    h = pd.concat([h[h.variant == "P-cm-M1"].assign(variant="blue_E4"), h[h.variant.isin(["blue_ctrl", "blue_co"])]])
    h = h.assign(red_class="heldout_all")
    h2 = h.assign(red_class=h.red)
    allc = pd.concat([df, h, h2], ignore_index=True)
    cls = allc.groupby(["variant", "red_class", "seed"]).return_scalar.mean()
    classes = ["dev", "learned_final", "exploiter_E4", "exploiter_ctrl", "exploiter_co", "heldout_all"] + HO_REDS
    tab, diffs = [], {}
    for c in classes:
        for b in ("blue_E4", "blue_ctrl", "blue_co"):
            if (b, c) in cls.index.droplevel(2):
                r = describe(cls.loc[(b, c)].values)
                tab.append({"red_class": c, "blue": b, "ret_mean": r["mean"], "ci_lo": r["ci95"][0],
                            "ci_hi": r["ci95"][1], "min": r["min"], "max": r["max"]})
        for a, b in (("blue_co", "blue_E4"), ("blue_co", "blue_ctrl"), ("blue_ctrl", "blue_E4")):
            try:
                diffs[f"{a} - {b} | {c}"] = paired(cls.loc[(a, c)], cls.loc[(b, c)])
            except KeyError:
                pass
    pd.DataFrame(tab).to_csv(OUT / "final_e6_table.csv", index=False)
    pd.DataFrame([flat(k, v) for k, v in diffs.items()]).to_csv(OUT / "final_e6_paired.csv", index=False)
    logs = {s: json.loads((F.d / "e6_runs" / f"seed{s}" / "log.json").read_text(encoding="utf-8")) for s in F.seeds}
    red = {}
    for s, lg in logs.items():
        rr = {}
        for rd in lg["rounds"]:
            hst = [x["red_return"] for x in rd["red_history"]]
            rr[f"round{rd['round']}"] = {"first5": float(np.mean(hst[:5])), "last5": float(np.mean(hst[-5:]))}
        for k, v in lg["exploiter_history"].items():
            hst = [x["red_return"] for x in v]
            rr[f"exploiter_{k}"] = {"first5": float(np.mean(hst[:5])), "last5": float(np.mean(hst[-5:])),
                                    "min5": float(min(np.convolve(hst, np.ones(5) / 5, "valid")))}
        red[s] = rr
    n_left_dip = sum(1 for s in red for k, v in red[s].items() if k.startswith("exploiter") and v["last5"] > v["first5"])
    out = {"blue_variant": logs[F.seeds[0]]["variant"], "N_EXPL": logs[F.seeds[0]]["N_EXPL"],
           "R": logs[F.seeds[0]]["R"], "N_RED": logs[F.seeds[0]]["N_RED"], "N_BLUE": logs[F.seeds[0]]["N_BLUE"],
           "table": tab, "paired": diffs, "red_learning": red,
           "exploiters_last5_above_first5": f"{n_left_dip}/{3 * len(F.seeds)}",
           "wall_s_by_seed": {s: lg["wall_s"] for s, lg in logs.items()},
           "note": "blue_E4 = E4 P-cm-M1 policy; blue_ctrl = +640 episodes vs development reds; blue_co = 2 rounds of "
                   "co-training (50% learned-red pool). Final-round red is in-sample for blue_co. Held-out H1-H4 "
                   "under the standard observation model (D2 refined)."}
    C.save_json(out, "final_e6.json")
    return out


# ------------------------------------------------------------------------------------------ E7 + O-drift
def agg_e7(F, ho, base_all):
    ev = F.cat("e7_eval_episodes_seed{s}.csv")
    dup = ev[(ev.obs_model == "d2_refined") & (ev.variant == "own")].assign(variant="refined_policy")
    ev = pd.concat([ev, dup], ignore_index=True)
    _, ba, imp = base_all
    b1a = ba[ba.variant == "B1-alarm"]
    # held-out O-drift rows over the development reds (comparable to the E7 grid)
    hod = ho[(ho.condition == "odrift") & ho.red.isin(DEV_REDS)].copy()
    hod["obs_model"] = ODRIFT
    m = {"P-cm-M1": "refined_policy", "B2": "B2", "B1-alarm": "B1-alarm"}
    od = hod[hod.variant.isin(m)].assign(variant=lambda x: x.variant.map(m))
    od_e7 = hod[hod.variant.str.startswith("e7_")]
    cols = ["variant", "obs_model", "seed", "red", "episode", "return_scalar", "L_sum", "cost"]
    allm = pd.concat([ev[cols], b1a[cols], od[cols], od_e7[cols]], ignore_index=True)
    allm.to_csv(OUT / "final_e7_eval_episodes.csv", index=False)
    S = allm.groupby(["variant", "obs_model", "seed"]).return_scalar.mean()
    models = MODELS + [ODRIFT]
    tab = []
    for v in ("own", "refined_policy", "B2", "B1-alarm"):
        for mo in models:
            if (v, mo) in S.index.droplevel(2):
                r = describe(S.loc[(v, mo)].values)
                tab.append({"policy": v, "obs_model": mo, "ret_mean": r["mean"], "ci_lo": r["ci95"][0],
                            "ci_hi": r["ci95"][1], "L_sum": float(allm[(allm.variant == v) & (allm.obs_model == mo)]
                                                                  .L_sum.mean()),
                            "cost": float(allm[(allm.variant == v) & (allm.obs_model == mo)].cost.mean())})
    for mo in ("none", "d2_original", "perfect", "d2_refined_drift"):
        k = f"e7_{mo}"
        if (k, ODRIFT) in S.index.droplevel(2):
            r = describe(S.loc[(k, ODRIFT)].values)
            tab.append({"policy": f"trained under {mo}", "obs_model": ODRIFT, "ret_mean": r["mean"],
                        "ci_lo": r["ci95"][0], "ci_hi": r["ci95"][1]})
    pd.DataFrame(tab).to_csv(OUT / "final_e7_table.csv", index=False)
    vod = {}
    for v in ("own", "refined_policy", "B2", "B1-alarm"):
        for mo in models[1:]:
            if (v, mo) in S.index.droplevel(2) and (v, "none") in S.index.droplevel(2):
                vod[f"{v} | {mo} - none"] = paired(S.loc[(v, mo)], S.loc[(v, "none")])
    mism = {}
    for mo in MODELS:
        if mo != "d2_refined":
            mism[f"own - refined_policy | {mo}"] = paired(S.loc[("own", mo)], S.loc[("refined_policy", mo)])
    # information / policy-class gap under perfect alarms
    B1 = base_all[0]
    b1 = B1[B1.variant.isin(["B1", "B1-imputed", "B1-managed"])].groupby(["variant", "seed"]).return_scalar.mean()
    gap = {"own - B1-alarm | perfect": paired(S.loc[("own", "perfect")], S.loc[("B1-alarm", "perfect")]),
           "own - B2 | perfect": paired(S.loc[("own", "perfect")], S.loc[("B2", "perfect")]),
           "B1-alarm | perfect - B1": paired(S.loc[("B1-alarm", "perfect")], b1.loc["B1"]),
           "B1-alarm | perfect - B1-imputed": paired(S.loc[("B1-alarm", "perfect")], b1.loc["B1-imputed"])}
    # held-out observation condition O-drift: change vs the standard model (D2 refined) and vs FPR-only drift
    odc = {}
    for v in ("refined_policy", "B2", "B1-alarm"):
        odc[f"{v} | O-drift - D2 refined"] = paired(S.loc[(v, ODRIFT)], S.loc[(v, "d2_refined")])
        odc[f"{v} | O-drift - drift (FPR only)"] = paired(S.loc[(v, ODRIFT)], S.loc[(v, "d2_refined_drift")])
        odc[f"{v} | O-drift - none"] = paired(S.loc[(v, ODRIFT)], S.loc[(v, "none")])
    for a, b in (("refined_policy", "B2"), ("refined_policy", "B1-alarm"), ("B1-alarm", "B2")):
        odc[f"{a} - {b} | O-drift"] = paired(S.loc[(a, ODRIFT)], S.loc[(b, ODRIFT)])
    for mo in ("none", "d2_original", "perfect", "d2_refined_drift"):
        k = f"e7_{mo}"
        if (k, ODRIFT) in S.index.droplevel(2):
            odc[f"trained under {mo} - refined_policy | O-drift"] = paired(S.loc[(k, ODRIFT)],
                                                                          S.loc[("refined_policy", ODRIFT)])
    out = {"blue_variant": "P-cm-M1", "table": tab, "value_of_detection_vs_none": vod,
           "own_vs_transferred": mism, "perfect_information_comparison": gap, "odrift": odc,
           "note": ORACLE_NOTE + "; O-drift rows: held-out evaluation (heldout_a/b), development reds only here"}
    C.save_json(out, "final_e7.json")
    pd.DataFrame([flat(k, v) for d in (vod, mism, gap, odc) for k, v in d.items()]).to_csv(
        OUT / "final_e7_paired.csv", index=False)
    return out


# ------------------------------------------------------------------------------------------ held-out summary
def agg_heldout(F, ho, base_all):
    """All frozen blue configurations under the sealed held-out conditions (standard model x H1-H4; O-drift x all
    nine adversaries). Policies whose decisions do not depend on alarms (B0, B1, B1-imputed, B1-managed) have
    identical trajectories under O-drift and are replicated from the standard condition."""
    ho = ho.copy()
    ind = ho[(ho.condition == "std") & ho.variant.isin(["B0", "B1", "B1-imputed", "B1-managed"])]
    base, _, _ = base_all
    ind_dev = base[base.variant.isin(["B0", "B1", "B1-imputed", "B1-managed"])].assign(condition="std")
    rep = pd.concat([ind, ind_dev], ignore_index=True).assign(condition="odrift", replicated=True)
    df = pd.concat([ho, rep], ignore_index=True)
    df["red_class"] = np.where(df.red.isin(HO_REDS), "heldout", "dev")
    df.to_csv(OUT / "final_heldout_episodes.csv", index=False)
    order = VARIANTS + ["blue_ctrl", "blue_co"] + [f"e7_{m}" for m in ("none", "d2_original", "perfect",
                                                                      "d2_refined_drift")] + BASES
    keys = [("std", "heldout"), ("odrift", "dev"), ("odrift", "heldout")]
    tab, per_red = [], []
    S = df.groupby(["variant", "condition", "red_class", "seed"]).return_scalar.mean()
    for (cnd, rc) in keys:
        for v in order:
            sub = df[(df.variant == v) & (df.condition == cnd) & (df.red_class == rc)]
            if sub.empty:
                continue
            r = describe(S.loc[(v, cnd, rc)].values)
            rec = {"condition": cnd, "reds": rc, "variant": v, "ret_mean": r["mean"], "ci_lo": r["ci95"][0],
                   "ci_hi": r["ci95"][1], "min": r["min"], "max": r["max"], "L_sum": float(sub.L_sum.mean()),
                   "cost": float(sub.cost.mean()),
                   "t_rec_max_s": float(sub.t_rec_max_s.mean()) if "t_rec_max_s" in sub and sub.t_rec_max_s.notna().any() else np.nan,
                   "n_not_recovered": float(sub.n_not_recovered.mean()) if "n_not_recovered" in sub and sub.n_not_recovered.notna().any() else np.nan}
            rec.update({c: float(sub[c].mean()) for c in LCOLS})
            tab.append(rec)
    for cnd in ("std", "odrift"):
        for red in (HO_REDS if cnd == "std" else DEV_REDS + HO_REDS):
            for v in order:
                sub = df[(df.variant == v) & (df.condition == cnd) & (df.red == red)]
                if sub.empty:
                    continue
                g = sub.groupby("seed").return_scalar.mean()
                per_red.append({"condition": cnd, "red": red, "variant": v, "ret_mean": float(g.mean()),
                                "ci_lo": boot_ci(g.values)[0], "ci_hi": boot_ci(g.values)[1],
                                "L_sum": float(sub.L_sum.mean()), "cost": float(sub.cost.mean()),
                                "red_effort": float(sub.red_effort.mean()) if "red_effort" in sub and sub.red_effort.notna().any() else np.nan})
    pd.DataFrame(tab).to_csv(OUT / "final_heldout_table.csv", index=False)
    pd.DataFrame(per_red).to_csv(OUT / "final_heldout_by_red.csv", index=False)
    comps = {}
    for (cnd, rc) in keys:
        for v in VARIANTS:
            for ref in ("P-scalar", "P-dec", "B1-alarm", "B2"):
                if v != ref:
                    try:
                        comps[f"{v} - {ref} | {cnd}, {rc} reds"] = paired(S.loc[(v, cnd, rc)], S.loc[(ref, cnd, rc)])
                    except KeyError:
                        pass
        for a, b in (("B1-alarm", "B2"), ("P-cm-learned", "P-cm-M1"), ("blue_co", "P-cm-M1"),
                     ("blue_co", "blue_ctrl"), ("blue_ctrl", "P-cm-M1")):
            try:
                comps[f"{a} - {b} | {cnd}, {rc} reds"] = paired(S.loc[(a, cnd, rc)], S.loc[(b, cnd, rc)])
            except KeyError:
                pass
    pd.DataFrame([flat(k, v) for k, v in comps.items()]).to_csv(OUT / "final_heldout_paired.csv", index=False)
    # rank stability: PPO ranking under each held-out condition vs the E4 ranking
    ranks = {}
    for (cnd, rc) in keys:
        m = {v: float(S.loc[(v, cnd, rc)].mean()) for v in VARIANTS if (v, cnd, rc) in S.index.droplevel(3)}
        ranks[f"{cnd}, {rc} reds"] = sorted(m, key=m.get, reverse=True)
    eff = df[df.red.isin(HO_REDS)].groupby("red").red_effort.mean().to_dict() if "red_effort" in df else {}
    out = {"spec": "_coordinator/D3_heldout_spec.md", "spec_sha256": "dad8802f951cd41b77da0a77ab07e4a4368cd1c2d41e6a4d55122ec072f976de",
           "conditions": {"std": "standard observation model (D2 refined, as in E4)",
                          "odrift": "held-out O-drift observation model (whole episode)"},
           "table": tab, "paired": comps, "ppo_ranking_by_condition": ranks, "mean_red_effort_heldout": eff,
           "replicated_note": "B0, B1, B1-imputed, B1-managed do not use alarms: their O-drift rows are copies of the "
                              "standard condition (identical trajectories under common random numbers)",
           "note": ORACLE_NOTE}
    C.save_json(out, "final_heldout.json")
    return out


# ------------------------------------------------------------------------------------------ compute + manifest
def compute_accounting(prefix="d3_final_"):
    hist = DEV_RES.parents[1] / ".locks" / "history.jsonl"
    rows = []
    for ln in hist.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(ln)
        except Exception:
            continue
        if str(e.get("tag", "")).startswith(prefix):
            rows.append(e)
    ends = [e for e in rows if e.get("event") == "end"]
    starts = [e for e in rows if e.get("event") == "start"]
    js = sum(float(e.get("elapsed_s", 0)) for e in ends)
    by = {}
    for e in ends:
        k = e["tag"][len(prefix):].split("_")[0]
        by[k] = by.get(k, 0.0) + float(e.get("elapsed_s", 0)) / 3600
    n_st = {}
    for e in starts:
        n_st[e["tag"]] = n_st.get(e["tag"], 0) + 1
    n_en = {}
    for e in ends:
        n_en[e["tag"]] = n_en.get(e["tag"], 0) + 1
    open_tags = sorted(t for t in n_st if n_st[t] > n_en.get(t, 0))
    # wall clock from the scheduler log (the CPU-guard history has no timestamps)
    wall = {}
    log = DEV_RES / "final_scheduler_log.txt"
    if log.exists():
        ts = []
        for ln in log.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                ts.append((time.mktime(time.strptime(ln[:19], "%Y-%m-%d %H:%M:%S")), ln[:19]))
            except ValueError:
                continue
        ts.sort()
        if ts:
            gaps = [(b[1], a[1], round((b[0] - a[0]) / 3600, 2)) for a, b in zip(ts, ts[1:]) if b[0] - a[0] > 1800]
            wall = {"first_log_line": ts[0][1], "last_log_line": ts[-1][1],
                    "wall_h": round((ts[-1][0] - ts[0][0]) / 3600, 2),
                    "log_silences_over_30min": [{"next_line": g[0], "previous_line": g[1], "h": g[2]} for g in gaps],
                    "silence_note": "a silence is either long jobs running (no log line) or an interruption; the PC reboot was 18:14-18:30 (scheduler restarted 19:06:50)"}
    return {"job_h_total": js / 3600, "job_h_by_kind": {k: round(v, 3) for k, v in by.items()},
            "n_jobs_finished": len(ends), "n_jobs_started": len(starts),
            "job_h_note": "sum of elapsed_s over CPU-guard 'end' events (includes short failed attempts; partial "
                          "runs killed by the PC reboot have no 'end' event and are not counted; they resumed "
                          "from checkpoints, see results/final/resume_events.jsonl)",
            "started_without_end": open_tags, "wall_clock": wall}


def manifest(F, outputs):
    froz = json.loads((DEV_RES / "FROZEN_CONFIG.json").read_text(encoding="utf-8"))
    code_now = {k: sha(DEV_RES.parent / k) for k in froz["sha256"]["code"]}
    changed = [k for k, v in code_now.items() if v != froz["sha256"]["code"][k]]
    from src.d1bridge import d1_hashes
    new_scripts = {f"experiments/{n}": sha(HERE / n) for n in ("final_run.py", "final_scheduler.py",
                                                              "final_heldout.py", "final_aggregate.py",
                                                              "final_figures.py", "final_resume.py",
                                                              "final_resume_check.py", "final_env.py",
                                                              "start_final_detached.ps1", "start_final_detached.cmd") if (HERE / n).exists()}
    m = {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "frozen_config_sha256": sha(DEV_RES / "FROZEN_CONFIG.json"),
         "frozen_code_files_changed_since_freeze": changed, "d1_unchanged": d1_hashes() == froz["sha256"]["d1"],
         "orchestration_scripts_sha256": new_scripts, "seeds": F.seeds,
         "outputs_sha256": {o: sha(OUT / o) for o in outputs if (OUT / o).exists()},
         "compute": compute_accounting()}
    C.save_json(m, "final_manifest.json")
    return m


def main(d, seeds, out_dir=None):
    global OUT
    F = Final(d, seeds)
    OUT = Path(out_dir) if out_dir else DEV_RES
    OUT.mkdir(parents=True, exist_ok=True)
    C.RES = OUT
    out = {}
    out["e3"] = agg_e3(F)
    base_all = F.baselines()
    out["e4"], _ = agg_e4(F)
    out["e5"] = agg_e5(F)
    ho = heldout_frames(F)
    out["e6"] = agg_e6(F, ho)
    out["e7"] = agg_e7(F, ho, base_all)
    out["heldout"] = agg_heldout(F, ho, base_all)
    try:
        from final_figures import make_all
        make_all(OUT, None if OUT == DEV_RES else OUT)
    except Exception as e:  # figures must not block the statistics
        print("figures failed:", repr(e))
    outs = ["final_e3.json", "final_e3_discovery.csv", "final_e2.json", "final_e2_baselines_by_red.csv",
            "final_e4.json", "final_e4_table.csv", "final_e4_paired.csv", "final_e4_paired_all.csv",
            "final_e4_eval_with_baselines.csv", "final_e4_learning_curves.csv", "final_e5.json", "final_e5.csv",
            "final_e5_samples.csv", "final_kstep_samples.csv", "final_e6.json", "final_e6_table.csv",
            "final_e6_paired.csv", "final_e6_eval_episodes.csv", "final_e7.json", "final_e7_table.csv",
            "final_e7_paired.csv", "final_e7_eval_episodes.csv", "final_heldout.json", "final_heldout_table.csv",
            "final_heldout_by_red.csv", "final_heldout_paired.csv", "final_heldout_episodes.csv"]
    m = manifest(F, outs)
    print(json.dumps({"ppo_ranking": out["e4"]["ppo_ranking"], "compute": m["compute"],
                      "frozen_changed": m["frozen_code_files_changed_since_freeze"]}, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(DEV_RES / "final"))
    ap.add_argument("--seeds", type=int, nargs="*", default=[3, 4, 5, 6, 7])
    ap.add_argument("--out", default=None, help="output directory of the final_* files (default results/)")
    a = ap.parse_args()
    main(a.dir, a.seeds, a.out)
