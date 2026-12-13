"""E4 Learning: PPO variants on development seeds 0-2 (C2, C3).

Variants (identical networks, learning rates, sample budgets; src/agents.py):
  P-scalar, P-dec, P-cm-M1 (structural first-order mask), P-cm-learned (relevance-filtered learned mask,
  tau = 0.05, n = 200 interventional episodes per seed), P-cm-oracle (relevance-filtered oracle mask), P-tucker.
  (Full reachability = all-ones mask = P-dec; not run separately.)
Training: RNG stream "train"; each episode's red drawn uniformly from the development reds (S1, S2, S3, random,
switcher); D2-refined alarms; batch 16 episodes per PPO iteration.
Usage:
  e4_learning.py --variant P-scalar --seed 0 --episodes 3200 --root e4_pilot --ckpt 800 1200 1600 2000 2400 3200
  e4_learning.py --variant P-dec --seed 1 --episodes N              (main runs, results/e4_runs/<variant>_seed<s>/)
  e4_learning.py --evaluate 0 1 2              paired evaluation of final policies vs development reds (per seed)
  e4_learning.py --aggregate                    learning curves, tables, figures
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import limit_threads  # noqa: E402

limit_threads(1)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from src.agents import HP, TUCKER_EVERY, TUCKER_RANKS, BlueTrainer, to_numpy  # noqa: E402
from src.causal import N_LEARN, TAU_REL, e4_masks  # noqa: E402
from src.common import RES, code_hashes, env_info, save_json  # noqa: E402
from src.config import DEV_SEEDS, STREAMS, EnvConfig  # noqa: E402
from src.evaluation import eval_block  # noqa: E402
from src.red import DEV_REDS  # noqa: E402

NJOBS = int(os.environ.get("D3_NJOBS", "2"))
VARIANTS = ["P-scalar", "P-dec", "P-cm-M1", "P-cm-learned", "P-cm-oracle", "P-tucker"]
N_EVAL = int(os.environ.get("E4_NEVAL", "20"))


def dev_red_sampler(rng):
    return DEV_REDS[int(rng.integers(len(DEV_REDS)))]


def load_policy(path):
    import torch
    from src.agents import mlp, OBS_DIM
    d = torch.load(path, weights_only=False)
    pi = mlp(OBS_DIM, 12, 0.01, 0)
    pi.load_state_dict(d["pi"])
    return to_numpy(pi), d


def train(variant, seed, episodes, root, ckpt, hp=None):
    assert seed in DEV_SEEDS, "development seeds only"
    cfg = EnvConfig()
    masks = e4_masks(RES, seed)
    out = RES / root / f"{variant}_seed{seed}"
    tr = BlueTrainer(variant, seed, cfg, mask=masks.get(variant), njobs=NJOBS, outdir=out, stream=STREAMS["train"],
                     hp=hp)
    t0 = time.perf_counter()
    with Parallel(n_jobs=NJOBS) as par:
        tr.train(episodes, dev_red_sampler, par, ckpt_at=set(ckpt), label=f"{root} ")
    wall = time.perf_counter() - t0
    tr.save("final")
    tr.save_history()
    tr.save_last_data()
    h = pd.DataFrame(tr.history)
    meta = {"variant": variant, "seed": seed, "episodes": tr.episodes_done, "wall_s": wall, "hp": tr.hp,
            "mask": None if tr.mask is None else tr.mask.astype(int), "obs_model": cfg.obs_model,
            "t_sim_s": float(h.t_sim_s.sum()), "t_update_s": float(h.t_update_s.sum()),
            "t_decomp_s": float(h.t_decomp_s.sum()), "n_decomp": len(tr.t_decomp),
            "t_decomp_per_fit_s": float(np.mean(tr.t_decomp)) if tr.t_decomp else None,
            "decomp_share_of_training": float(h.t_decomp_s.sum() / wall) if tr.t_decomp else None,
            "tucker": {"ranks": TUCKER_RANKS, "refit_every_iterations": TUCKER_EVERY,
                       "U_final": tr.U} if variant == "P-tucker" else None,
            "code_sha256": code_hashes(), "env": env_info()}
    save_json(meta, f"{root}/{variant}_seed{seed}/meta.json")
    print(f"done {variant} seed {seed}: {wall:.0f} s", flush=True)


def evaluate(root, seeds, tag="final"):
    cfg_dict = EnvConfig().to_dict()
    for s in seeds:
        jobs = []
        for v in VARIANTS:
            p = RES / root / f"{v}_seed{s}" / f"model_{tag}.pt"
            if not p.exists():
                print("missing", p)
                continue
            Wb, _ = load_policy(p)
            for red in DEV_REDS:
                jobs.append(delayed(eval_block)(v, ("np", Wb), cfg_dict, s, red, red, list(range(N_EVAL)),
                                                STREAMS["eval"]))
        res = Parallel(n_jobs=NJOBS, batch_size=1)(jobs)
        pd.DataFrame([r for b in res for r in b]).to_csv(RES / f"e4_eval_episodes_seed{s}.csv", index=False)


def evaluate_pilot(ckpts=(800, 1600, 2400, 3200)):
    """Seed-0 pilot checkpoints of P-scalar and P-dec (setting 3) on the E4 evaluation set: is the comparison at
    N = 1600 representative of longer training?"""
    cfg_dict = EnvConfig().to_dict()
    jobs = []
    for v in ("P-scalar", "P-dec"):
        for n in ckpts:
            Wb, _ = load_policy(RES / "e4_pilot_hp3" / f"{v}_seed0" / f"model_ep{n}.pt")
            for red in DEV_REDS:
                jobs.append(delayed(eval_block)(v, ("np", Wb), cfg_dict, 0, red, red, list(range(N_EVAL)),
                                                STREAMS["eval"], {"train_episodes": n}))
    res = Parallel(n_jobs=NJOBS, batch_size=1)(jobs)
    df = pd.DataFrame([r for b in res for r in b])
    df.to_csv(RES / "e4_pilot_eval.csv", index=False)
    print(df.groupby(["variant", "train_episodes"])[["return_scalar", "L_sum", "cost"]].mean().round(3).to_string())


def aggregate(root):
    from e4_figures import make_figures
    ev = pd.concat([pd.read_csv(RES / f"e4_eval_episodes_seed{s}.csv") for s in DEV_SEEDS], ignore_index=True)
    ev.to_csv(RES / "e4_eval_episodes.csv", index=False)
    e2 = pd.read_csv(RES / "e2_episodes.csv").rename(columns={"base": "variant"})
    imp = RES / "e2_b1_imputed.csv"
    allv = pd.concat([e2[ev.columns.intersection(e2.columns)], ev], ignore_index=True)
    if imp.exists():
        b1 = pd.read_csv(imp)
        allv = pd.concat([allv, b1[ev.columns.intersection(b1.columns)].assign(variant="B1-imputed")],
                         ignore_index=True)
    alarm = RES / "e2_b1_alarm.csv"          # B1-alarm under the E4 observation model (D2-refined)
    if alarm.exists():
        ba = pd.read_csv(alarm)
        ba = ba[(ba.variant == "B1-alarm") & (ba.obs_model == "d2_refined")]
        allv = pd.concat([allv, ba[ev.columns.intersection(ba.columns)]], ignore_index=True)
    allv.to_csv(RES / "e4_eval_with_baselines.csv", index=False)
    order = ["B0", "B1", "B1-imputed", "B1-alarm", "B2"] + VARIANTS
    per_seed = allv.groupby(["variant", "seed"]).agg(ret=("return_scalar", "mean"), L=("L_sum", "mean"),
                                                     cost=("cost", "mean")).reset_index()
    summ = per_seed.groupby("variant").agg(ret_mean=("ret", "mean"), ret_min=("ret", "min"), ret_max=("ret", "max"),
                                           L_mean=("L", "mean"), cost_mean=("cost", "mean")).reindex(order).dropna(how="all")
    by_red = allv.groupby(["variant", "red"]).return_scalar.mean().unstack().reindex(order).dropna(how="all")
    # paired seed-level differences vs P-scalar and vs P-dec
    piv = per_seed.pivot(index="seed", columns="variant", values="ret")
    diffs = {}
    for ref in ("P-scalar", "P-dec"):
        if ref in piv:
            diffs[ref] = {v: {"mean": float((piv[v] - piv[ref]).mean()), "per_seed": (piv[v] - piv[ref]).tolist(),
                              "k_better": int(((piv[v] - piv[ref]) > 0).sum())}
                          for v in piv.columns if v != ref}
    # learning curves (training return, smoothed later in figures)
    curves = []
    for v in VARIANTS:
        for s in DEV_SEEDS:
            p = RES / root / f"{v}_seed{s}" / "history.csv"
            if p.exists():
                h = pd.read_csv(p)
                h["variant"], h["seed"] = v, s
                curves.append(h)
    cur = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
    cur.to_csv(RES / "e4_learning_curves.csv", index=False)
    metas = {}
    for v in VARIANTS:
        for s in DEV_SEEDS:
            p = RES / root / f"{v}_seed{s}" / "meta.json"
            if p.exists():
                m = json.loads(p.read_text(encoding="utf-8"))
                metas[f"{v}_seed{s}"] = {k: m[k] for k in ("episodes", "wall_s", "t_sim_s", "t_update_s",
                                                           "t_decomp_s", "n_decomp", "t_decomp_per_fit_s",
                                                           "decomp_share_of_training", "mask") if k in m}
    out = {"variants": VARIANTS, "n_eval_per_red": N_EVAL, "summary_seed_level": summ.reset_index().to_dict(orient="records"),
           "return_by_red": by_red.reset_index().to_dict(orient="records"), "paired_diffs": diffs,
           "per_seed": per_seed.to_dict(orient="records"), "runs": metas, "hp": HP,
           "tau_rel": TAU_REL, "n_learn": N_LEARN, "env": env_info(), "code_sha256": code_hashes()}
    ppo = summ.loc[[v for v in VARIANTS if v in summ.index]]
    best = str(ppo.ret_mean.idxmax())
    out["best_variant_dev"] = best
    if (RES / "e6_config.json").exists():
        old_cfg = json.loads((RES / "e6_config.json").read_text(encoding="utf-8"))
        assert old_cfg["blue_variant"] == best, "best variant changed after E6/E7 were configured"
    else:
        save_json({"blue_variant": best,
                   "selected_by": "highest seed-mean evaluation return of the six PPO variants (E4)",
                   "n_train_episodes": int(np.median([m["episodes"] for m in metas.values()])) if metas else None,
                   "R": int(os.environ.get("E6_ROUNDS", "2")), "N_RED": int(os.environ.get("E6_NRED", "256")),
                   "N_BLUE": int(os.environ.get("E6_NBLUE", "320"))}, "e6_config.json")
    save_json(out, "e4_learning.json")
    print(summ.round(3).to_string())
    print(by_red.round(3).to_string())
    print(json.dumps(diffs, indent=1))
    make_figures()


def promote(src_root, variant, seed, n):
    """Use the checkpoint at n episodes of a (deterministic) run as the main E4 run of n episodes."""
    src = RES / src_root / f"{variant}_seed{seed}"
    dst = RES / "e4_runs" / f"{variant}_seed{seed}"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / f"model_ep{n}.pt", dst / "model_final.pt")
    shutil.copy(src / f"last_data_ep{n}.npz", dst / "last_data.npz")
    shutil.copy(src / f"history_ep{n}.csv", dst / "history.csv")
    h = pd.read_csv(dst / "history.csv")
    import torch
    d = torch.load(dst / "model_final.pt", weights_only=False)
    m = {"variant": variant, "seed": seed, "episodes": n, "promoted_from": f"{src_root}/{variant}_seed{seed} at {n}",
         "hp": d["hp"], "mask": None if d["mask"] is None else np.asarray(d["mask"]).astype(int),
         "t_sim_s": float(h.t_sim_s.sum()), "t_update_s": float(h.t_update_s.sum()),
         "t_decomp_s": float(h.t_decomp_s.sum()), "wall_s": float(h.t_iter_s.sum()),
         "n_decomp": int((h.t_decomp_s > 0).sum()),
         "t_decomp_per_fit_s": float(h.t_decomp_s[h.t_decomp_s > 0].mean()) if (h.t_decomp_s > 0).any() else None,
         "decomp_share_of_training": float(h.t_decomp_s.sum() / h.t_iter_s.sum()) if (h.t_decomp_s > 0).any() else None,
         "code_sha256": code_hashes(), "env": env_info()}
    save_json(m, f"e4_runs/{variant}_seed{seed}/meta.json")


def promote_pilot(n):
    """Training is deterministic given the seed: the main run of n episodes for seed 0 equals the first n episodes
    of the pilot. Copy the pilot checkpoint at n as the main run (P-scalar, P-dec, seed 0)."""
    for v in ("P-scalar", "P-dec"):
        src = RES / "e4_pilot_hp3" / f"{v}_seed0"
        dst = RES / "e4_runs" / f"{v}_seed0"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / f"model_ep{n}.pt", dst / "model_final.pt")
        shutil.copy(src / f"last_data_ep{n}.npz", dst / "last_data.npz")
        shutil.copy(src / f"history_ep{n}.csv", dst / "history.csv")
        m = json.loads((src / "meta.json").read_text(encoding="utf-8"))
        h = pd.read_csv(dst / "history.csv")
        m.update({"episodes": n, "promoted_from_pilot": True, "t_sim_s": float(h.t_sim_s.sum()),
                  "t_update_s": float(h.t_update_s.sum()), "wall_s": float(h.t_iter_s.sum())})
        save_json(m, f"e4_runs/{v}_seed0/meta.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--episodes", type=int)
    ap.add_argument("--root", default="e4_runs")
    ap.add_argument("--ckpt", type=int, nargs="*", default=[])
    ap.add_argument("--evaluate", type=int, nargs="*", help="seeds to evaluate")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--promote", type=int)
    ap.add_argument("--evaluate-pilot", action="store_true")
    ap.add_argument("--promote-run", nargs=4, metavar=("SRC_ROOT", "VARIANT", "SEED", "N"))
    ap.add_argument("--hp", default="", help="'alt' = HP_ALT pilot setting")
    a = ap.parse_args()
    if a.variant:
        from src.agents import HP_ALT, HP_ALT3
        train(a.variant, a.seed, a.episodes, a.root, a.ckpt,
              hp={"alt": HP_ALT, "alt3": HP_ALT3}.get(a.hp))
    if a.promote:
        promote_pilot(a.promote)
    if a.evaluate_pilot:
        evaluate_pilot()
    if a.promote_run:
        promote(a.promote_run[0], a.promote_run[1], int(a.promote_run[2]), int(a.promote_run[3]))
    if a.evaluate:
        evaluate(a.root, a.evaluate)
    if a.aggregate:
        aggregate(a.root)
