"""E6 Adaptive adversary (C5a): blue trained against scripted/random reds vs co-trained against a learned red.

The red learner acts only through the abstract 7-action pressure interface inside the ODE (src/agents.py).
Per development seed s and blue variant V (the best E4 variant on development data, fixed before this run):
  blue_E4    E4 final policy (trained vs the development reds: S1, S2, S3, random, switcher);
  co-training, rounds r = 1..R (fictitious play):
    red_r    PPO red, warm-started from red_{r-1}, trained N_RED episodes against blue_{r-1} (blue_0 = blue_E4);
    blue_r   blue_{r-1} trained N_BLUE more episodes; each episode's red = a learned red drawn uniformly from
             {red_1..red_r} with probability 1/2, else a development red;
  blue_ctrl  control for the extra training: blue_E4 trained R * N_BLUE more episodes against development reds only;
  exploiters a fresh red (uniform initial policy) trained N_EXPL episodes against each final blue (E4, ctrl, co).
Attempt 1 (N_RED = 256, exploiters 256, red_1 as exploiter of blue_E4) left the reds in their initial dip
(ROUNDS R9); kept in results/e6_attempt1/.
Evaluation (stream "eval", 20 episodes per red, paired, common random numbers): each final blue vs the development
reds, the last co-training red red_R, and every exploiter.
Usage: e6_adversary.py --seed s   (one job per seed);  e6_adversary.py --aggregate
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

from src.agents import BlueTrainer, RedTrainer, to_numpy  # noqa: E402
from src.causal import e4_masks  # noqa: E402
from src.common import RES, code_hashes, env_info, save_json  # noqa: E402
from src.config import DEV_SEEDS, STREAMS, EnvConfig  # noqa: E402
from src.evaluation import eval_block  # noqa: E402
from src.red import DEV_REDS  # noqa: E402

NJOBS = int(os.environ.get("D3_NJOBS", "2"))
_C = json.loads((RES / "e6_config.json").read_text(encoding="utf-8")) if (RES / "e6_config.json").exists() else {}
R_ROUNDS = int(_C.get("R", 2))
N_RED = int(_C.get("N_RED", 256))
N_BLUE = int(_C.get("N_BLUE", 320))
N_EXPL = int(_C.get("N_EXPL", N_RED))
N_EVAL = 20


def best_variant():
    return json.loads((RES / "e6_config.json").read_text(encoding="utf-8"))["blue_variant"]


def run_seed(seed):
    import torch
    assert seed in DEV_SEEDS
    t0 = time.perf_counter()
    V = best_variant()
    cfg = EnvConfig()
    cfg_dict = cfg.to_dict()
    mask = e4_masks(RES, seed).get(V)
    d = torch.load(RES / "e4_runs" / f"{V}_seed{seed}" / "model_final.pt", weights_only=False)
    hp = d["hp"]
    init_E4 = {"pi": d["pi"], "vf": d["vf"], "U": d["U"]}
    out_dir = RES / "e6_runs" / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = {"variant": V, "seed": seed, "rounds": [], "R": R_ROUNDS, "N_RED": N_RED, "N_BLUE": N_BLUE,
           "N_EXPL": N_EXPL}
    with Parallel(n_jobs=NJOBS) as par:
        blue = BlueTrainer(V, seed, cfg, mask=mask, hp=hp, njobs=NJOBS, init=init_E4, stream=STREAMS["train"],
                           ep_offset=300_000)
        W_E4 = to_numpy(blue.pi)
        red = None
        reds = []
        exploiters = {}
        for r in range(1, R_ROUNDS + 1):
            rt = RedTrainer(seed, cfg, hp=hp, njobs=NJOBS, init=None if red is None else red.state(),
                            stream=STREAMS["train"], ep_offset=200_000 + 10_000 * r)
            rt.train(N_RED, to_numpy(blue.pi), par, label=f"e6 r{r} ")
            red = rt
            reds.append(to_numpy(rt.pi))
            pool = list(reds)

            def sampler(rng, pool=pool):
                if rng.random() < 0.5:
                    return ("learned", pool[int(rng.integers(len(pool)))])
                return DEV_REDS[int(rng.integers(len(DEV_REDS)))]
            blue.train(N_BLUE, sampler, par, label=f"e6 r{r} co ")
            log["rounds"].append({"round": r, "red_history": rt.history, "blue_history": blue.history[-N_BLUE // 16:]})
        W_co = to_numpy(blue.pi)
        ctrl = BlueTrainer(V, seed, cfg, mask=mask, hp=hp, njobs=NJOBS, init=init_E4, stream=STREAMS["train"],
                           ep_offset=400_000)
        ctrl.train(R_ROUNDS * N_BLUE, lambda rng: DEV_REDS[int(rng.integers(len(DEV_REDS)))], par, label="e6 ctrl ")
        W_ctrl = to_numpy(ctrl.pi)
        expl_hist = {}
        for tag, Wb, off in (("E4", W_E4, 520_000), ("ctrl", W_ctrl, 500_000), ("co", W_co, 510_000)):
            ex = RedTrainer(seed, cfg, hp=hp, njobs=NJOBS, stream=STREAMS["train"], ep_offset=off)
            ex.train(N_EXPL, Wb, par, label=f"e6 exploit-{tag} ")
            exploiters[tag] = to_numpy(ex.pi)
            expl_hist[tag] = ex.history
        log["exploiter_history"] = expl_hist
        t_train = time.perf_counter() - t0
        blues = {"E4": W_E4, "ctrl": W_ctrl, "co": W_co}
        red_specs = [(r, r) for r in DEV_REDS] + [(("learned", reds[-1]), "learned_final")] + \
                    [(("learned", W), f"exploiter_{k}") for k, W in exploiters.items()]
        jobs = [delayed(eval_block)(f"blue_{b}", ("np", Wb), cfg_dict, seed, spec, lab, list(range(N_EVAL)),
                                    STREAMS["eval"]) for b, Wb in blues.items() for spec, lab in red_specs]
        res = par(jobs)
    df = pd.DataFrame([r for b in res for r in b])
    df.to_csv(RES / f"e6_eval_seed{seed}.csv", index=False)
    np.savez_compressed(out_dir / "policies.npz", **{f"blue_{k}_{n}": v for k, W in blues.items() for n, v in W.items()},
                        **{f"red_final_{n}": v for n, v in reds[-1].items()},
                        **{f"exploiter_{k}_{n}": v for k, W in exploiters.items() for n, v in W.items()})
    log.update({"wall_s": time.perf_counter() - t0, "t_train_s": t_train, "env": env_info(),
                "code_sha256": code_hashes()})
    save_json(log, f"e6_runs/seed{seed}/log.json")
    print(df.groupby(["variant", "red"]).return_scalar.mean().unstack().round(3).to_string())


def aggregate():
    dfs = [pd.read_csv(RES / f"e6_eval_seed{s}.csv") for s in DEV_SEEDS if (RES / f"e6_eval_seed{s}.csv").exists()]
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(RES / "e6_eval_episodes.csv", index=False)
    per_seed = df.groupby(["variant", "red", "seed"]).agg(ret=("return_scalar", "mean"), L=("L_sum", "mean"),
                                                         cost=("cost", "mean")).reset_index()
    df["red_class"] = np.where(df.red.isin(DEV_REDS), "dev", df.red)
    cls = df.groupby(["variant", "red_class", "seed"]).return_scalar.mean().reset_index()
    tab = cls.groupby(["variant", "red_class"]).return_scalar.agg(["mean", "min", "max"]).reset_index()
    diffs = {}
    piv = cls.pivot_table(index=["red_class", "seed"], columns="variant", values="return_scalar")
    for a, b in (("blue_co", "blue_E4"), ("blue_co", "blue_ctrl"), ("blue_ctrl", "blue_E4")):
        dd = (piv[a] - piv[b]).unstack(0)
        diffs[f"{a}-{b}"] = {c: {"mean": float(dd[c].mean()), "per_seed": dd[c].tolist(),
                                 "k_better": int((dd[c] > 0).sum())} for c in dd.columns}
    logs = {s: json.loads((RES / "e6_runs" / f"seed{s}" / "log.json").read_text(encoding="utf-8"))
            for s in DEV_SEEDS if (RES / "e6_runs" / f"seed{s}" / "log.json").exists()}
    out = {"blue_variant": best_variant(), "R": R_ROUNDS, "N_RED": N_RED, "N_BLUE": N_BLUE, "N_EXPL": N_EXPL,
           "table_by_red_class": tab.to_dict(orient="records"), "per_seed_by_red": per_seed.to_dict(orient="records"),
           "paired_diffs": diffs, "wall_s_by_seed": {s: l["wall_s"] for s, l in logs.items()},
           "red_learning": {s: [rd["red_history"][-1] for rd in l["rounds"]] for s, l in logs.items()},
           "red_curves": {s: {f"round{rd['round']}": [h["red_return"] for h in rd["red_history"]] for rd in l["rounds"]}
                          | {f"exploiter_{k}": [h["red_return"] for h in v] for k, v in l.get("exploiter_history", {}).items()}
                          for s, l in logs.items()},
           "env": env_info(), "code_sha256": code_hashes()}
    save_json(out, "e6_adversary.json")
    print(tab.round(3).to_string())
    print(json.dumps(diffs, indent=1))
    from e6_figures import make_figures
    make_figures()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.seed is not None:
        run_seed(a.seed)
    if a.aggregate:
        aggregate()
