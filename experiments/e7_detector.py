"""E7 Detector coupling (C5b): value of detection for the best blue variant.

Observation models: none / D2-original / D2-refined / perfect / D2-refined under drift (development: FPR-only
drift, DEVIATIONS 13). The best E4 variant (fixed in results/e6_config.json before E6/E7) is retrained from scratch
under each observation model with the E4 protocol and budget (D2-refined = the E4 run itself) and evaluated under
the model it was trained with; in addition the D2-refined-trained policy and B2 are evaluated under every model
(mismatch / no retraining). B0 and B1 do not observe alarms (E2 numbers apply). Paired evaluation, stream "eval",
20 episodes per development red and seed.
Usage: e7_detector.py --train none --seed 0 ;  e7_detector.py --evaluate 0 ;  e7_detector.py --aggregate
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

from src.agents import BlueTrainer  # noqa: E402
from src.causal import e4_masks  # noqa: E402
from src.common import RES, code_hashes, env_info, save_json  # noqa: E402
from src.config import DEV_SEEDS, STREAMS, EnvConfig  # noqa: E402
from src.evaluation import eval_block  # noqa: E402
from src.red import DEV_REDS  # noqa: E402

NJOBS = int(os.environ.get("D3_NJOBS", "2"))
MODELS = ["none", "d2_original", "d2_refined", "perfect", "d2_refined_drift"]
N_EVAL = 20


def cfgjson():
    return json.loads((RES / "e6_config.json").read_text(encoding="utf-8"))


def train(model, seed):
    import torch
    assert seed in DEV_SEEDS and model in MODELS and model != "d2_refined"
    c = cfgjson()
    V = c["blue_variant"]
    d = torch.load(RES / "e4_runs" / f"{V}_seed{seed}" / "model_final.pt", weights_only=False)
    cfg = EnvConfig(obs_model=model)
    out = RES / "e7_runs" / f"{model}_seed{seed}"
    tr = BlueTrainer(V, seed, cfg, mask=e4_masks(RES, seed).get(V), hp=d["hp"], njobs=NJOBS, outdir=out,
                     stream=STREAMS["train"])
    t0 = time.perf_counter()
    with Parallel(n_jobs=NJOBS) as par:
        tr.train(int(d["episodes"]), lambda rng: DEV_REDS[int(rng.integers(len(DEV_REDS)))], par, label=f"e7 {model} ")
    tr.save("final")
    tr.save_history()
    save_json({"variant": V, "model": model, "seed": seed, "episodes": tr.episodes_done,
               "wall_s": time.perf_counter() - t0, "env": env_info(), "code_sha256": code_hashes()},
              f"e7_runs/{model}_seed{seed}/meta.json")


def load_W(path):
    from e4_learning import load_policy
    return load_policy(path)[0]


def evaluate(seeds):
    c = cfgjson()
    V = c["blue_variant"]
    b2 = json.loads((RES / "e2_baselines.json").read_text(encoding="utf-8"))["b2_selected"]
    for s in seeds:
        jobs = []
        ref = RES / "e4_runs" / f"{V}_seed{s}" / "model_final.pt"
        for m in MODELS:
            cd = EnvConfig(obs_model=m).to_dict()
            own = ref if m == "d2_refined" else RES / "e7_runs" / f"{m}_seed{s}" / "model_final.pt"
            specs = [("own", ("np", load_W(own))), ("B2", ("B2", b2["n_harden"], b2["n_iso"], b2["m_quiet"]))]
            if m != "d2_refined":     # under D2-refined the refined-trained policy is "own"
                specs.append(("refined_policy", ("np", load_W(ref))))
            for lab, spec in specs:
                for red in DEV_REDS:
                    jobs.append(delayed(eval_block)(lab, spec, cd, s, red, red, list(range(N_EVAL)), STREAMS["eval"]))
        res = Parallel(n_jobs=NJOBS, batch_size=1)(jobs)
        pd.DataFrame([r for b in res for r in b]).to_csv(RES / f"e7_eval_episodes_seed{s}.csv", index=False)


def aggregate():
    df = pd.concat([pd.read_csv(RES / f"e7_eval_episodes_seed{s}.csv") for s in DEV_SEEDS], ignore_index=True)
    dup = df[(df.obs_model == "d2_refined") & (df.variant == "own")].assign(variant="refined_policy")
    df = pd.concat([df, dup], ignore_index=True)
    # rule-based references (same episodes): B1-alarm per observation model; B1 / B1-imputed / B1-managed do not
    # observe alarms (oracle-informed, model-independent) and are replicated under every model for the table
    ref = []
    if (RES / "e2_b1_alarm.csv").exists():
        ba = pd.read_csv(RES / "e2_b1_alarm.csv")
        ref.append(ba[ba.variant == "B1-alarm"])
        bm = ba[ba.variant == "B1-managed"]
        ref += [bm.assign(obs_model=m) for m in MODELS]
    e2 = pd.read_csv(RES / "e2_episodes.csv")
    b1 = e2[e2.base == "B1"].assign(variant="B1")
    ref += [b1.assign(obs_model=m) for m in MODELS]
    if (RES / "e2_b1_imputed.csv").exists():
        bi = pd.read_csv(RES / "e2_b1_imputed.csv").assign(variant="B1-imputed")
        ref += [bi.assign(obs_model=m) for m in MODELS]
    df = pd.concat([df] + [r[df.columns.intersection(r.columns)] for r in ref], ignore_index=True)
    df.to_csv(RES / "e7_eval_episodes.csv", index=False)
    per_seed = df.groupby(["obs_model", "variant", "seed"]).agg(ret=("return_scalar", "mean"), L=("L_sum", "mean"),
                                                                cost=("cost", "mean"), nh=("n_harden", "mean"),
                                                                ni=("n_isolate", "mean"), nr=("n_restore", "mean")
                                                                ).reset_index()
    # information gap vs policy-class gap (coordinator request): all under the perfect observation model
    gap_rows = ["own", "B1-alarm", "B2", "B1-managed", "B1", "B1-imputed"]
    pp = per_seed[per_seed.obs_model == "perfect"].pivot_table(index="seed", columns="variant", values="ret")
    gap = {v: {"ret_mean": float(pp[v].mean()), "per_seed": pp[v].tolist()} for v in gap_rows if v in pp}
    tab = per_seed.groupby(["obs_model", "variant"]).agg(ret_mean=("ret", "mean"), ret_min=("ret", "min"),
                                                         ret_max=("ret", "max"), L=("L", "mean"), cost=("cost", "mean"),
                                                         n_harden=("nh", "mean"), n_isolate=("ni", "mean"),
                                                         n_restore=("nr", "mean")).reset_index()
    piv = per_seed.pivot_table(index=["variant", "seed"], columns="obs_model", values="ret")
    vod = {}
    for v in ("own", "refined_policy", "B2", "B1-alarm"):
        p = piv.loc[v]
        vod[v] = {m: {"mean_vs_none": float((p[m] - p["none"]).mean()), "per_seed": (p[m] - p["none"]).tolist()}
                  for m in MODELS if m in p}
    out = {"blue_variant": cfgjson()["blue_variant"], "table": tab.to_dict(orient="records"),
           "value_of_detection_vs_none": vod, "per_seed": per_seed.to_dict(orient="records"),
           "perfect_information_comparison": gap,
           "note": "B1, B1-imputed, B1-managed: oracle-informed (driven by the true compromise c_a), not observable; "
                   "model-independent, replicated under every observation model",
           "env": env_info(), "code_sha256": code_hashes()}
    save_json(out, "e7_detector.json")
    print(tab.round(3).to_string())
    print(json.dumps(vod, indent=1))
    print(json.dumps(gap, indent=1))
    from e7_figures import make_figures
    make_figures()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--evaluate", type=int, nargs="*", help="seeds to evaluate")
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.train:
        train(a.train, a.seed)
    if a.evaluate:
        evaluate(a.evaluate)
    if a.aggregate:
        aggregate()
