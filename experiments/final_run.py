"""Final-run task runner (seeds 3-7; FROZEN_CONFIG.json status FROZEN). Orchestration only: every task calls the
FROZEN experiment functions unchanged; this file only redirects their output directory to results/final/, lets the
final seeds pass the development-seed guards and sets E6's exploiter length to the frozen N_EXPL = 1536.

Redirection (module attributes set in this process before the call; the worker processes only run rollouts /
evaluations, which do not use these attributes):
  src.common.RES (save_json target) and <module>.RES of e3/e4/e5/r12_kstep/e6/e7  -> results/final
  <module>.DEV_SEEDS of e4 (train guard), e5 / r12_kstep (seed loop), e6 / e7 (guards) -> the final seeds
  e6_adversary.N_EXPL -> FROZEN_CONFIG e6.N_EXPL (1536); R, N_RED, N_BLUE are checked against FROZEN_CONFIG
Inputs written once into results/final/ by `setup`: e6_config.json (frozen E6 settings: blue P-cm-M1, R 2,
N_RED 768, N_BLUE 320, N_EXPL 1536) and e2_baselines.json (only the frozen B2 thresholds, read by e7.evaluate).

Tasks (one CPU-guard job each, D3_NJOBS = 2 workers):
  setup                      write the two input files (light)
  e3 SEED                    e3_causal_discovery.per_seed               -> final/e3_seed{s}.json (+ rollouts, oracle)
  e2 SEED                    B0/B1/B2 (e2_baselines.run_block), B1-imputed (e2_b1_imputed.block), B1-alarm under
                             the five models and B1-managed (e2_b1_alarm.block); stream eval, 20 episodes x 5 reds
                             -> final/e2_episodes_seed{s}.csv, e2_b1_imputed_seed{s}.csv, e2_b1_alarm_seed{s}.csv
  e4 VARIANT SEED            e4_learning.train(N = 1600)                -> final/e4_runs/<variant>_seed{s}/meta.json
  e4eval SEED                e4_learning.evaluate                       -> final/e4_eval_episodes_seed{s}.csv
  e5 VARIANTS...             e5_attribution.main (all final seeds)      -> final/e5_part_<variants>.json
  kstep VARIANTS...          r12_kstep.main (all final seeds)           -> final/r12_kstep_part_<variants>.json
  e6 SEED                    e6_adversary.run_seed (N_EXPL 1536)        -> final/e6_runs/seed{s}/log.json
  e7 MODEL SEED              e7_detector.train                          -> final/e7_runs/<model>_seed{s}/meta.json
  e7eval SEED                e7_detector.evaluate                       -> final/e7_eval_episodes_seed{s}.csv
  hoa SEED / hob SEED        held-out evaluation (final_heldout.py)     -> final/heldout_{a,b}_seed{s}.csv
--smoke: tiny sizes, development seed 0, output in the scratch directory given by D3_SMOKE_DIR (pipeline check only).
Run from research/:  .venv/Scripts/python.exe -E D3_causal_rl/experiments/final_run.py <task> [args]
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import final_env  # noqa: E402

final_env.fix_user_site()   # same packages outside the Claude app (MSIX-redirected user site; final_env.py)

SMOKE = "--smoke" in sys.argv
if SMOKE:
    sys.argv.remove("--smoke")
    os.environ.update({"E3_NMAX": "200", "E3_NPERM": "19", "E3_NORACLE": "4", "E4_NEVAL": "1", "E5_NPER": "4"})

from src.common import limit_threads  # noqa: E402

limit_threads(1)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

import src.common as C  # noqa: E402
from src.config import STREAMS, EnvConfig  # noqa: E402
from src.red import DEV_REDS  # noqa: E402

DEV_RES = C.RES
FROZEN = json.loads((DEV_RES / "FROZEN_CONFIG.json").read_text(encoding="utf-8"))
assert FROZEN["status"].startswith("FROZEN"), "final run only after the freeze"
FINAL_SEEDS = list(FROZEN["final_seeds"])
VARIANTS = ["P-scalar", "P-dec", "P-cm-M1", "P-cm-learned", "P-cm-oracle", "P-tucker"]
E7_MODELS = ["none", "d2_original", "perfect", "d2_refined_drift"]
B1A_MODELS = ["none", "d2_original", "d2_refined", "perfect", "d2_refined_drift"]
N_TRAIN = int(FROZEN["ppo"]["training_episodes_final"])
NJOBS = int(os.environ.get("D3_NJOBS", "2"))
N_EVAL = int(FROZEN["evaluation"]["episodes_per_red_seed"])

if SMOKE:
    FINAL = Path(os.environ["D3_SMOKE_DIR"])
    FINAL_SEEDS = [0]
    N_TRAIN = 32
    N_EVAL = 1
else:
    FINAL = DEV_RES / "final"
FINAL.mkdir(parents=True, exist_ok=True)
C.RES = FINAL                                  # save_json target


def _patch(mod, seeds=True):
    mod.RES = FINAL
    if seeds and hasattr(mod, "DEV_SEEDS"):
        mod.DEV_SEEDS = list(FINAL_SEEDS)
    return mod


def setup():
    e6f = FROZEN["e6"]
    cfg6 = {"blue_variant": e6f["blue_variant"], "R": e6f["R"], "N_RED": e6f["N_RED"], "N_BLUE": e6f["N_BLUE"],
            "N_EXPL": e6f["N_EXPL"], "n_train_episodes": N_TRAIN,
            "source": "results/FROZEN_CONFIG.json (e6, ppo.training_episodes_final); blue variant fixed on "
                      "development data, not re-selected on the final seeds"}
    if SMOKE:
        cfg6.update({"N_RED": 16, "N_BLUE": 16, "N_EXPL": 16})
    C.save_json(cfg6, "e6_config.json")
    C.save_json({"b2_selected": FROZEN["baselines"]["B2_selected"],
                 "note": "frozen B2 thresholds copied from results/FROZEN_CONFIG.json (baselines.B2_selected) for "
                         "e7_detector.evaluate; not re-tuned. Final E2 results: e2_episodes_seed*.csv"},
                "e2_baselines.json")


def task_e3(seed):
    import e3_causal_discovery as E3
    _patch(E3)
    E3.per_seed(seed)


def task_e2(seed):
    import e2_b1_alarm as E2A
    import e2_b1_imputed as E2I
    import e2_baselines as E2B
    b2 = FROZEN["baselines"]["B2_selected"]
    eps = list(range(N_EVAL))
    t0 = time.perf_counter()
    specs = [("B0",), ("B1",), ("B2", b2["n_harden"], b2["n_iso"], b2["m_quiet"])]
    jobs = [delayed(E2B.run_block)(sp, seed, red, eps, STREAMS["eval"]) for sp in specs for red in DEV_REDS]
    n1 = len(jobs)
    jobs += [delayed(E2I.block)(seed, red, eps) for red in DEV_REDS]
    n2 = len(jobs)
    jobs += [delayed(E2A.block)("B1-alarm", om, seed, red, eps) for om in B1A_MODELS for red in DEV_REDS]
    jobs += [delayed(E2A.block)("B1-managed", "d2_refined", seed, red, eps) for red in DEV_REDS]
    res = Parallel(n_jobs=NJOBS, batch_size=1)(jobs)
    pd.DataFrame([r for b in res[:n1] for r in b]).to_csv(FINAL / f"e2_episodes_seed{seed}.csv", index=False)
    pd.DataFrame([r for b in res[n1:n2] for r in b]).to_csv(FINAL / f"e2_b1_imputed_seed{seed}.csv", index=False)
    pd.DataFrame([r for b in res[n2:] for r in b]).to_csv(FINAL / f"e2_b1_alarm_seed{seed}.csv", index=False)
    C.save_json({"seed": seed, "wall_s": time.perf_counter() - t0, "b2": b2, "n_eval": N_EVAL,
                 "env": C.env_info()}, f"e2_meta_seed{seed}.json")


def task_e4(variant, seed):
    import e4_learning as E4
    _patch(E4)
    E4.train(variant, seed, N_TRAIN, "e4_runs", [])


def task_e4eval(seed):
    import e4_learning as E4
    _patch(E4)
    E4.N_EVAL = N_EVAL
    E4.evaluate("e4_runs", [seed])


def task_e5(variants):
    import e5_attribution as E5
    _patch(E5)
    E5.main(variants)


def task_kstep(variants):
    import e5_attribution as E5
    import r12_kstep as KS
    _patch(E5)
    _patch(KS)
    if SMOKE:
        KS.N_PER = 5
    KS.main(variants)


def task_e6(seed):
    import e6_adversary as E6
    _patch(E6)
    c = json.loads((FINAL / "e6_config.json").read_text(encoding="utf-8"))
    if not SMOKE:
        assert (E6.R_ROUNDS, E6.N_RED, E6.N_BLUE) == (FROZEN["e6"]["R"], FROZEN["e6"]["N_RED"], FROZEN["e6"]["N_BLUE"])
    E6.R_ROUNDS, E6.N_RED, E6.N_BLUE, E6.N_EXPL = c["R"], c["N_RED"], c["N_BLUE"], c["N_EXPL"]
    E6.N_EVAL = N_EVAL
    E6.run_seed(seed)


def task_e7(model, seed):
    import e7_detector as E7
    _patch(E7)
    E7.train(model, seed)


def task_e7eval(seed):
    import e7_detector as E7
    _patch(E7)
    E7.N_EVAL = N_EVAL
    E7.evaluate([seed])


# ------------------------------------------------------------------------------------------ held-out evaluation
def _np_policy(path):
    from e4_learning import load_policy
    return load_policy(path)[0]


def _e6_policy(seed, tag):
    z = np.load(FINAL / "e6_runs" / f"seed{seed}" / "policies.npz")
    return {n: z[f"blue_{tag}_{n}"] for n in ("W0", "b0", "W1", "b1", "W2", "b2")}


def _run_ho(jobs, out_name, seed, t0, extra_meta):
    res = Parallel(n_jobs=NJOBS, batch_size=1)(jobs)
    df = pd.DataFrame([r for b in res for r in b])
    df.to_csv(FINAL / out_name, index=False)
    C.save_json({"seed": seed, "wall_s": time.perf_counter() - t0, "n_rows": len(df), **extra_meta,
                 "env": C.env_info()}, out_name.replace(".csv", "_meta.json"))


def task_hoa(seed):
    """Held-out part A (needs the six E4 policies of the seed):
       standard observation model (D2 refined) x H1-H4: six E4 variants, B0, B1, B2, B1-imputed, B1-alarm,
       B1-managed;  O-drift x (5 development reds + H1-H4): six E4 variants, B2, B1-alarm."""
    import final_heldout as HO
    t0 = time.perf_counter()
    b2 = FROZEN["baselines"]["B2_selected"]
    b2spec = ("B2", b2["n_harden"], b2["n_iso"], b2["m_quiet"])
    eps = list(range(N_EVAL))
    std = EnvConfig().to_dict()
    odr = EnvConfig(obs_model=HO.ODRIFT).to_dict()
    b1cfg = EnvConfig(adaptive=True).to_dict()
    pols = {v: ("np", _np_policy(FINAL / "e4_runs" / f"{v}_seed{seed}" / "model_final.pt")) for v in VARIANTS}
    ho, allr = HO.HO_REDS, DEV_REDS + HO.HO_REDS
    jobs = []
    for red in ho:
        for v, sp in pols.items():
            jobs.append(delayed(HO.ho_eval_block)(v, sp, std, seed, red, eps, STREAMS["eval"], {"condition": "std"}))
        jobs.append(delayed(HO.ho_eval_block)("B0", ("B0",), std, seed, red, eps, STREAMS["eval"], {"condition": "std"}))
        jobs.append(delayed(HO.ho_eval_block)("B2", b2spec, std, seed, red, eps, STREAMS["eval"], {"condition": "std"}))
        jobs.append(delayed(HO.ho_eval_block)("B1", ("B1",), b1cfg, seed, red, eps, STREAMS["eval"],
                                              {"condition": "std"}))
        jobs.append(delayed(HO.ho_b1_imputed_block)(seed, red, eps))
        jobs.append(delayed(HO.ho_b1_rule_block)("B1-alarm", "d2_refined", seed, red, eps))
        jobs.append(delayed(HO.ho_b1_rule_block)("B1-managed", "d2_refined", seed, red, eps))
    for red in allr:
        for v, sp in pols.items():
            jobs.append(delayed(HO.ho_eval_block)(v, sp, odr, seed, red, eps, STREAMS["eval"],
                                                  {"condition": "odrift"}))
        jobs.append(delayed(HO.ho_eval_block)("B2", b2spec, odr, seed, red, eps, STREAMS["eval"],
                                              {"condition": "odrift"}))
        jobs.append(delayed(HO.ho_b1_rule_block)("B1-alarm", HO.ODRIFT, seed, red, eps))
    _run_ho(jobs, f"heldout_a_seed{seed}.csv", seed, t0, {"part": "A", "odrift": HO.ODRIFT_CAL,
                                                          "spec_sha256": HO.SPEC_SHA256})


def task_hob(seed):
    """Held-out part B (needs E6 and E7 of the seed): standard model x H1-H4: E6 blue_ctrl, blue_co;
       O-drift x (5 development reds + H1-H4): E6 blue_ctrl, blue_co, E7 policies retrained under
       none / d2_original / perfect / d2_refined_drift."""
    import final_heldout as HO
    t0 = time.perf_counter()
    eps = list(range(N_EVAL))
    std = EnvConfig().to_dict()
    odr = EnvConfig(obs_model=HO.ODRIFT).to_dict()
    e6 = {f"blue_{t}": ("np", _e6_policy(seed, t)) for t in ("ctrl", "co")}
    e7 = {f"e7_{m}": ("np", _np_policy(FINAL / "e7_runs" / f"{m}_seed{seed}" / "model_final.pt")) for m in E7_MODELS}
    jobs = []
    for red in HO.HO_REDS:
        for lab, sp in e6.items():
            jobs.append(delayed(HO.ho_eval_block)(lab, sp, std, seed, red, eps, STREAMS["eval"], {"condition": "std"}))
    for red in DEV_REDS + HO.HO_REDS:
        for lab, sp in {**e6, **e7}.items():
            jobs.append(delayed(HO.ho_eval_block)(lab, sp, odr, seed, red, eps, STREAMS["eval"],
                                                  {"condition": "odrift"}))
    _run_ho(jobs, f"heldout_b_seed{seed}.csv", seed, t0, {"part": "B", "odrift": HO.ODRIFT_CAL,
                                                          "spec_sha256": HO.SPEC_SHA256})


if __name__ == "__main__":
    a = sys.argv[1:]
    t = a[0]
    print(time.strftime("%H:%M:%S"), "final_run", " ".join(a), "->", FINAL, flush=True)
    RESUME = t != "setup" and os.environ.get("D3_RESUME") == "1"
    if RESUME:                                   # interruption safety (final_resume.py); results unchanged
        import final_resume
        final_resume.install(FINAL, "_".join(a))
    if t == "setup":
        setup()
    elif t == "e3":
        task_e3(int(a[1]))
    elif t == "e2":
        task_e2(int(a[1]))
    elif t == "e4":
        task_e4(a[1], int(a[2]))
    elif t == "e4eval":
        task_e4eval(int(a[1]))
    elif t == "e5":
        task_e5(a[1:])
    elif t == "kstep":
        task_kstep(a[1:])
    elif t == "e6":
        task_e6(int(a[1]))
    elif t == "e7":
        task_e7(a[1], int(a[2]))
    elif t == "e7eval":
        task_e7eval(int(a[1]))
    elif t == "hoa":
        task_hoa(int(a[1]))
    elif t == "hob":
        task_hob(int(a[1]))
    else:
        raise SystemExit(f"unknown task {t}")
    if RESUME:
        final_resume.finish()
    print(time.strftime("%H:%M:%S"), "done", " ".join(a), flush=True)
