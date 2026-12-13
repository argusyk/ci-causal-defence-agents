"""Write results/FROZEN_CONFIG.json (all settings + sha256 of every code file; no run). Default: status PROPOSED;
`--freeze`: status FROZEN with the coordinator decisions, the final protocol and integrity checks (D1/D2/R12 hashes).

The final run (seeds 3-7, only after the coordinator's go) must use exactly these settings and code."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents import HP, RED_OBS, TUCKER_EVERY, TUCKER_RANKS  # noqa: E402
from src.causal import N_LEARN, TAU_REL, W_LEARN  # noqa: E402
from src.common import ROOT, RES, save_json  # noqa: E402
from src.config import CHANNELS, GROUPS, STREAMS, EnvConfig  # noqa: E402
from src.d1bridge import D2_RES, d1_hashes  # noqa: E402
from src.observation import D2_CAL  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _walls(pattern):
    out = []
    for f in RES.glob(pattern):
        w = json.loads(f.read_text(encoding="utf-8")).get("wall_s")
        if w:
            out.append(float(w))
    return out


def final_estimate(n_expl, with_ws):
    """Final-run job-hours (5 seeds) from measured development wall times (2 workers per job)."""
    import glob
    import pandas as pd
    mean = lambda x: sum(x) / len(x)
    h = {}
    h["E3 (interventions + oracle)"] = 5 * mean(list(json.loads((RES / "e3_causal_discovery.json").read_text(
        encoding="utf-8"))["wall_s_by_seed"].values())) / 3600
    h["E2 baselines (B0, B1, B1-imputed, B1-alarm, B2)"] = 0.3
    h["E4 training (6 variants)"] = 30 * mean(_walls("e4_runs/*/meta.json")) / 3600
    if with_ws:
        h["R12 warm-start training (5 ws variants, incl. BC)"] = 25 * mean(_walls("r12_runs/*/meta.json")) / 3600
    ev = sum(pd.read_csv(f).wall_s.sum() for f in glob.glob(str(RES / "e4_eval_episodes_seed*.csv")))
    evw = sum(pd.read_csv(f).wall_s.sum() for f in glob.glob(str(RES / "r12_eval_episodes_seed*.csv")))
    h["E4 / R12 evaluations"] = (ev + (evw if with_ws else 0)) / 2 * 5 / 3 / 3600
    e5 = sum(_walls("e5_part_*.json"))
    ks_w = sum(json.loads(f.read_text(encoding="utf-8"))["wall_s"] for f in RES.glob("r12_kstep_part_*.json")
               if with_ws or "-ws" not in f.name)
    h["E5 one-epoch + K-step attribution"] = (e5 + ks_w) * 5 / 3 / 3600
    e6 = json.loads((RES / "e6_adversary.json").read_text(encoding="utf-8"))
    e6c = json.loads((RES / "e6_config.json").read_text(encoding="utf-8"))
    t_e6 = mean(list(e6["wall_s_by_seed"].values()))
    t_expl = []
    for s in (0, 1, 2):
        lg = json.loads((RES / "e6_runs" / f"seed{s}" / "log.json").read_text(encoding="utf-8"))
        t_expl.append(sum(x["t_iter_s"] for v in lg["exploiter_history"].values() for x in v))
    t_expl = mean(t_expl)
    h[f"E6 (exploiters {n_expl} episodes)"] = 5 * (t_e6 + t_expl * (n_expl / e6c["N_EXPL"] - 1)) / 3600
    h["E7 retraining (4 models) + evaluations"] = (20 * mean(_walls("e7_runs/*/meta.json")) + 5 / 3 * sum(
        pd.read_csv(f).wall_s.sum() for f in glob.glob(str(RES / "e7_eval_episodes_seed*.csv"))) / 2) / 3600
    h["E7 held-out condition (assumed: evaluation of the trained policies only)"] = 0.3
    return {"components_job_h": {k: round(v, 2) for k, v in h.items()}, "total_job_h": round(sum(h.values()), 1),
            "basis": "mean measured development wall times, 2 workers per job, scaled to 5 seeds"}


R12_BEGIN, R12_END = "<!-- R12-PREREG-BEGIN -->", "<!-- R12-PREREG-END -->"
R12_SHA_RECORDED = "8321939fd159aa50b7e7022fa617cfed1b55d79ecdb0210c08e76a280578b83e"

# Binding coordinator decisions before the final run (results/ROUNDS.md, "R12 outcome and coordinator decision
# before the final run"); written into FROZEN_CONFIG.json by `--freeze`.
COORDINATOR_DECISION = {
    "date": "2026-12-12",
    "source": "results/ROUNDS.md, section 'R12 outcome and coordinator decision before the final run'",
    "primary_rl_variants": ["P-scalar", "P-dec", "P-cm-M1", "P-cm-learned", "P-cm-oracle", "P-tucker"],
    "r12_warm_start": "not adopted (pre-registered rules 1 and 2 both fail); development-only secondary result, "
                      "NOT run on the final seeds",
    "r12_kstep_attribution": "not informative on development seeds; repeated on the final seeds for the six "
                             "original variants (100 samples per variant and seed, H in {5, 15})",
    "N_train_episodes": 1600,
    "e6": {"blue_variant": "P-cm-M1 (not re-selected on the final seeds)", "N_EXPL": 1536},
    "e5": "one-epoch attribution (70 samples per variant and seed) + R12 K-step attribution (100 samples, "
          "H in {5, 15}) for the six original variants",
    "e7": "five observation models + the sealed held-out condition (_coordinator/D3_heldout_spec.md)",
    "final_seeds": [3, 4, 5, 6, 7],
    "b2_thresholds": "fixed (n_harden 1, n_iso never, m_quiet never); not re-tuned",
    "budget": "<= 24 job-h; pause and report if the projection exceeds 28 job-h",
}

FINAL_PROTOCOL = [
    "E3 on each final seed: interventional data (stream interv, 800 episodes) and oracle (50 states); learned mask "
    "from the first 200 episodes (W = 10, BH q = 0.05, relevance filter tau_rel 0.05), oracle mask "
    "relevance-filtered (tau_rel 0.05); M1 structural",
    "E2 baselines B0 / B1 / B1-imputed / B1-alarm (all five observation models) / B1-managed / B2 (B2 thresholds "
    "fixed as above, not re-tuned); stream eval, 20 episodes per development red and seed",
    "E4: the six original PPO variants, N = 1600 training episodes each (stream train), evaluation 20 episodes per "
    "development red (stream eval), paired with the baselines",
    "E5: one-epoch attribution, 70 samples per variant and seed (stream attr); R12 K-step attribution, 100 samples "
    "per variant and seed (first 70 = E5 plan), H in {5, 15}; six original variants only",
    "E6: blue P-cm-M1 (fixed; not re-selected), R = 2, N_RED = 768, N_BLUE = 320, exploiters N_EXPL = 1536",
    "E7: P-cm-M1 retrained under none / d2_original / perfect / d2_refined_drift (d2_refined = the E4 run), "
    "evaluated under every model with B2 and B1-alarm; + the sealed held-out condition (evaluation only, no tuning "
    "or selection on it)",
    "statistics over the 5 final seeds: paired seed-level differences, bootstrap 95% CI over seeds, k/5 counts, "
    "exact sign-flip p (descriptive with 5 seeds)",
    "R12 warm-start variants are NOT run on the final seeds",
]


def r12_prereg_sha():
    txt = (RES / "ROUNDS.md").read_text(encoding="utf-8")
    i, j = txt.index(R12_BEGIN), txt.index(R12_END) + len(R12_END)
    return hashlib.sha256(txt[i:j].encode("utf-8")).hexdigest()


def integrity_checks(cfg_old):
    """D1 sources vs the recorded baseline and the proposed config; D2 calibration files vs the proposed config."""
    base = json.loads((RES / "d1_hashes_baseline.json").read_text(encoding="utf-8"))["sha256"]
    now = d1_hashes()
    d2_now = {"r3_t2.json": sha(D2_RES / "r3_t2.json"), "r4_t2.json": sha(D2_RES / "r4_t2.json")}
    return {"d1_identical_to_baseline_0430": now == base, "d1_n_files": len(now),
            "d1_identical_to_proposed_config": now == cfg_old.get("sha256", {}).get("d1"),
            "d2_calibration_identical_to_proposed_config": d2_now == cfg_old.get("sha256", {}).get("d2"),
            "r12_prereg_sha256": r12_prereg_sha(), "r12_prereg_unchanged": r12_prereg_sha() == R12_SHA_RECORDED,
            "checked": time.strftime("%Y-%m-%d %H:%M:%S")}


def main(n_train=None, n_note="", n_expl=None, status=None):
    cfg_old = json.loads((RES / "FROZEN_CONFIG.json").read_text(encoding="utf-8")) \
        if (RES / "FROZEN_CONFIG.json").exists() else {}
    e4 = json.loads((RES / "e4_learning.json").read_text(encoding="utf-8")) if (RES / "e4_learning.json").exists() else {}
    e6c = json.loads((RES / "e6_config.json").read_text(encoding="utf-8")) if (RES / "e6_config.json").exists() else {}
    e2 = json.loads((RES / "e2_baselines.json").read_text(encoding="utf-8"))
    code = {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p)
            for p in sorted(list((ROOT / "src").glob("*.py")) + list((ROOT / "experiments").glob("*.py"))
                            + list((ROOT / "experiments").glob("*.sh")))}
    r12 = {}
    if (RES / "r12_warmstart.json").exists():
        ws = json.loads((RES / "r12_warmstart.json").read_text(encoding="utf-8"))
        ks = json.loads((RES / "r12_kstep.json").read_text(encoding="utf-8")) if (RES / "r12_kstep.json").exists() else {}
        prim = ws["adoption"]["ws_primary"]
        orig = ["P-scalar", "P-dec", "P-cm-M1", "P-cm-learned", "P-cm-oracle", "P-tucker"]
        wsv = ["P-scalar-ws", "P-dec-ws", "P-cm-M1-ws", "P-cm-learned-ws", "P-cm-oracle-ws"]
        r12 = {"preregistration": "results/ROUNDS.md, block R12-PREREG (sha256 in PROGRESS.md)",
               "adoption": ws["adoption"], "primary_rl_variants": wsv if prim else orig,
               "secondary_rl_variants": orig if prim else wsv,
               "warm_start": {"teacher": "projection of B1-alarm onto the blue action set = B2 (n_harden 1, n_iso 99, "
                                         "m_quiet 99)", "bc_episodes": 160, "bc_stream": "train",
                              "bc_episode_offset": 900000, "bc": "cross-entropy, label smoothing 0.05, Adam 1e-3, "
                                                                 "20 epochs, minibatch 512; critic 50 epochs",
                              "noop_bias": 0.0, "ppo_episodes": 1600},
               "kstep_attribution": {"horizons": [5, 15], "n_per_variant_seed": 100,
                                     "informative": ks.get("attributions_informative")},
               "final_run_estimate": final_estimate(n_expl or e6c.get("N_EXPL"), True),
               "final_run_estimate_without_ws": final_estimate(n_expl or e6c.get("N_EXPL"), False)}
    cfg = {
        "status": status or "PROPOSED (development phase complete; awaiting coordinator go; seeds 3-7 not generated)",
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "proposed_written": cfg_old.get("proposed_written", cfg_old.get("written")),
        "coordinator_decision": COORDINATOR_DECISION if status else None,
        "final_run_estimate_job_h": (r12.get("final_run_estimate_without_ws") if r12 else None),
        "final_run_estimate_note": "without the R12 warm-start variants (not run on the final seeds); measured "
                                   "development wall times scaled to 5 seeds; the held-out condition is assumed to "
                                   "be an evaluation of trained policies (0.3 job-h) until the spec is read",
        "final_seeds": [3, 4, 5, 6, 7],
        "environment": EnvConfig().to_dict(),
        "groups": GROUPS, "channels": CHANNELS, "rng_streams": dict(STREAMS, attr=4),
        "observation_models": D2_CAL,
        "red": {"development_reds": ["S1", "S2", "S3", "random", "switcher"], "learned_red_obs_dim": RED_OBS,
                "learned_red_actions": 7, "B_red": EnvConfig().B_red},
        "baselines": {"B2_selected": e2["b2_selected"],
                      "B1_imputed_cost_rule": "sum_g mean_{a in g} int (p_a - p0_a) dt / (0.2 * 1200 s) * cost_harden"},
        "ppo": {"hp": e4.get("hp", HP), "network": "MLP 25-64-64-(3x4) policy; MLP 25-64-64-n_heads critic; tanh",
                "training_episodes_final": n_train or e6c.get("n_train_episodes"),
                "training_episodes_development": e6c.get("n_train_episodes"), "training_episodes_note": n_note,
                "training_reds": "uniform over development reds",
                "tucker": {"ranks": TUCKER_RANKS, "refit_every_iterations": TUCKER_EVERY, "mask": "structural M1"}},
        "masks": {"M1": "structural first-order mask (src/causal.structural_masks), seed-independent",
                  "learned": {"tau_rel": TAU_REL, "n_episodes": N_LEARN, "window_epochs": W_LEARN,
                              "test": "randomisation test 1999 permutations, BH q = 0.05, then relevance filter",
                              "final_run": "re-run E3 interventions on each final seed (subset 0, first 200 episodes)"},
                  "oracle": {"tau_rel": TAU_REL, "n_states": 50, "final_run": "re-run the E3 oracle on each final seed"},
                  "full_reachability": "all ones = P-dec (not run separately)"},
        "e5": {"n_per_variant_seed": 70, "gamma": HP["gamma"], "metrics": ["spearman_rho", "sign", "top_channel"],
               "kstep_final": {"n_per_variant_seed": 100, "horizons": [5, 15], "variants": "six original"}
               if status else None},
        "e6": dict({k: e6c.get(k) for k in ("blue_variant", "R", "N_RED", "N_BLUE", "N_EXPL")},
                   **({"N_EXPL": n_expl, "N_EXPL_development": e6c.get("N_EXPL")} if n_expl else {})),
        "r12": r12,
        "b1_comparators": {"B1": "oracle-informed (true c_a), not observable; reference only",
                           "B1-alarm": "alpha driven by previous-epoch group alarms, managed groups only, imputed cost",
                           "B1-managed": "c-driven rule restricted to managed groups, imputed cost"},
        "e7": {"models": ["none", "d2_original", "d2_refined", "perfect", "d2_refined_drift"],
               "note": "held-out observation condition sealed in _coordinator/D3_heldout_spec.md"},
        "evaluation": {"episodes_per_red_seed": 20, "stream": "eval", "paired_common_random_numbers": True,
                       "final_statistics": "bootstrap 95% CI over seeds, k/5 counts, exact sign-flip p"},
        "final_protocol": FINAL_PROTOCOL if status else [
            "E3 on each final seed: interventional data (stream interv) and oracle; learned mask from the first 200 "
            "episodes (tau_rel 0.05), oracle mask relevance-filtered (tau_rel 0.05)",
            "E2 baselines B0/B1/B1-imputed/B2 (B2 thresholds fixed as above, not re-tuned)",
            "E4: six PPO variants, N training episodes each, evaluation 20 episodes per development red, paired",
            "E5: 70 samples per variant and seed",
            "E6: blue variant fixed above (not re-selected on final seeds)",
            "E7: five observation models + the sealed held-out condition (coordinator)",
            "statistics over the 5 final seeds: paired differences, bootstrap 95% CI, k/5 counts"],
        "integrity": integrity_checks(cfg_old),
        "sha256": {"code": code, "infrastructure": {"../common/cpu_guard.py": sha(ROOT.parent / "common" / "cpu_guard.py")},
                   "d1": d1_hashes(),
                   "d2": {"r3_t2.json": sha(D2_RES / "r3_t2.json"), "r4_t2.json": sha(D2_RES / "r4_t2.json")},
                   "e3_dev_outputs": {p.name: sha(p) for p in sorted(RES.glob("e3_seed*.json"))}},
    }
    save_json(cfg, "FROZEN_CONFIG.json")
    print(json.dumps({k: cfg[k] for k in ("status", "ppo", "e6", "final_run_estimate_job_h", "integrity")},
                     indent=1, default=str))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int)
    ap.add_argument("--n-note", default="")
    ap.add_argument("--n-expl", type=int)
    ap.add_argument("--estimate", type=int, help="print the final-run estimate for this N_EXPL and exit")
    ap.add_argument("--freeze", action="store_true",
                    help="write status FROZEN (coordinator go 2026-12-12) with the coordinator's decisions")
    a = ap.parse_args()
    if a.estimate:
        print(json.dumps({"with_ws": final_estimate(a.estimate, True), "without_ws": final_estimate(a.estimate, False)},
                         indent=1))
    else:
        main(a.n_train, a.n_note, a.n_expl, status="FROZEN (coordinator go 2026-12-12)" if a.freeze else None)
