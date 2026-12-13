"""Detector-alarm observation model calibrated from D2 (synthetic OT testbed; illustrative calibration).

Per asset group g and 1-min detector window w inside an epoch, the group compromise c_g(t_w) (mean of the
group's assets at the window midpoint) is mapped to a D2 kill-chain stage
    clean: c < c_on,  A: c_on <= c < 0.2,  B: 0.2 <= c < 0.5,  C: 0.5 <= c < 0.8,  D: c >= 0.8
and the window alarm probability is p_w = recall(stage) (compromised) or FPR (clean).
Epoch alarm probability P_g = 1 - prod_w (1 - p_w); the alarm is drawn as u_g < P_g with one uniform per group
and epoch (common random numbers across counterfactual branches).

Variants (numbers read from ../D2_ot_detector/results/*.json at import):
  none              no alarms
  d2_original       r3_t2.json summary.original        (recall_stage1..4, fpr)
  d2_refined        r3_t2.json summary.refined_all
  perfect           recall 1 at every stage, FPR 0
  d2_refined_drift  development drift variant: refined_all per-stage recalls (r3_t2.json) with the false-alarm
                    probability raised to the R4-window FPR (r4_t2.json summary.refined_all.r4.r4_window.fpr);
                    coordinator decision (DEVIATIONS 13): FPR-only drift in development, R4 recalls not used, so
                    that the sealed held-out conditions stay disjoint from development
"""
from __future__ import annotations

import json

import numpy as np

from .d1bridge import D2_RES

_STAGES = ["recall_stage1", "recall_stage2", "recall_stage3", "recall_stage4"]


def load_d2_calibration() -> dict:
    r3 = json.loads((D2_RES / "r3_t2.json").read_text(encoding="utf-8"))["summary"]
    r4 = json.loads((D2_RES / "r4_t2.json").read_text(encoding="utf-8"))["summary"]

    def pick(d):
        return {"recall": [float(d[s]["mean"]) for s in _STAGES], "fpr": float(d["fpr"]["mean"])}

    cal = {
        "none": None,
        "d2_original": {**pick(r3["original"]), "source": "D2 r3_t2.json summary.original"},
        "d2_refined": {**pick(r3["refined_all"]), "source": "D2 r3_t2.json summary.refined_all"},
        "perfect": {"recall": [1.0, 1.0, 1.0, 1.0], "fpr": 0.0, "source": "idealised"},
        "d2_refined_drift": {"recall": pick(r3["refined_all"])["recall"],
                             "fpr": float(r4["refined_all"]["r4"]["r4_window"]["fpr"]["mean"]),
                             "source": "recalls: D2 r3_t2.json summary.refined_all; FPR: D2 r4_t2.json "
                                       "summary.refined_all.r4.r4_window (FPR-only drift, coordinator decision)"},
    }
    return cal


D2_CAL = load_d2_calibration()


class AlarmModel:
    def __init__(self, name: str, c_on: float = 0.05, edges=(0.2, 0.5, 0.8)):
        if name not in D2_CAL:
            raise ValueError(name)
        self.name = name
        self.cal = D2_CAL[name]
        self.c_on = c_on
        self.edges = np.asarray(edges)

    def stage(self, c):
        """c (..., G) -> stage index: -1 clean, 0..3 = A..D."""
        st = np.searchsorted(self.edges, c, side="right")
        return np.where(c < self.c_on, -1, st)

    def window_probs(self, c_win):
        """c_win: (n_windows, G) group compromise at window midpoints -> per-window alarm probability."""
        if self.cal is None:
            return np.zeros_like(c_win)
        st = self.stage(c_win)
        rec = np.asarray(self.cal["recall"])
        return np.where(st < 0, self.cal["fpr"], rec[np.clip(st, 0, 3)])

    def epoch_probs(self, c_win):
        p = self.window_probs(c_win)
        return 1.0 - np.prod(1.0 - p, axis=0)

    def sample(self, c_win, u):
        P = self.epoch_probs(c_win)
        return (u < P).astype(np.int8), P
