"""Sealed held-out adversaries and observation condition for the final run (evaluation only).

Source: _coordinator/D3_heldout_spec.md (sha256 dad8802f951cd41b77da0a77ab07e4a4368cd1c2d41e6a4d55122ec072f976de,
verified 2026-12-12 after the freeze was written). Implemented after the freeze in this NEW file; no frozen file is
changed. Nothing here is tuned or selected; the conditions are evaluated once, on the final seeds 3-7.

Epoch numbering: the environment's decision epochs k = 0..K-1 (t_k = k * Delta, Delta = 120 s, K = 60), so
"epoch 2" is k = 2 (t = 240 s) and floor(K/3) = 20. Group indices: LAA 0, GOV 1, PLC 2. Levels: 0 none, 1 low,
2 high (theta = 0 / 0.5 / 1). Effort per epoch = theta * Delta / 60 (low 1, high 2 group-high-minutes); episode
budget B_red = 90 (same as the development adversaries); the environment plays an epoch whose effort exceeds the
remainder as 'none' (spec: "truncated (pressure set to none)"). "High while budget lasts, low afterwards" is
implemented as: high if the remaining budget covers a high epoch, else low if it covers a low epoch, else none.
With B_red = 90 and a high epoch costing 2, the low phase of H2 / H3 is never reached (the budget is spent
exactly by high epochs) -- a consequence of the frozen budget, reported in DEVIATIONS.

  H1 slow-burn       k >= 2: target cycles LAA -> GOV -> PLC -> LAA ... (group (k - 2) mod 3), low.
  H2 decoy-switch    k = 2..20: LAA high; k >= 21: PLC, high while budget lasts, low afterwards; GOV never.
  H3 reactive evader closed loop on the blue actions of the previous epoch (the only blue information in obs_red):
                     starts on LAA at k = 0 (the spec gives no start epoch); after an epoch in which blue isolated
                     or restored (executed action 2 or 3) the current target, the next epoch targets the next group
                     in the order LAA -> PLC -> GOV -> LAA; otherwise the target is kept. High while budget lasts,
                     then low.
  H4 FDIA pulses     GOV only: from k = 2, high for 2 epochs, none for 3 epochs, repeated ((k - 2) mod 5 in {0, 1}).
  O-drift            detector-alarm model: D2 refined per-stage recalls with stage B scaled by 0.20/0.57 and stage C
                     by 0.52/0.77 (stages A, D unchanged), per-window false-alarm probability 0.090; whole episode.
                     Registered at import as observation model "heldout_odrift" (runtime entry in
                     src.observation.D2_CAL; the frozen module is not edited).
Worker wrappers (ho_*) run the frozen evaluation blocks with a red factory that knows the held-out reds in
addition to the development reds (dev names map to the frozen src.red.make_red).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from src import observation as OBS  # noqa: E402
from src.config import EnvConfig  # noqa: E402
from src.red import NG, RedPolicy  # noqa: E402
from src.red import make_red as make_red_dev  # noqa: E402

SPEC_SHA256 = "dad8802f951cd41b77da0a77ab07e4a4368cd1c2d41e6a4d55122ec072f976de"
HO_REDS = ["H1", "H2", "H3", "H4"]
ODRIFT = "heldout_odrift"
LAA, GOV, PLC = 0, 1, 2
K_START = 2

# ------------------------------------------------------------------------------------------ O-drift
_REF = OBS.D2_CAL["d2_refined"]
ODRIFT_CAL = {
    "recall": [_REF["recall"][0], _REF["recall"][1] * 0.20 / 0.57, _REF["recall"][2] * 0.52 / 0.77,
               _REF["recall"][3]],
    "fpr": 0.090,
    "source": "sealed held-out spec O-drift: D2 refined_all recalls (r3_t2.json) with stage B x 0.20/0.57 and "
              "stage C x 0.52/0.77 (R4/standard ratios as given in the spec), per-window FPR 0.090",
}
OBS.D2_CAL[ODRIFT] = ODRIFT_CAL


# ------------------------------------------------------------------------------------------ held-out reds
class HeldoutRed(RedPolicy):
    def __init__(self, red_levels=(0.0, 0.5, 1.0), B_red=90.0):
        self.levels = np.asarray(red_levels, float)
        self.B_red = float(B_red)

    def _remaining(self, obs):
        used = sum(float(self.levels[np.asarray(lv)].sum()) for lv in obs["own"]) * self.Delta / 60.0
        return self.B_red - used

    def _high_then_low(self, obs):
        rem = self._remaining(obs)
        if rem >= self.levels[2] * self.Delta / 60.0 - 1e-9:
            return 2
        if rem >= self.levels[1] * self.Delta / 60.0 - 1e-9:
            return 1
        return 0


class H1SlowBurn(HeldoutRed):
    name = "H1"

    def act(self, obs):
        lv = np.zeros(NG, dtype=np.int64)
        k = obs["k"]
        if k >= K_START:
            lv[(LAA, GOV, PLC)[(k - K_START) % 3]] = 1
        return lv


class H2DecoySwitch(HeldoutRed):
    name = "H2"

    def act(self, obs):
        lv = np.zeros(NG, dtype=np.int64)
        k = obs["k"]
        k3 = self.K // 3
        if K_START <= k <= k3:
            lv[LAA] = 2
        elif k >= k3 + 1:
            lv[PLC] = self._high_then_low(obs)
        return lv


class H3ReactiveEvader(HeldoutRed):
    name = "H3"
    NEXT = {LAA: PLC, PLC: GOV, GOV: LAA}

    def reset(self, rng, K, Delta):
        super().reset(rng, K, Delta)
        self.target = LAA

    def act(self, obs):
        bp = obs["blue_prev"]
        if bp is not None and int(bp[self.target]) in (2, 3):
            self.target = self.NEXT[self.target]
        lv = np.zeros(NG, dtype=np.int64)
        lv[self.target] = self._high_then_low(obs)
        return lv


class H4FdiaPulses(HeldoutRed):
    name = "H4"

    def act(self, obs):
        lv = np.zeros(NG, dtype=np.int64)
        k = obs["k"]
        if k >= K_START and (k - K_START) % 5 in (0, 1):
            lv[GOV] = 2
        return lv


_HO = {"H1": H1SlowBurn, "H2": H2DecoySwitch, "H3": H3ReactiveEvader, "H4": H4FdiaPulses}


def make_red_ho(name, cfg=None):
    """Development reds -> frozen src.red.make_red; H1-H4 -> held-out reds (levels and budget from cfg)."""
    if name in _HO:
        cfg = cfg or EnvConfig()
        return _HO[name](cfg.red_levels, cfg.B_red)
    return make_red_dev(name)


def build_red_ho(spec, cfg):
    if isinstance(spec, str):
        return make_red_ho(spec, cfg)
    from src.agents import build_red
    return build_red(spec, cfg)


# ------------------------------------------------------------------------------------------ worker wrappers
def ho_eval_block(label, spec, cfg_dict, seed, red_name, episodes, stream, extra=None):
    """Frozen src.evaluation.eval_block with the held-out red factory."""
    import src.evaluation as EV
    EV.build_red = build_red_ho
    return EV.eval_block(label, spec, cfg_dict, seed, red_name, red_name, episodes, stream, extra)


def ho_b1_rule_block(rule, obs_model, seed, red, episodes):
    """Frozen e2_b1_alarm.block (B1-alarm / B1-managed) with the held-out red factory."""
    import e2_b1_alarm as M
    M.make_red = make_red_ho
    return M.block(rule, obs_model, seed, red, episodes)


def ho_b1_imputed_block(seed, red, episodes):
    """Frozen e2_b1_imputed.block (B1 with imputed cost) with the held-out red factory."""
    import e2_b1_imputed as M
    M.make_red = make_red_ho
    return M.block(seed, red, episodes)


def schedules(K=60, Delta=120.0, B_red=90.0, blue_seq=None):
    """Open-loop level schedules (K x 3) of H1-H4 with the environment's budget truncation, for documentation and
    the unit check; H3 uses blue_seq (K x 3 executed blue actions; default: no-op)."""
    lv_all = {}
    levels = np.array([0.0, 0.5, 1.0])
    for name in HO_REDS:
        red = make_red_ho(name)
        red.reset(np.random.default_rng(0), K, Delta)
        own, used, out = [], 0.0, np.zeros((K, NG), np.int64)
        for k in range(K):
            bp = None if k == 0 else (np.zeros(NG, np.int64) if blue_seq is None else np.asarray(blue_seq[k - 1]))
            lv = np.asarray(red.act({"k": k, "own": [a.copy() for a in own], "blue_prev": bp}), np.int64).copy()
            eff = float(levels[lv].sum() * Delta / 60.0)
            if eff > B_red - used + 1e-9:
                lv[:] = 0
                eff = 0.0
            used += eff
            own.append(lv.copy())
            out[k] = lv
        lv_all[name] = out
    return lv_all


if __name__ == "__main__":
    sch = schedules()
    for n, s in sch.items():
        eff = (np.array([0, 1, 2])[s]).sum()
        print(n, "effort", eff, "epochs with pressure", int((s.sum(1) > 0).sum()))
        print("  LAA", "".join(map(str, s[:, 0])))
        print("  GOV", "".join(map(str, s[:, 1])))
        print("  PLC", "".join(map(str, s[:, 2])))
    print("O-drift", ODRIFT_CAL)
