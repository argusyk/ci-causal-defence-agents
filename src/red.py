"""Abstract red stressor interface (simulation only).

The red side only chooses, per decision epoch, the intrusion-pressure level of each managed asset group in
D1's compromise ODE: levels l_g in {0 none, 1 low, 2 high} -> theta_a = red_levels[l_g] for the assets of g.
The standard (learned) red uses one group per epoch (7 actions: none, or group x {low, high}); scripted D1
reproductions may set several groups at once (D1 S3 attacks three groups simultaneously).

Policies receive obs_red = {"k": epoch index, "own": list of own past level vectors,
"blue_prev": blue action per group in the previous epoch (0 no-op, 1 harden, 2 isolate, 3 restore)}
and must implement reset(rng, K, Delta), act(obs_red) -> int array (3,), get_state(), set_state().
The environment enforces the effort budget B_red (an epoch whose effort exceeds the remainder is played
as 'none').
"""
from __future__ import annotations

import copy

import numpy as np

NG = 3


def single_to_levels(a: int) -> np.ndarray:
    """0 -> none; 1 + 2*g + (lvl-1) -> group g at level lvl (1 low, 2 high)."""
    lv = np.zeros(NG, dtype=np.int64)
    if a > 0:
        g, l = divmod(a - 1, 2)
        lv[g] = l + 1
    return lv


def levels_to_single(lv) -> int:
    lv = np.asarray(lv)
    nz = np.nonzero(lv)[0]
    if len(nz) == 0:
        return 0
    g = int(nz[0])
    return 1 + 2 * g + int(lv[g]) - 1


class RedPolicy:
    name = "base"

    def reset(self, rng, K, Delta):
        self.rng, self.K, self.Delta = rng, K, Delta

    def act(self, obs):
        raise NotImplementedError

    def get_state(self):
        st = {k: copy.deepcopy(v) for k, v in self.__dict__.items() if k != "rng"}
        if getattr(self, "rng", None) is not None:
            st["_rng"] = copy.deepcopy(self.rng.bit_generator.state)
        return st

    def set_state(self, st):
        st = dict(st)
        rs = st.pop("_rng", None)
        for k, v in st.items():
            setattr(self, k, copy.deepcopy(v))
        if rs is not None:
            if getattr(self, "rng", None) is None:
                self.rng = np.random.default_rng()
            self.rng.bit_generator.state = copy.deepcopy(rs)


class NoRed(RedPolicy):
    name = "none"

    def act(self, obs):
        return np.zeros(NG, dtype=np.int64)


class ScriptedD1(RedPolicy):
    """D1 scripted campaigns: S1 = LAA, S2 = GOV, S3 = LAA + GOV + PLC, high level, t0 = 600 s, 1800 s."""
    GROUPS = {"S1": [0], "S2": [1], "S3": [0, 1, 2]}

    def __init__(self, scen="S3", t0=600.0, dur=1800.0, level=2):
        self.scen, self.t0, self.dur, self.level = scen, t0, dur, level
        self.name = scen

    def act(self, obs):
        tk = obs["k"] * self.Delta
        lv = np.zeros(NG, dtype=np.int64)
        if self.t0 - 1e-9 <= tk < self.t0 + self.dur - 1e-9:
            lv[self.GROUPS[self.scen]] = self.level
        return lv


class RandomCampaign(RedPolicy):
    """Open-loop random campaign (plan drawn at reset): start time U[0, 60 min]; then each epoch pause with
    prob. 0.2, otherwise one group (kept with prob. 0.7, else re-drawn uniformly) at a uniform level."""
    name = "random"

    def __init__(self, t_start_max=3600.0, p_pause=0.2, p_keep=0.7):
        self.t_start_max, self.p_pause, self.p_keep = t_start_max, p_pause, p_keep

    def reset(self, rng, K, Delta):
        super().reset(rng, K, Delta)
        k0 = int(rng.integers(0, int(self.t_start_max / Delta) + 1))
        plan = np.zeros((K, NG), dtype=np.int64)
        g = int(rng.integers(0, NG))
        for k in range(k0, K):
            u = rng.random(3)
            if u[0] < self.p_pause:
                continue
            if u[1] > self.p_keep:
                g = int(rng.integers(0, NG))
            plan[k, g] = 1 + int(u[2] < 0.5)
        self.plan = plan

    def act(self, obs):
        return self.plan[obs["k"]].copy()


class Switcher(RedPolicy):
    """Closed-loop scripted red (development): attacks one group at high level from a random start in
    [0, 30 min]; if blue hardened or isolated that group in the previous epoch, switches to the next group."""
    name = "switcher"

    def __init__(self, t_start_max=1800.0):
        self.t_start_max = t_start_max

    def reset(self, rng, K, Delta):
        super().reset(rng, K, Delta)
        self.k0 = int(rng.integers(0, int(self.t_start_max / Delta) + 1))
        self.g = int(rng.integers(0, NG))

    def act(self, obs):
        lv = np.zeros(NG, dtype=np.int64)
        if obs["k"] < self.k0:
            return lv
        bp = obs["blue_prev"]
        if bp is not None and bp[self.g] in (1, 2):
            self.g = (self.g + 1) % NG
        lv[self.g] = 2
        return lv


def make_red(name: str) -> RedPolicy:
    if name in ("S1", "S2", "S3"):
        return ScriptedD1(name)
    return {"none": NoRed, "random": RandomCampaign, "switcher": Switcher}[name]()


DEV_REDS = ["S1", "S2", "S3", "random", "switcher"]
