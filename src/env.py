"""D3 environment: episodic partially observable cyber-defence control problem on the D1 stiff twin.

Decision epochs t_k = k*Delta, k = 0..K-1. At t_k the red stressor and the blue defender act simultaneously:
red picks the intrusion-pressure level per managed group (abstract stressor, see red.py), blue picks one action
per group (0 no-op, 1 harden, 2 isolate, 3 restore). The twin is then integrated over [t_k, t_k + Delta] with
SDIRK4 + simplified Newton (D1 solver), restarted at every epoch boundary from the exact state.

Checkpoint (get_state / set_state) = augmented state vector + integrator step-size carry + RNG states (alarms /
telemetry, red, policy sampling) + controller state (budgets, hardening timers, last actions, alarm history,
red history). Restoring a checkpoint and continuing reproduces the uninterrupted run bit for bit (E1).

Reward vector per epoch (13 channels): r_ij,k = -int_epoch (1 - s_ij) dt / T_ep (12), r_cost,k = -cost_k / B_blue.
Blue observation (vector, 25): alarms of the last two epochs (3+3), telemetry (RMS COI frequency deviation of the
last epoch [x10 Hz], 10 x (1 - water service-level proxy)), hardening time left / H_h (3), last blue action
one-hot (3x4), k/K, remaining budget fraction. No direct access to c_a or s_ij.
"""
from __future__ import annotations

import copy
import pickle

import numpy as np

from .common import CACHE
from .config import EnvConfig, GROUPS
from .d1bridge import d1scen, d1solvers as S
from .observation import AlarmModel
from .red import RedPolicy, NoRed
from .twin import TwinModel

_BASE: dict = {}
_TAB = S.sdirk4_hw()
OBS_DIM = 25
IDX_FW = 3          # (F, W) in the row-major 3x4 order of S


def base_data():
    """case39 grid + assets + managed groups (per-process cache, pickled in results/cache)."""
    if _BASE:
        return _BASE
    p = CACHE / "case39_base.pkl"
    if p.exists():
        g, assets = pickle.loads(p.read_bytes())
    else:
        g, assets = d1scen.case39_base()
        p.write_bytes(pickle.dumps((g, assets)))
    groups = {"LAA": np.nonzero(d1scen.targets_case39(assets, g, "S1"))[0],
              "GOV": np.nonzero(d1scen.targets_case39(assets, g, "S2"))[0],
              "PLC": assets.idx("PLC")}
    _BASE.update(grid=g, assets=assets, groups=groups)
    return _BASE


def draw_p0(cfg: EnvConfig, seed: int, na: int) -> np.ndarray:
    if cfg.p0_fixed is not None:
        return np.full(na, float(cfg.p0_fixed))
    return np.random.default_rng([20261212, int(seed)]).uniform(*cfg.p0_range, size=na)


class DefenceEnv:
    def __init__(self, cfg: EnvConfig | None = None, seed: int = 0, red: RedPolicy | None = None,
                 stream: int = 0):
        self.cfg = cfg or EnvConfig()
        self.seed, self.stream = int(seed), int(stream)
        b = base_data()
        self.groups = b["groups"]
        self.gidx = [self.groups[g] for g in GROUPS]
        na = b["assets"].na
        self.p0 = draw_p0(self.cfg, self.seed, na)
        self.model = TwinModel(b["grid"], b["assets"], self.groups, self.p0, self.cfg.adaptive, self.cfg,
                               ramp=self.cfg.ramp)
        self.x_eq = self.model.equilibrium()
        self.alarm = AlarmModel(self.cfg.obs_model, self.cfg.c_on, self.cfg.stage_edges)
        self.red = red or NoRed()
        self.levels = np.asarray(self.cfg.red_levels, float)
        self.w = np.asarray(self.cfg.weights, float)
        self.last_solution = None
        self.st = None

    # ------------------------------------------------------------------ episode control
    def reset(self, episode: int = 0, red: RedPolicy | None = None):
        if red is not None:
            self.red = red
        cfg, m = self.cfg, self.model
        self.episode = int(episode)
        self.rng = np.random.default_rng([self.seed, self.stream, self.episode, 0])
        self.prng = np.random.default_rng([self.seed, self.stream, self.episode, 2])
        self.red.reset(np.random.default_rng([self.seed, self.stream, self.episode, 1]), cfg.K, cfg.Delta)
        m.reset_inputs()
        X = np.zeros(m.n_aug)
        X[:m.n] = self.x_eq
        na = m.na
        self.st = {"k": 0, "X": X, "h": 1e-4, "th_prev": np.zeros(na), "tau_prev": 0.0,
                   "red_used": 0.0, "blue_used": 0.0, "harden_left": np.zeros(3, np.int64),
                   "last_blue": np.zeros(3, np.int64), "red_own": [], "alarms": np.zeros((2, 3), np.int8),
                   "tele": np.array([0.0, 1.0]), "done": False, "campaign_start": None}
        return self.obs()

    def obs_dict(self):
        st, cfg = self.st, self.cfg
        return {"k": st["k"], "alarms": st["alarms"][0].copy(), "alarms_prev": st["alarms"][1].copy(),
                "f_rms_hz": float(st["tele"][0]), "water_proxy": float(st["tele"][1]),
                "harden_left": st["harden_left"].copy(), "last_blue": st["last_blue"].copy(),
                "budget_left": cfg.B_blue - st["blue_used"]}

    def obs(self):
        st, cfg = self.st, self.cfg
        o = np.zeros(OBS_DIM)
        o[0:3] = st["alarms"][0]
        o[3:6] = st["alarms"][1]
        o[6] = 10.0 * st["tele"][0]
        o[7] = 10.0 * (1.0 - st["tele"][1])
        o[8:11] = st["harden_left"] / cfg.H_h
        o[11 + 4 * np.arange(3) + st["last_blue"]] = 1.0
        o[23] = st["k"] / cfg.K
        o[24] = (cfg.B_blue - st["blue_used"]) / cfg.B_blue
        return o

    def action_cost(self, a):
        cfg = self.cfg
        return np.array([0.0, cfg.cost_harden, cfg.cost_isolate_per_min * cfg.Delta / 60.0,
                         cfg.cost_restore])[np.asarray(a)]

    # ------------------------------------------------------------------ one decision epoch
    def step(self, blue_action, red_override=None):
        cfg, m, st = self.cfg, self.model, self.st
        assert not st["done"], "episode finished"
        k = st["k"]
        tk = k * cfg.Delta
        # ---- red (abstract stressor)
        if red_override is None:
            obs_red = {"k": k, "own": [a.copy() for a in st["red_own"]],
                       "blue_prev": st["last_blue"].copy() if k > 0 else None}
            lv = np.asarray(self.red.act(obs_red), np.int64).copy()
        else:
            lv = np.asarray(red_override, np.int64).copy()
        effort = float(self.levels[lv].sum() * cfg.Delta / 60.0)
        if effort > cfg.B_red - st["red_used"] + 1e-9:
            lv[:] = 0
            effort = 0.0
        if effort > 0 and st["campaign_start"] is None:
            st["campaign_start"] = tk
        th_new = np.zeros(m.na)
        for gi, idx in enumerate(self.gidx):
            th_new[idx] = self.levels[lv[gi]]
        tau_new = float(self.levels[lv].max())
        # ---- blue (budget-feasible, groups processed in order LAA, GOV, PLC)
        a = np.asarray(blue_action, np.int64).copy()
        cvec = self.action_cost(a)
        cost = 0.0
        for gi in range(3):
            if cvec[gi] > cfg.B_blue - st["blue_used"] - cost + 1e-9:
                a[gi] = 0
                cvec[gi] = 0.0
            cost += cvec[gi]
        hl = st["harden_left"].copy()
        hl[a == 1] = cfg.H_h
        harden, isolate, restore = hl > 0, a == 2, a == 3
        iso_prev = st["last_blue"] == 2
        m.set_epoch_inputs(tk, st["th_prev"], th_new, st["tau_prev"], tau_new, harden, isolate, restore, iso_prev)
        # ---- integrate the epoch (restart from the exact state; quadratures reset)
        X = st["X"].copy()
        X[m.n:] = 0.0
        r = self._integrate(tk, X, st["h"])
        dts = np.diff(r.ts)
        h_next = float(max(dts[-2:])) if len(dts) > 1 else float(dts[-1])
        if cfg.h0_mode != "carry":
            h_next = 1e-4
        # ---- detector alarms (1-min windows) and telemetry
        nw = max(1, int(round(cfg.Delta / cfg.window_s)))
        tw = tk + (np.arange(nw) + 0.5) * cfg.Delta / nw
        Cw = r.sol(tw)[:, m.oc:m.oal]
        cg = np.stack([Cw[:, idx].mean(axis=1) for idx in self.gidx], axis=1)     # (nw, 3)
        u = self.rng.random(3)
        alarms, P = self.alarm.sample(cg, u)
        z = self.rng.standard_normal(2)
        Y = r.y
        q = Y[m.n:]
        f_rms = float(np.sqrt(max(q[12], 0.0) / cfg.Delta) / (2 * np.pi))
        w_true = float(1.0 - q[IDX_FW] / cfg.Delta)
        tele = np.array([max(0.0, f_rms + cfg.sigma_f_hz * z[0]), float(np.clip(w_true + cfg.sigma_w * z[1], 0, 1))])
        # ---- rewards
        rew = np.zeros(13)
        rew[:12] = -q[:12] / cfg.T_ep
        rew[12] = -cost / cfg.B_blue
        # ---- state update
        c_end = Y[m.oc:m.oal]
        info = {"k": k, "red_levels": lv, "effort": effort, "blue": a, "cost": cost, "alarms": alarms,
                "P_alarm": P, "c_group_end": np.array([c_end[idx].mean() for idx in self.gidx]),
                "c_group_max_win": cg.max(axis=0), "s_end": Y[m.os:m.n].copy(), "f_rms_hz": f_rms,
                "water_mean": w_true, "steps": r.stats["steps"], "nfev": r.stats["nfev"],
                "harden_active": harden.astype(np.int8), "inputs": (tk, st["th_prev"].copy(), th_new.copy(),
                                                                       st["tau_prev"], tau_new, harden.copy(),
                                                                       isolate.copy(), restore.copy(),
                                                                       iso_prev.copy())}
        st["X"] = Y.copy()
        st["h"] = h_next
        st["th_prev"], st["tau_prev"] = th_new, tau_new
        st["red_used"] += effort
        st["blue_used"] += cost
        st["red_own"].append(lv.copy())
        st["harden_left"] = np.maximum(hl - 1, 0)
        st["last_blue"] = a
        st["alarms"] = np.stack([alarms, st["alarms"][0]])
        st["tele"] = tele
        st["k"] = k + 1
        st["done"] = st["k"] >= cfg.K
        self.last_solution = r
        return self.obs(), rew, st["done"], info

    def _integrate(self, tk, X, h0):
        cfg, m = self.cfg, self.model
        stops = [tk + cfg.ramp] if 0 < cfg.ramp < cfg.Delta else []
        for attempt, hh in enumerate((h0, 1e-4, 1e-6)):
            r = S.DIRK(_TAB, m.f_aug, m.jac_aug, rtol=cfg.rtol, atol=cfg.atol, h0=hh,
                       tstops=stops).solve(tk, X, tk + cfg.Delta)
            if r.success:
                r.stats["attempt"] = attempt
                return r
        raise RuntimeError(f"integration failed at t={tk}: {r.message}")

    # ------------------------------------------------------------------ checkpoint / restart
    def get_state(self):
        return {"st": copy.deepcopy(self.st), "rng": copy.deepcopy(self.rng.bit_generator.state),
                "prng": copy.deepcopy(self.prng.bit_generator.state), "red": self.red.get_state(),
                "episode": self.episode, "seed": self.seed, "stream": self.stream}

    def set_state(self, S_):
        assert S_["seed"] == self.seed, "checkpoint from another environment draw"
        self.st = copy.deepcopy(S_["st"])
        self.episode = S_["episode"]
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = copy.deepcopy(S_["rng"])
        self.prng = np.random.default_rng()
        self.prng.bit_generator.state = copy.deepcopy(S_["prng"])
        self.red.set_state(S_["red"])


# ---------------------------------------------------------------------- episode runner
def t_rec_epoch_grid(s_end, Delta, t_start, thr=0.95):
    """t_rec per channel on the epoch grid: time from campaign start until s_ij stays >= thr up to the end
    (0 if never below, NaN if below at the end). s_end: (K, 12) epoch-end values."""
    K = s_end.shape[0]
    out = np.zeros(12)
    for j in range(12):
        below = np.nonzero(s_end[:, j] < thr)[0]
        if len(below) == 0:
            out[j] = 0.0
        elif below[-1] == K - 1:
            out[j] = np.nan
        else:
            out[j] = (below[-1] + 1) * Delta - (t_start or 0.0)
    return out


def run_episode(env: DefenceEnv, policy, episode: int, red: RedPolicy | None = None, keep_trace=False):
    obs = env.reset(episode, red)
    if hasattr(policy, "reset"):
        policy.reset(env)
    R = np.zeros((env.cfg.K, 13))
    s_end = np.zeros((env.cfg.K, 12))
    trace = []
    acts = np.zeros((env.cfg.K, 3), np.int64)
    reds = np.zeros((env.cfg.K, 3), np.int64)
    done = False
    while not done:
        a = policy.act(obs, env)
        obs, r, done, info = env.step(a)
        k = info["k"]
        R[k] = r
        s_end[k] = info["s_end"]
        acts[k] = info["blue"]
        reds[k] = info["red_levels"]
        if keep_trace:
            trace.append({kk: v for kk, v in info.items() if kk != "inputs"})
    L = -R[:, :12].sum(0)              # = (1/T_ep) int (1 - s_ij) dt per channel
    out = {"episode": episode, "L": L, "L_sum": float(L.sum()), "cost": float(env.st["blue_used"]),
           "return_scalar": float((R * env.w).sum()), "returns": R.sum(0),
           "t_rec": t_rec_epoch_grid(s_end, env.cfg.Delta, env.st["campaign_start"]),
           "red_effort": float(env.st["red_used"]), "campaign_start": env.st["campaign_start"],
           "n_actions": np.array([(acts == j).sum() for j in range(4)]), "acts": acts, "reds": reds,
           "R": R}
    if keep_trace:
        out["trace"] = trace
    return out
