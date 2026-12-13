"""PPO agents (PyTorch, CPU, small MLPs) for the blue defender and the abstract red stressor learner.

Blue variants (identical networks, learning rates and sample budgets):
  P-scalar     one value head on the scalar reward sum_c w_c r_c; the same advantage for every action head.
  P-dec        13 value heads (one per channel); advantage sum_c w_c A_c for every action head (HRA-like).
  P-cm(M)      P-dec with causal mask M (3 x 13): action head g uses A_g = sum_c M[g, c] w_c A_c
               (variants P-cm-M1, P-cm-learned, P-cm-oracle differ only in M).
  P-tucker     O3-style: reward tensor X (episode x epoch x channel x group-action) of the current batch,
               X[e,k,c,4g+a] = w_c r_c[e,k] * 1[a_g(e,k) = a]; Tucker decomposition (tensorly, ranks TUCKER_RANKS),
               refitted every TUCKER_EVERY iterations; the channel factor U (13 x r_C, orthonormal; aligned to the
               previous fit by orthogonal Procrustes so that heads keep their meaning) defines r_C latent channels
               z = U^T (w * r); the critic has r_C heads (latent components); per-channel advantages are
               reconstructed as A_c = sum_l U[c, l] A_l and the causal mask enters by zeroing the (g, c) entries
               outside the structural mask M1 (as in O3): A_g = sum_c M1[g, c] A_c.
Policy: obs (25) -> 64 -> 64 -> 3 heads x 4 logits (factorised multi-discrete); clipped surrogate per head.
Red learner (C5a): obs_red (21: k/K, own last action one-hot 7, blue actions of the previous epoch one-hot 12,
remaining effort-budget fraction) -> 64 -> 64 -> 7 logits (none, or one group x {low, high}); reward per epoch =
total resilience loss of the epoch (zero-sum on the 12 resilience channels) - effort / B_red.
Rollouts run in worker processes with numpy copies of the policies; blue sampling uses env.prng and red sampling the
red's own RNG (both part of the checkpoint -> common random numbers in counterfactual re-simulation).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .config import CHANNELS, EnvConfig
from .env import OBS_DIM, DefenceEnv
from .red import NG, RedPolicy, levels_to_single, make_red, single_to_levels

N_CH = len(CHANNELS)
HID = 64
RED_OBS = 21
# shared PPO hyper-parameters, chosen in the seed-0 pilot with P-scalar and P-dec (ROUNDS R6): setting 3
HP = {"gamma": 0.99, "lam": 0.95, "lr_pi": 1e-3, "lr_v": 1e-3, "clip": 0.2, "epochs": 4, "minibatches": 4,
      "ent": 0.01, "vcoef": 1.0, "max_grad": 0.5, "batch_episodes": 16, "reward_scale": 10.0, "noop_bias": 4.0}
HP_DEFAULT1 = {"lr_pi": 3e-4, "noop_bias": 0.0}    # pilot setting 1 (abandoned)
HP_ALT = {"lr_pi": 1e-3, "noop_bias": 2.0}     # pilot setting 2 (ROUNDS R6)
HP_ALT3 = {"lr_pi": 1e-3, "noop_bias": 4.0}    # pilot setting 3 (ROUNDS R6)
TUCKER_RANKS = (8, 8, 4, 6)          # (episode, epoch, channel, group-action); r_C = 4 latent channels
TUCKER_EVERY = 5


# ------------------------------------------------------------------------------------------- numpy policies
def np_forward(Wt, x):
    h = np.tanh(x @ Wt["W0"] + Wt["b0"])
    h = np.tanh(h @ Wt["W1"] + Wt["b1"])
    return h @ Wt["W2"] + Wt["b2"]


def _sample(lg, u, greedy=False):
    lg = lg - lg.max(axis=-1, keepdims=True)
    p = np.exp(lg)
    p /= p.sum(axis=-1, keepdims=True)
    if greedy:
        a = p.argmax(axis=-1)
    else:
        a = np.minimum((np.cumsum(p, axis=-1) < u[..., None]).sum(axis=-1), p.shape[-1] - 1)
    return a, np.log(np.take_along_axis(p, a[..., None], -1)[..., 0] + 1e-12)


class NumpyPolicy:
    """Blue policy from numpy weights (3 heads x 4 actions); 3 uniforms from env.prng per decision."""
    name = "ppo"

    def __init__(self, Wt, greedy=False):
        self.Wt, self.greedy = Wt, greedy
        self.last_logp = None

    def reset(self, env):
        pass

    def act(self, obs, env):
        lg = np_forward(self.Wt, obs[None])[0].reshape(3, 4)
        a, lp = _sample(lg, env.prng.random(3), self.greedy)
        self.last_logp = lp
        return a.astype(np.int64)


class LearnedRed(RedPolicy):
    """Learned red stressor (7 abstract pressure actions); samples with its own RNG (reset by the env)."""
    name = "learned"

    def __init__(self, Wt, red_levels=(0.0, 0.5, 1.0), B_red=90.0, record=False):
        self.Wt, self.levels, self.B_red, self.record = Wt, np.asarray(red_levels, float), float(B_red), record

    def reset(self, rng, K, Delta):
        super().reset(rng, K, Delta)
        self.traj = {"obs": [], "act": [], "logp": []}

    def features(self, obs):
        x = np.zeros(RED_OBS)
        x[0] = obs["k"] / self.K
        own = obs["own"]
        x[1 + (levels_to_single(own[-1]) if own else 0)] = 1.0
        if obs["blue_prev"] is not None:
            x[8 + 4 * np.arange(NG) + np.asarray(obs["blue_prev"])] = 1.0
        used = sum(float(self.levels[np.asarray(lv)].sum()) for lv in own) * self.Delta / 60.0
        x[20] = 1.0 - used / self.B_red
        return x

    def act(self, obs):
        x = self.features(obs)
        a, lp = _sample(np_forward(self.Wt, x[None]), np.array([self.rng.random()]))
        a, lp = int(a[0]), float(lp[0])
        if self.record:
            self.traj["obs"].append(x)
            self.traj["act"].append(a)
            self.traj["logp"].append(float(lp))
        return single_to_levels(a)

    def get_state(self):                       # weights are constant: keep them out of the deep copy
        Wt, self.Wt = self.Wt, None
        st = super().get_state()
        self.Wt = Wt
        st.pop("Wt", None)
        return st

    def set_state(self, st):
        Wt = self.Wt
        super().set_state(st)
        self.Wt = Wt


def build_red(spec, cfg):
    if isinstance(spec, str):
        return make_red(spec)
    return LearnedRed(spec[1], cfg.red_levels, cfg.B_red)


# ------------------------------------------------------------------------------------------- worker side
_ENV_CACHE = {}


def get_env(cfg_dict, seed, stream):
    key = (json.dumps(cfg_dict, sort_keys=True), seed, stream)
    if key not in _ENV_CACHE:
        _ENV_CACHE.clear()
        cfg = EnvConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg_dict.items()
                           if k not in ("K", "H_h")})
        _ENV_CACHE[key] = DefenceEnv(cfg, seed=seed, stream=stream)
    return _ENV_CACHE[key]


def rollout_blue(Wb, cfg_dict, seed, stream, episodes, red_specs, greedy=False):
    """Blue episodes with the numpy policy; returns per-episode arrays."""
    env = get_env(cfg_dict, seed, stream)
    pol = NumpyPolicy(Wb, greedy)
    K = env.cfg.K
    out = []
    for ep, spec in zip(episodes, red_specs):
        obs = env.reset(ep, build_red(spec, env.cfg))
        O = np.zeros((K, OBS_DIM), np.float32)
        A = np.zeros((K, 3), np.int8)
        AX = np.zeros((K, 3), np.int8)
        LP = np.zeros((K, 3), np.float32)
        R = np.zeros((K, N_CH))
        RED = np.zeros((K, 3), np.int8)
        for k in range(K):
            O[k] = obs
            a = pol.act(obs, env)
            obs, r, done, info = env.step(a)
            A[k], AX[k], LP[k], R[k], RED[k] = a, info["blue"], pol.last_logp, r, info["red_levels"]
        out.append({"obs": O, "act": A, "act_exec": AX, "logp": LP, "rew": R, "red": RED, "episode": ep,
                    "red_spec": spec if isinstance(spec, str) else "learned"})
    return out


def rollout_red(Wr, Wb, cfg_dict, seed, stream, episodes):
    """Red-learner episodes against a fixed blue numpy policy."""
    env = get_env(cfg_dict, seed, stream)
    pol = NumpyPolicy(Wb)
    K = env.cfg.K
    out = []
    for ep in episodes:
        red = LearnedRed(Wr, env.cfg.red_levels, env.cfg.B_red, record=True)
        obs = env.reset(ep, red)
        R = np.zeros((K, N_CH))
        EFF = np.zeros(K)
        for k in range(K):
            obs, r, done, info = env.step(pol.act(obs, env))
            R[k], EFF[k] = r, info["effort"]
        out.append({"obs": np.array(red.traj["obs"], np.float32), "act": np.array(red.traj["act"], np.int8),
                    "logp": np.array(red.traj["logp"], np.float32), "rew_blue": R, "effort": EFF,
                    "rew": -R[:, :12].sum(axis=1) - EFF / env.cfg.B_red, "episode": ep})
    return out


# ------------------------------------------------------------------------------------------- torch side
def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def mlp(nin, nout, gain, seed):
    torch, nn = _torch()
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(nin, HID), nn.Tanh(), nn.Linear(HID, HID), nn.Tanh(), nn.Linear(HID, nout))
    for m in net:
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, np.sqrt(2))
            nn.init.zeros_(m.bias)
    nn.init.orthogonal_(net[-1].weight, gain)
    return net


def to_numpy(net):
    lin = [m for m in net if hasattr(m, "weight")]
    W = {}
    for i, l in enumerate(lin):
        W[f"W{i}"] = l.weight.detach().numpy().T.astype(np.float64).copy()
        W[f"b{i}"] = l.bias.detach().numpy().astype(np.float64).copy()
    return W


def gae(rew, val, gamma, lam):
    """rew (E, K, H), val (E, K+1, H) with val[:, K] = 0 -> advantages (E, K, H)."""
    E, K, H = rew.shape
    adv = np.zeros_like(rew)
    last = np.zeros((E, H))
    for t in range(K - 1, -1, -1):
        delta = rew[:, t] + gamma * val[:, t + 1] - val[:, t]
        last = delta + gamma * lam * last
        adv[:, t] = last
    return adv


def disc_returns(rew, gamma):
    out = np.zeros_like(rew)
    acc = np.zeros(rew.shape[:1] + rew.shape[2:])
    for t in range(rew.shape[1] - 1, -1, -1):
        acc = rew[:, t] + gamma * acc
        out[:, t] = acc
    return out


def ppo_update(pi, vf, opt_pi, opt_v, obs, act, logp_old, adv_heads, v_targets, n_heads, n_act, hp, rng):
    """obs (N, d); act (N, n_heads); adv_heads (N, n_heads) normalised; v_targets (N, H)."""
    torch, nn = _torch()
    N = obs.shape[0]
    O = torch.as_tensor(obs, dtype=torch.float32)
    A = torch.as_tensor(act, dtype=torch.long)
    LP0 = torch.as_tensor(logp_old, dtype=torch.float32)
    ADV = torch.as_tensor(adv_heads, dtype=torch.float32)
    VT = torch.as_tensor(v_targets, dtype=torch.float32)
    stats = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "kl": 0.0, "clipfrac": 0.0}
    nb = 0
    for _ in range(hp["epochs"]):
        perm = rng.permutation(N)
        for mb in np.array_split(perm, hp["minibatches"]):
            mb = torch.as_tensor(mb)
            lg = pi(O[mb]).view(-1, n_heads, n_act)
            dist = torch.distributions.Categorical(logits=lg)
            lp = dist.log_prob(A[mb])
            ratio = torch.exp(lp - LP0[mb])
            s1 = ratio * ADV[mb]
            s2 = ratio.clamp(1 - hp["clip"], 1 + hp["clip"]) * ADV[mb]
            ent = dist.entropy().mean()
            loss_pi = -torch.min(s1, s2).mean() - hp["ent"] * ent
            opt_pi.zero_grad()
            loss_pi.backward()
            nn.utils.clip_grad_norm_(pi.parameters(), hp["max_grad"])
            opt_pi.step()
            loss_v = ((vf(O[mb]) - VT[mb]) ** 2).mean() * hp["vcoef"]
            opt_v.zero_grad()
            loss_v.backward()
            nn.utils.clip_grad_norm_(vf.parameters(), hp["max_grad"])
            opt_v.step()
            with torch.no_grad():
                stats["pi_loss"] += float(loss_pi)
                stats["v_loss"] += float(loss_v)
                stats["entropy"] += float(ent)
                stats["kl"] += float((LP0[mb] - lp).mean())
                stats["clipfrac"] += float(((ratio - 1).abs() > hp["clip"]).float().mean())
            nb += 1
    return {k: v / nb for k, v in stats.items()}


def procrustes_align(U_new, U_old):
    if U_old is None:
        return U_new
    a, _, bt = np.linalg.svd(U_new.T @ U_old)
    return U_new @ (a @ bt)


def sign_fix(U):
    idx = np.abs(U).argmax(axis=0)
    return U * np.sign(U[idx, np.arange(U.shape[1])])


# ------------------------------------------------------------------------------------------- blue trainer
class BlueTrainer:
    def __init__(self, variant, seed, cfg: EnvConfig, mask=None, hp=None, njobs=2, outdir=None,
                 init=None, stream=0, ep_offset=0, torch_threads=1):
        torch, _ = _torch()
        torch.set_num_threads(torch_threads)
        self.variant, self.seed, self.cfg = variant, int(seed), cfg
        self.cfg_dict = cfg.to_dict()
        self.hp = dict(HP, **(hp or {}))
        self.njobs, self.stream, self.ep_offset = njobs, stream, ep_offset
        self.outdir = Path(outdir) if outdir else None
        self.w = np.asarray(cfg.weights, float)
        self.mask = None if mask is None else np.asarray(mask, float)
        self.kind = {"P-scalar": "scalar", "P-dec": "dec", "P-tucker": "tucker"}.get(variant, "cm")
        self.n_v = {"scalar": 1, "dec": N_CH, "cm": N_CH, "tucker": TUCKER_RANKS[2]}[self.kind]
        if self.kind in ("cm", "tucker"):
            assert self.mask is not None and self.mask.shape == (3, N_CH)
        net_seed = 1000 + self.seed
        self.pi = mlp(OBS_DIM, 12, 0.01, net_seed)
        self.vf = mlp(OBS_DIM, self.n_v, 1.0, net_seed + 1)
        self.U = None
        nb = self.hp.get("noop_bias", 0.0)       # initial logit bias of no-op (exploration that respects the budget)
        if nb:
            torch_ = _torch()[0]
            with torch_.no_grad():
                self.pi[-1].bias[0::4] = nb
        if init is not None:                     # warm start (E6): {"pi": state_dict, "vf": ..., "U": ...}
            self.pi.load_state_dict(init["pi"])
            self.vf.load_state_dict(init["vf"])
            self.U = init.get("U")
        self.opt_pi = torch.optim.Adam(self.pi.parameters(), lr=self.hp["lr_pi"])
        self.opt_v = torch.optim.Adam(self.vf.parameters(), lr=self.hp["lr_v"])
        self.rng = np.random.default_rng([self.seed, 77, ep_offset])
        self.history = []
        self.episodes_done = 0
        self.it = 0
        self.t_decomp = []
        self.last_data = []

    # ---- heads
    def head_rewards(self, R):
        wr = R * self.w
        if self.kind == "scalar":
            return wr.sum(-1, keepdims=True)
        if self.kind == "tucker":
            return wr @ self.U
        return wr

    def policy_adv(self, adv):
        if self.kind == "scalar":
            A = np.repeat(adv, 3, axis=-1)
        elif self.kind == "dec":
            A = np.repeat(adv.sum(-1, keepdims=True), 3, axis=-1)
        elif self.kind == "cm":
            A = adv @ self.mask.T
        else:
            A = (adv @ self.U.T) @ self.mask.T
        A = A.reshape(-1, 3)
        return (A - A.mean(0)) / (A.std(0) + 1e-8)

    def refit_tucker(self, R, ACT):
        import tensorly as tl
        from tensorly.decomposition import tucker
        E, K, C = R.shape
        X = np.zeros((E, K, C, 12))
        wr = R * self.w
        for g in range(3):
            for a in range(4):
                X[..., 4 * g + a] = wr * (ACT[..., g] == a)[..., None]
        t0 = time.perf_counter()
        core, factors = tucker(tl.tensor(X), rank=list(TUCKER_RANKS), init="svd", n_iter_max=100, tol=1e-8,
                               random_state=self.seed)
        dt = time.perf_counter() - t0
        U = sign_fix(np.asarray(factors[2]))
        U = procrustes_align(U, self.U)
        Xhat = tl.tucker_to_tensor((core, factors))
        self.tucker_info = {"rel_err": float(np.linalg.norm(X - Xhat) / max(np.linalg.norm(X), 1e-300)),
                            "channel_energy_captured": float(np.linalg.norm(np.einsum("ekca,cl->ekla", X, U)) ** 2
                                                             / max(np.linalg.norm(X) ** 2, 1e-300))}
        self.U = U
        return dt

    # ---- red sampling for training episodes
    def red_specs(self, sampler, n):
        return [sampler(self.rng) for _ in range(n)]

    def train(self, n_episodes, red_sampler, par, ckpt_at=(), log_every=5, keep_last=10, label=""):
        torch, _ = _torch()
        hp = self.hp
        B = hp["batch_episodes"]
        K = self.cfg.K
        target = self.episodes_done + n_episodes
        while self.episodes_done < target:
            t_it = time.perf_counter()
            Wb = to_numpy(self.pi)
            eps = list(range(self.ep_offset + self.episodes_done, self.ep_offset + self.episodes_done + B))
            specs = self.red_specs(red_sampler, B)
            blocks = np.array_split(np.arange(B), self.njobs)
            res = par(delayed_rollout(Wb, self.cfg_dict, self.seed, self.stream, [eps[i] for i in b],
                                      [specs[i] for i in b]) for b in blocks)
            data = [d for r in res for d in r]
            t_sim = time.perf_counter() - t_it
            O = np.stack([d["obs"] for d in data]).astype(np.float64)
            ACT = np.stack([d["act"] for d in data]).astype(np.int64)
            LP = np.stack([d["logp"] for d in data]).astype(np.float64)
            R = np.stack([d["rew"] for d in data])
            t_dec = 0.0
            if self.kind == "tucker" and (self.U is None or self.it % TUCKER_EVERY == 0):
                t_dec = self.refit_tucker(R, ACT)
                self.t_decomp.append(t_dec)
            t_up0 = time.perf_counter()
            HR = self.head_rewards(R) * hp["reward_scale"]
            with torch.no_grad():
                V = self.vf(torch.as_tensor(O.reshape(-1, OBS_DIM), dtype=torch.float32)).numpy()
            V = V.reshape(len(data), K, self.n_v)
            Vx = np.concatenate([V, np.zeros((len(data), 1, self.n_v))], axis=1)
            adv = gae(HR, Vx, hp["gamma"], hp["lam"])
            vt = (adv + V).reshape(-1, self.n_v)
            Apol = self.policy_adv(adv)
            st = ppo_update(self.pi, self.vf, self.opt_pi, self.opt_v, O.reshape(-1, OBS_DIM), ACT.reshape(-1, 3),
                            LP.reshape(-1, 3), Apol, vt, 3, 4, hp, self.rng)
            t_up = time.perf_counter() - t_up0
            self.episodes_done += B
            self.it += 1
            ret = (R * self.w).sum(axis=(1, 2))
            rec = {"iter": self.it, "episodes": self.episodes_done, "return_mean": float(ret.mean()),
                   "L_sum_mean": float(-R[:, :, :12].sum(axis=(1, 2)).mean()),
                   "cost_mean": float(-R[:, :, 12].sum(axis=1).mean() * self.cfg.B_blue),
                   "n_harden": float((ACT == 1).sum() / len(data)), "n_isolate": float((ACT == 2).sum() / len(data)),
                   "n_restore": float((ACT == 3).sum() / len(data)), "t_sim_s": t_sim, "t_update_s": t_up,
                   "t_decomp_s": t_dec, "t_iter_s": time.perf_counter() - t_it, **st}
            if self.kind == "tucker":
                rec.update(self.tucker_info)
            self.history.append(rec)
            self.last_data = (self.last_data + [{"obs": O, "rew": R, "act": ACT}])[-keep_last:]
            if self.it % log_every == 0:
                print(f"[{label}{self.variant} s{self.seed}] it {self.it} ep {self.episodes_done}: "
                      f"ret {rec['return_mean']:.3f} L {rec['L_sum_mean']:.3f} cost {rec['cost_mean']:.1f} "
                      f"H/I/R {rec['n_harden']:.1f}/{rec['n_isolate']:.1f}/{rec['n_restore']:.1f} "
                      f"ent {st['entropy']:.2f} kl {st['kl']:.4f} t {rec['t_iter_s']:.1f}s", flush=True)
            if self.outdir is not None and self.episodes_done in ckpt_at:
                self.save(tag=f"ep{self.episodes_done}")
                self.save_last_data(f"last_data_ep{self.episodes_done}.npz")
                self.save_history(f"history_ep{self.episodes_done}.csv")
        return self.history

    def state(self):
        return {"pi": {k: v.clone() for k, v in self.pi.state_dict().items()},
                "vf": {k: v.clone() for k, v in self.vf.state_dict().items()}, "U": self.U}

    def save(self, tag="final"):
        torch, _ = _torch()
        self.outdir.mkdir(parents=True, exist_ok=True)
        torch.save({**self.state(), "variant": self.variant, "seed": self.seed, "kind": self.kind,
                    "mask": self.mask, "n_v": self.n_v, "episodes": self.episodes_done, "hp": self.hp},
                   self.outdir / f"model_{tag}.pt")

    def save_history(self, name="history.csv"):
        import pandas as pd
        self.outdir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.history).to_csv(self.outdir / name, index=False)

    def save_last_data(self, name="last_data.npz"):
        self.outdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.outdir / name, obs=np.concatenate([d["obs"] for d in self.last_data]).astype(np.float32),
                            rew=np.concatenate([d["rew"] for d in self.last_data]),
                            act=np.concatenate([d["act"] for d in self.last_data]).astype(np.int8))


def delayed_rollout(*args, **kw):
    from joblib import delayed
    return delayed(rollout_blue)(*args, **kw)


# ------------------------------------------------------------------------------------------- red trainer
class RedTrainer:
    def __init__(self, seed, cfg: EnvConfig, hp=None, njobs=2, init=None, stream=0, ep_offset=0, torch_threads=1):
        torch, _ = _torch()
        torch.set_num_threads(torch_threads)
        self.seed, self.cfg, self.cfg_dict = int(seed), cfg, cfg.to_dict()
        self.hp = dict(HP, **(hp or {}))
        self.njobs, self.stream, self.ep_offset = njobs, stream, ep_offset
        self.pi = mlp(RED_OBS, 7, 0.01, 5000 + self.seed)
        self.vf = mlp(RED_OBS, 1, 1.0, 5001 + self.seed)
        if init is not None:
            self.pi.load_state_dict(init["pi"])
            self.vf.load_state_dict(init["vf"])
        self.opt_pi = torch.optim.Adam(self.pi.parameters(), lr=self.hp["lr_pi"])
        self.opt_v = torch.optim.Adam(self.vf.parameters(), lr=self.hp["lr_v"])
        self.rng = np.random.default_rng([self.seed, 78, ep_offset])
        self.history = []
        self.episodes_done = 0

    def train(self, n_episodes, Wb, par, label="", log_every=5):
        from joblib import delayed
        torch, _ = _torch()
        hp = self.hp
        B = hp["batch_episodes"]
        target = self.episodes_done + n_episodes
        while self.episodes_done < target:
            t0 = time.perf_counter()
            Wr = to_numpy(self.pi)
            eps = list(range(self.ep_offset + self.episodes_done, self.ep_offset + self.episodes_done + B))
            blocks = np.array_split(np.arange(B), self.njobs)
            res = par(delayed(rollout_red)(Wr, Wb, self.cfg_dict, self.seed, self.stream, [eps[i] for i in b])
                      for b in blocks)
            data = [d for r in res for d in r]
            O = np.stack([d["obs"] for d in data]).astype(np.float64)
            A = np.stack([d["act"] for d in data]).astype(np.int64)
            LP = np.stack([d["logp"] for d in data]).astype(np.float64)
            Rr = np.stack([d["rew"] for d in data])[..., None] * hp["reward_scale"]
            E, K = A.shape
            with torch.no_grad():
                V = self.vf(torch.as_tensor(O.reshape(-1, RED_OBS), dtype=torch.float32)).numpy().reshape(E, K, 1)
            adv = gae(Rr, np.concatenate([V, np.zeros((E, 1, 1))], axis=1), hp["gamma"], hp["lam"])
            vt = (adv + V).reshape(-1, 1)
            Ap = adv.reshape(-1, 1)
            Ap = (Ap - Ap.mean()) / (Ap.std() + 1e-8)
            st = ppo_update(self.pi, self.vf, self.opt_pi, self.opt_v, O.reshape(-1, RED_OBS), A.reshape(-1, 1),
                            LP.reshape(-1, 1), Ap, vt, 1, 7, hp, self.rng)
            self.episodes_done += B
            Rb = np.stack([d["rew_blue"] for d in data])
            rec = {"episodes": self.episodes_done, "red_return": float(np.stack([d["rew"] for d in data]).sum(1).mean()),
                   "blue_L_sum": float(-Rb[:, :, :12].sum(axis=(1, 2)).mean()),
                   "blue_cost": float(-Rb[:, :, 12].sum(1).mean() * self.cfg.B_blue),
                   "effort": float(np.stack([d["effort"] for d in data]).sum(1).mean()),
                   "t_iter_s": time.perf_counter() - t0, **st}
            self.history.append(rec)
            if len(self.history) % log_every == 0:
                print(f"[{label}red s{self.seed}] ep {self.episodes_done}: red ret {rec['red_return']:.3f} "
                      f"blue L {rec['blue_L_sum']:.3f} effort {rec['effort']:.0f} ent {st['entropy']:.2f}", flush=True)
        return self.history

    def state(self):
        return {"pi": {k: v.clone() for k, v in self.pi.state_dict().items()},
                "vf": {k: v.clone() for k, v in self.vf.state_dict().items()}}
