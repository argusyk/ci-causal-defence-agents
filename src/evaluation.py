"""Paired evaluation of blue policies (common random numbers: same environment draw, RNG stream and episode
indices for every policy; the red and the alarm/telemetry noise consume fixed RNG draws per epoch)."""
from __future__ import annotations

import time

import numpy as np

from .agents import NumpyPolicy, build_red, get_env
from .baselines import NoDefence, Playbook
from .config import CHANNELS
from .env import run_episode


def make_policy(spec):
    """spec: ("np", Wb[, greedy]) | ("B0",) | ("B1",) | ("B2", n_harden, n_iso, m_quiet)."""
    if spec[0] == "np":
        return NumpyPolicy(spec[1], spec[2] if len(spec) > 2 else False)
    if spec[0] == "B2":
        return Playbook(n_harden=spec[1], n_iso=spec[2], m_quiet=spec[3])
    return NoDefence()


def eval_block(label, spec, cfg_dict, seed, red_spec, red_label, episodes, stream, extra=None):
    env = get_env(cfg_dict, seed, stream)
    out = []
    for ep in episodes:
        pol = make_policy(spec)
        t0 = time.perf_counter()
        o = run_episode(env, pol, ep, build_red(red_spec, env.cfg))
        row = {"variant": label, "seed": seed, "red": red_label, "episode": ep, "L_sum": o["L_sum"],
               "cost": o["cost"], "return_scalar": o["return_scalar"], "red_effort": o["red_effort"],
               "n_harden": int(o["n_actions"][1]), "n_isolate": int(o["n_actions"][2]),
               "n_restore": int(o["n_actions"][3]), "wall_s": time.perf_counter() - t0,
               "t_rec_max_s": float(np.nanmax(o["t_rec"])) if np.isfinite(o["t_rec"]).any() else np.nan,
               "n_not_recovered": int(np.isnan(o["t_rec"]).sum()), "obs_model": env.cfg.obs_model}
        for j, ch in enumerate(CHANNELS[:12]):
            row[f"L_{ch}"] = float(o["L"][j])
        if extra:
            row.update(extra)
        out.append(row)
    return out
