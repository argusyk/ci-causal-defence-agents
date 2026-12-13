"""E1 Verification of the D3 environment (timings are in e1_throughput.py, exclusive mode).

 1. D1 integrity: sha256 of every D1 source/experiment file equals the baseline recorded before any D3 run.
 2. Fast RHS (D3 re-implementation of D1 Model.f, used for speed) vs D1 Model.f on 500 random states/inputs.
 3. Augmented analytic Jacobian (D1 jac + D3 control terms + quadratures) vs central finite differences.
 4. Reproduction of D1 E3: no-op blue + scripted S3 (t0 = 600 s, 1800 s, ramp 60 s), p0 in {0.5, 0.7, 0.9},
    adaptive defence off/on, 6 h horizon; environment (restart every Delta) vs (a) a fresh D1 run (D1 Model + D1
    SDIRK4, rtol 1e-6) and (b) the trajectories saved by D1 (results/e3_traj.npz, float32, 30 s grid);
    max |Delta s| and |Delta c| on the 30 s grid, L vs D1 e3_tensors.csv. Environment at rtol 1e-6 (D1 E3
    setting) and at the training tolerance 1e-4.
 5. Restart exactness: checkpoints at k = 1, 15, 30, 45, 59 restored in a fresh environment in another process ->
    max |Delta| of all later epoch-end states, rewards, observations (expected 0, bit-identical), and the
    restarted run vs an uninterrupted integration over the whole horizon (one DIRK call, inputs switched at the
    boundaries) at rtol 1e-4 and 1e-6.
 6. rtol sensitivity: 18 episodes (dev seeds 0-2 x reds S3/random/switcher x blue random/playbook) at rtol
    1e-3 and 1e-4 vs 1e-6: max |Delta s| at epoch ends, |Delta L|, |Delta reward|, action divergence.
Outputs: results/e1_verification.json, results/e1_reproduction.csv, results/e1_rtol.csv,
figures/e1_reproduction_{en,uk}.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import limit_threads  # noqa: E402

limit_threads(1)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from src.baselines import NoDefence, Playbook, RandomBlue  # noqa: E402
from src.common import RES, env_info, save_json, code_hashes  # noqa: E402
from src.config import EnvConfig  # noqa: E402
import src.d1bridge as B  # noqa: E402  (module reference: loky workers must import the bridge first)
from src.d1bridge import D1_ROOT, d1_hashes  # noqa: E402
from src.env import DefenceEnv, run_episode  # noqa: E402
from src.red import make_red  # noqa: E402

NJOBS = 2
T6 = 6 * 3600.0
T30 = np.arange(0.0, T6 + 1e-9, 30.0)


# ---------------------------------------------------------------------------------------------- 1-3
def check_d1_integrity():
    base = json.loads((RES / "d1_hashes_baseline.json").read_text(encoding="utf-8"))
    now = d1_hashes()
    diff = [k for k in set(base["sha256"]) | set(now) if base["sha256"].get(k) != now.get(k)]
    return {"baseline_recorded": base["recorded"], "n_files": len(now), "changed_files": diff,
            "identical": len(diff) == 0}


def check_fast_f(n=500):
    rng = np.random.default_rng(101)
    worst = {}
    for adaptive in (False, True):
        env = DefenceEnv(EnvConfig(adaptive=adaptive), seed=0)
        m = env.model
        w = 0.0
        for _ in range(n):
            m.set_epoch_inputs(1200.0, rng.random(m.na), rng.random(m.na), rng.random(), rng.random(),
                               rng.random(3) < 0.5, rng.random(3) < 0.4, rng.random(3) < 0.5, rng.random(3) < 0.4)
            X = np.r_[env.x_eq, np.zeros(13)]
            X[:m.oc] += 0.05 * rng.standard_normal(m.oc)
            X[m.oc:m.os] = rng.random(2 * m.na)
            X[m.os:m.n] = rng.uniform(0.2, 1.0, 12)
            t = 1200.0 + rng.uniform(0, 120)
            m.use_fast = True
            a = m.f_aug(t, X)
            m.use_fast = False
            b = m.f_aug(t, X)
            m.use_fast = True
            w = max(w, float(np.max(np.abs(a - b)) / np.max(np.abs(b))))
        worst[f"adaptive={adaptive}"] = w
    return {"n_states": n, "max_rel_diff_inf_norm": worst}


def check_jacobian(n=10):
    rng = np.random.default_rng(102)
    out = []
    for adaptive in (False, True):
        env = DefenceEnv(EnvConfig(adaptive=adaptive), seed=0)
        m = env.model
        for _ in range(n):
            m.set_epoch_inputs(1200.0, rng.random(m.na), rng.random(m.na), rng.random(), rng.random(),
                               rng.random(3) < 0.5, rng.random(3) < 0.4, rng.random(3) < 0.5, rng.random(3) < 0.4)
            X = np.r_[env.x_eq, rng.random(13)]
            X[:m.oc] += 0.02 * rng.standard_normal(m.oc)
            X[m.oc:m.os] = rng.random(2 * m.na)
            X[m.os:m.n] = rng.uniform(0.2, 1.0, 12)
            t = 1200.0 + rng.uniform(0, 120)
            Ja = m.jac_aug(t, X).toarray()
            Jf = m.jac_aug_fd(t, X)
            big = np.abs(Jf) > 1e-6 * np.abs(Jf).max()
            out.append({"adaptive": adaptive,
                        "rel_frobenius": float(np.linalg.norm(Ja - Jf) / np.linalg.norm(Jf)),
                        "max_rel_entry_large": float(np.max(np.abs(Ja - Jf)[big] / np.abs(Jf)[big])),
                        "missing_entries": int(((Ja == 0) & big).sum())})
    df = pd.DataFrame(out)
    return {"n_states": len(out), "max_rel_frobenius": float(df.rel_frobenius.max()),
            "max_rel_entry_large": float(df.max_rel_entry_large.max()),
            "missing_entries": int(df.missing_entries.sum())}


# ---------------------------------------------------------------------------------------------- 4
def env_s3(p0, adaptive, rtol, atol_factor, Delta=120.0):
    cfg = EnvConfig(Delta=Delta, T_ep=T6, rtol=rtol, atol_factor=atol_factor, p0_fixed=p0, adaptive=adaptive,
                    obs_model="none")
    env = DefenceEnv(cfg, seed=0, red=make_red("S3"))
    env.reset(0)
    m = env.model
    S_ = np.zeros((len(T30), 12))
    C_ = np.zeros((len(T30), m.na))
    S_[0] = env.x_eq[m.os:m.n]
    C_[0] = env.x_eq[m.oc:m.oal]
    Lq = np.zeros(12)
    steps = 0
    t0 = time.perf_counter()
    for k in range(cfg.K):
        _, r, _, info = env.step(np.zeros(3, np.int64))
        Lq -= r[:12]
        steps += info["steps"]
        tk = k * Delta
        sel = np.nonzero((T30 > tk + 1e-9) & (T30 <= tk + Delta + 1e-9))[0]
        Y = env.last_solution.sol(T30[sel])
        S_[sel] = Y[:, m.os:m.n]
        C_[sel] = Y[:, m.oc:m.oal]
    return {"S": S_, "C": C_, "L": Lq, "steps": steps, "wall": time.perf_counter() - t0}


def d1_s3(p0, adaptive):
    m, x0 = B.d1scen.make_case39_model("S3", p0=p0, adaptive=adaptive)
    t0 = time.perf_counter()
    r = B.d1solvers.DIRK(B.d1solvers.sdirk4_hw(), m.f, m.jac, rtol=1e-6, atol=1e-9,
                         tstops=B.d1scen.breakpoints(m.scen)).solve(0.0, x0, T6)
    Y = r.sol(T30)
    return {"S": Y[:, m.os:], "C": Y[:, m.oc:m.oal], "steps": r.stats["steps"], "wall": time.perf_counter() - t0}


def reproduction():
    cases = [(p0, ad) for p0 in (0.5, 0.7, 0.9) for ad in (False, True)]
    jobs = [delayed(d1_s3)(p0, ad) for p0, ad in cases]
    jobs += [delayed(env_s3)(p0, ad, 1e-6, 1e-3) for p0, ad in cases]
    jobs += [delayed(env_s3)(p0, ad, 1e-4, 0.1) for p0, ad in cases]
    res = Parallel(n_jobs=NJOBS)(jobs)
    d1r, e6, e4 = res[:6], res[6:12], res[12:]
    saved = np.load(D1_ROOT / "results" / "e3_traj.npz")
    tens = pd.read_csv(D1_ROOT / "results" / "e3_tensors.csv")
    assert np.allclose(saved["t"], T30)
    rows = []
    for (p0, ad), a, b6, b4 in zip(cases, d1r, e6, e4):
        key = f"S3_p{p0}_ad{int(ad)}"
        Ssaved = saved[f"{key}__S"].astype(float)
        sel = tens[(tens.scenario == "S3") & (np.isclose(tens.p0, p0)) & (tens.adaptive == ad)]
        Ld1 = np.array([float(sel[(sel.criterion == c) & (sel.subsystem == s_)].L.iloc[0])
                        for c in ("F", "D", "Rc") for s_ in ("G", "T", "C", "W")])
        for tag, b in (("rtol1e-6", b6), ("rtol1e-4", b4)):
            rows.append({"p0": p0, "adaptive": ad, "env_tol": tag,
                         "max_abs_ds_vs_d1_fresh": float(np.abs(b["S"] - a["S"]).max()),
                         "max_abs_dc_vs_d1_fresh": float(np.abs(b["C"] - a["C"]).max()),
                         "max_abs_ds_vs_d1_saved_float32": float(np.abs(b["S"] - Ssaved).max()),
                         "max_abs_dL_vs_d1_e3_tensors": float(np.abs(b["L"] - Ld1).max()),
                         "L_mean_env": float(b["L"].mean()), "L_mean_d1_e3": float(Ld1.mean()),
                         "env_steps": b["steps"], "env_wall_s": b["wall"], "d1_steps": a["steps"],
                         "d1_wall_s": a["wall"]})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "e1_reproduction.csv", index=False)
    i07 = cases.index((0.7, False))
    np.savez_compressed(RES / "e1_reproduction_traj.npz", t=T30, S_d1=d1r[i07]["S"], S_env6=e6[i07]["S"],
                        S_env4=e4[i07]["S"])
    return df


# ---------------------------------------------------------------------------------------------- 5
def _ep_states(cfg, seed, episode, red, policy_cls, ckpt_ks=()):
    env = DefenceEnv(cfg, seed=seed, red=make_red(red))
    pol = policy_cls()
    obs = env.reset(episode)
    pol.reset(env)
    Xs, Rs, Os, inputs, cps = [], [], [], [], {}
    for k in range(cfg.K):
        if k in ckpt_ks:
            cps[k] = env.get_state()
        a = pol.act(obs, env)
        obs, r, done, info = env.step(a)
        Xs.append(env.st["X"].copy()); Rs.append(r); Os.append(obs); inputs.append(info["inputs"])
    return {"X": np.array(Xs), "R": np.array(Rs), "O": np.array(Os), "inputs": inputs, "cps": cps,
            "x0": env.x_eq.copy()}


def _resume(cfg, seed, red, cp):
    env = DefenceEnv(cfg, seed=seed, red=make_red(red))
    env.set_state(cp)
    pol = RandomBlue()
    obs = env.obs()
    Xs, Rs, Os = [], [], []
    while not env.st["done"]:
        a = pol.act(obs, env)
        obs, r, done, info = env.step(a)
        Xs.append(env.st["X"].copy()); Rs.append(r); Os.append(obs)
    return {"X": np.array(Xs), "R": np.array(Rs), "O": np.array(Os)}


def _uninterrupted(cfg, seed, inputs, x0):
    env = DefenceEnv(cfg, seed=seed)
    m = env.model
    D, K = cfg.Delta, cfg.K
    cur = [-1]

    def setk(t):
        k = min(K - 1, max(0, int(np.ceil(t / D - 1e-9)) - 1))
        if k != cur[0]:
            m.set_epoch_inputs(*inputs[k])
            cur[0] = k

    def f(t, X):
        setk(t)
        return m.f_aug(t, X)

    def jac(t, X):
        setk(t)
        return m.jac_aug(t, X)

    stops = sorted([k * D for k in range(1, K)] + [k * D + cfg.ramp for k in range(K)])
    X0 = np.r_[x0, np.zeros(m.NQ)]
    r = B.d1solvers.DIRK(B.d1solvers.sdirk4_hw(), f, jac, rtol=cfg.rtol, atol=cfg.atol, tstops=stops).solve(0.0, X0, K * D)
    ends = np.array([np.argmin(np.abs(r.ts - (k + 1) * D)) for k in range(K)])
    assert np.allclose(r.ts[ends], (np.arange(K) + 1) * D)
    return r.ys[ends][:, :m.n], r.stats["steps"]


def restart_checks():
    ks = (1, 15, 30, 45, 59)
    cases = [(s, e) for s in (0, 1, 2) for e in (0, 1)]
    out = {"checkpoint_epochs": list(ks), "episodes": [], "uninterrupted": []}
    for rtol, af in ((1e-4, 0.1), (1e-6, 1e-3)):
        cfg = EnvConfig(rtol=rtol, atol_factor=af)
        base = Parallel(n_jobs=NJOBS)(delayed(_ep_states)(cfg, s, e, "random", RandomBlue, ks) for s, e in cases)
        if rtol == 1e-4:
            jobs, meta = [], []
            for (s, e), b in zip(cases, base):
                for k in ks:
                    jobs.append(delayed(_resume)(cfg, s, "random", b["cps"][k]))
                    meta.append((s, e, k))
            res = Parallel(n_jobs=NJOBS)(jobs)
            for (s, e, k), r in zip(meta, res):
                b = [bb for (ss, ee), bb in zip(cases, base) if ss == s and ee == e][0]
                out["episodes"].append({"seed": s, "episode": e, "k": k,
                                        "max_abs_dX": float(np.abs(r["X"] - b["X"][k:]).max()),
                                        "max_abs_dR": float(np.abs(r["R"] - b["R"][k:]).max()),
                                        "max_abs_dObs": float(np.abs(r["O"] - b["O"][k:]).max())})
        un = Parallel(n_jobs=NJOBS)(delayed(_uninterrupted)(cfg, s, b["inputs"], b["x0"])
                                    for (s, e), b in zip(cases, base))
        for (s, e), b, (Xu, steps) in zip(cases, base, un):
            m = DefenceEnv(cfg, seed=s).model
            out["uninterrupted"].append({"rtol": rtol, "seed": s, "episode": e,
                                         "max_abs_ds": float(np.abs(Xu[:, m.os:m.n] - b["X"][:, m.os:m.n]).max()),
                                         "max_abs_dc": float(np.abs(Xu[:, m.oc:m.oal] - b["X"][:, m.oc:m.oal]).max()),
                                         "steps_uninterrupted": steps})
    ep = pd.DataFrame(out["episodes"])
    un = pd.DataFrame(out["uninterrupted"])
    out["summary"] = {"checkpoint_restore_max_abs_dX": float(ep.max_abs_dX.max()),
                      "checkpoint_restore_max_abs_dR": float(ep.max_abs_dR.max()),
                      "checkpoint_restore_max_abs_dObs": float(ep.max_abs_dObs.max()),
                      "uninterrupted_max_abs_ds": {str(r): float(un[un.rtol == r].max_abs_ds.max()) for r in (1e-4, 1e-6)},
                      "uninterrupted_max_abs_dc": {str(r): float(un[un.rtol == r].max_abs_dc.max()) for r in (1e-4, 1e-6)}}
    return out


# ---------------------------------------------------------------------------------------------- 6
def _rtol_ep(seed, red, pol, rtol, af):
    cfg = EnvConfig(rtol=rtol, atol_factor=af)
    env = DefenceEnv(cfg, seed=seed)
    P = {"random": RandomBlue, "playbook": Playbook}[pol]
    t0 = time.perf_counter()
    o = run_episode(env, P(), 0, make_red(red), keep_trace=True)
    return {"s_end": np.array([t["s_end"] for t in o["trace"]]), "R": o["R"], "L": o["L"], "acts": o["acts"],
            "wall": time.perf_counter() - t0, "steps": int(sum(t["steps"] for t in o["trace"]))}


def rtol_checks():
    cases = [(s, red, pol) for s in (0, 1, 2) for red in ("S3", "random", "switcher") for pol in ("random", "playbook")]
    tols = [(1e-6, 1e-3), (1e-4, 0.1), (1e-3, 0.1)]
    jobs = [delayed(_rtol_ep)(s, red, pol, rt, af) for (s, red, pol) in cases for rt, af in tols]
    res = Parallel(n_jobs=NJOBS)(jobs)
    rows = []
    for i, (s, red, pol) in enumerate(cases):
        ref = res[3 * i]
        for j, (rt, af) in enumerate(tols):
            o = res[3 * i + j]
            same = np.array_equal(o["acts"], ref["acts"])
            rows.append({"seed": s, "red": red, "blue": pol, "rtol": rt, "atol": rt * af,
                         "actions_identical_to_ref": same,
                         "max_abs_ds_epoch_end": float(np.abs(o["s_end"] - ref["s_end"]).max()),
                         "max_abs_dL": float(np.abs(o["L"] - ref["L"]).max()),
                         "abs_dL_sum": float(abs(o["L"].sum() - ref["L"].sum())),
                         "max_abs_dreward": float(np.abs(o["R"] - ref["R"]).max()),
                         "wall_s": o["wall"], "steps": o["steps"]})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "e1_rtol.csv", index=False)
    summ = {}
    for rt in (1e-4, 1e-3):
        d = df[df.rtol == rt]
        dd = d[d.actions_identical_to_ref]
        summ[str(rt)] = {"n": len(d), "n_actions_identical": int(d.actions_identical_to_ref.sum()),
                         "max_abs_ds_epoch_end(identical actions)": float(dd.max_abs_ds_epoch_end.max()),
                         "max_abs_dL(identical actions)": float(dd.max_abs_dL.max()),
                         "max_abs_dreward(identical actions)": float(dd.max_abs_dreward.max()),
                         "mean_wall_s": float(d.wall_s.mean()), "mean_steps": float(d.steps.mean())}
    d = df[df.rtol == 1e-6]
    summ["1e-06"] = {"mean_wall_s": float(d.wall_s.mean()), "mean_steps": float(d.steps.mean())}
    return summ


# ---------------------------------------------------------------------------------------------- main
if __name__ == "__main__":
    t_start = time.perf_counter()
    out = {"env": env_info(), "code_sha256": code_hashes()}
    out["d1_integrity_before"] = check_d1_integrity()
    print("D1 integrity", out["d1_integrity_before"]["identical"], flush=True)
    out["fast_rhs"] = check_fast_f()
    print("fast f", out["fast_rhs"], flush=True)
    out["jacobian"] = check_jacobian()
    print("jac", out["jacobian"], flush=True)
    rep = reproduction()
    out["reproduction_D1_E3_S3"] = rep.to_dict(orient="records")
    out["reproduction_summary"] = {
        tag: {"max_abs_ds_vs_d1_fresh": float(rep[rep.env_tol == tag].max_abs_ds_vs_d1_fresh.max()),
              "max_abs_ds_vs_d1_saved": float(rep[rep.env_tol == tag].max_abs_ds_vs_d1_saved_float32.max()),
              "max_abs_dc_vs_d1_fresh": float(rep[rep.env_tol == tag].max_abs_dc_vs_d1_fresh.max()),
              "max_abs_dL_vs_d1_e3": float(rep[rep.env_tol == tag].max_abs_dL_vs_d1_e3_tensors.max())}
        for tag in ("rtol1e-6", "rtol1e-4")}
    print(rep.to_string(), flush=True)
    out["restart"] = restart_checks()
    print("restart", out["restart"]["summary"], flush=True)
    out["rtol_sensitivity"] = rtol_checks()
    print("rtol", json.dumps(out["rtol_sensitivity"], indent=1), flush=True)
    out["d1_integrity_after"] = check_d1_integrity()
    out["wall_s"] = time.perf_counter() - t_start
    save_json(out, "e1_verification.json")
    from e1_figures import fig_reproduction  # noqa: E402
    fig_reproduction()
    print(f"E1 verification done in {out['wall_s']:.0f} s")
