"""R12 (a): warm start from the observable rule (pre-registered in results/ROUNDS.md, block R12-PREREG).

Teacher = projection of B1-alarm onto the blue action set = the selected B2 playbook (harden a group when its
previous-epoch alarm is on and no hardening is active). Behaviour cloning of the actor (cross-entropy, label
smoothing 0.05, Adam 1e-3, 20 epochs, minibatch 512) and critic warm start (regression on discounted head returns,
50 epochs) on 160 teacher episodes per seed (stream "train", episodes 900000-900159), then PPO for N = 1600 episodes
exactly as in E4 (same hyper-parameters, training episodes and red sampler; no no-op bias).
Usage: r12_warmstart.py --bc-data 0 1 2 ; --train P-cm-M1 --seed 0 ; --evaluate 0 ; --aggregate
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

from src.agents import HP, BlueTrainer, build_red, disc_returns, get_env  # noqa: E402
from src.baselines import Playbook  # noqa: E402
from src.causal import e4_masks  # noqa: E402
from src.common import RES, code_hashes, env_info, save_json  # noqa: E402
from src.config import DEV_SEEDS, STREAMS, EnvConfig  # noqa: E402
from src.env import OBS_DIM  # noqa: E402
from src.evaluation import eval_block  # noqa: E402
from src.red import DEV_REDS  # noqa: E402

NJOBS = int(os.environ.get("D3_NJOBS", "2"))
BASES = ["P-scalar", "P-dec", "P-cm-M1", "P-cm-learned", "P-cm-oracle"]
N_BC_EP, BC_OFFSET = 160, 900_000
N_TRAIN = 1600
N_EVAL = 20
OUT = RES / "r12_runs"


def teacher_block(cfg_dict, seed, episodes, reds):
    env = get_env(cfg_dict, seed, STREAMS["train"])
    out = []
    for ep, red in zip(episodes, reds):
        pol = Playbook(n_harden=1, n_iso=99, m_quiet=99)
        o = env.reset(ep, build_red(red, env.cfg))
        pol.reset(env)
        O, A, R = [], [], []
        for _ in range(env.cfg.K):
            a = pol.act(o, env)
            O.append(o.copy())
            o, r, _, info = env.step(a)
            A.append(np.asarray(info["blue"], np.int64))
            R.append(r)
        out.append({"obs": np.array(O), "act": np.array(A), "rew": np.array(R), "red": red, "episode": ep})
    return out


def bc_data(seeds):
    cfg_dict = EnvConfig().to_dict()
    OUT.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        rng = np.random.default_rng([s, 79])
        reds = [DEV_REDS[int(rng.integers(len(DEV_REDS)))] for _ in range(N_BC_EP)]
        eps = list(range(BC_OFFSET, BC_OFFSET + N_BC_EP))
        blocks = np.array_split(np.arange(N_BC_EP), NJOBS * 4)
        res = Parallel(n_jobs=NJOBS, batch_size=1)(delayed(teacher_block)(cfg_dict, s, [eps[i] for i in b],
                                                                           [reds[i] for i in b]) for b in blocks)
        data = [d for r in res for d in r]
        R = np.stack([d["rew"] for d in data])
        np.savez_compressed(OUT / f"bc_data_seed{s}.npz", obs=np.stack([d["obs"] for d in data]).astype(np.float32),
                            act=np.stack([d["act"] for d in data]).astype(np.int8), rew=R,
                            red=np.array([d["red"] for d in data]))
        print(f"seed {s}: teacher return {(R.sum(axis=(1, 2))).mean():.3f}", flush=True)


def warm_start(tr, seed):
    import torch
    import torch.nn.functional as F
    z = np.load(OUT / f"bc_data_seed{seed}.npz")
    O = z["obs"].astype(np.float64)
    A = z["act"].astype(np.int64)
    R = z["rew"]
    E, K = A.shape[:2]
    X = torch.as_tensor(O.reshape(-1, OBS_DIM), dtype=torch.float32)
    Y = torch.as_tensor(A.reshape(-1, 3))
    rng = np.random.default_rng([seed, 80])
    opt = torch.optim.Adam(tr.pi.parameters(), lr=1e-3)
    n = X.shape[0]
    for _ in range(20):
        for mb in np.array_split(rng.permutation(n), max(1, n // 512)):
            mb = torch.as_tensor(mb)
            logits = tr.pi(X[mb]).reshape(-1, 4)
            loss = F.cross_entropy(logits, Y[mb].reshape(-1), label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        lg = tr.pi(X).reshape(-1, 3, 4)
        acc = (lg.argmax(-1) == Y).float().mean(0).numpy()
        p_teacher = torch.softmax(lg, -1).gather(-1, Y[..., None]).squeeze(-1).mean(0).numpy()
        hm = Y == 1                                        # teacher hardens (rare class): recall of the clone
        recall_h = float((lg.argmax(-1)[hm] == 1).float().mean()) if bool(hm.any()) else float("nan")
        p_h = float(torch.softmax(lg, -1)[..., 1][hm].mean()) if bool(hm.any()) else float("nan")
    # critic warm start on the variant's own heads
    if tr.kind == "tucker":
        raise ValueError("P-tucker is not part of R12 (a)")
    T = disc_returns(tr.head_rewards(R) * tr.hp["reward_scale"], tr.hp["gamma"]).reshape(-1, tr.n_v)
    T = torch.as_tensor(T, dtype=torch.float32)
    optv = torch.optim.Adam(tr.vf.parameters(), lr=1e-3)
    for _ in range(50):
        for mb in np.array_split(rng.permutation(n), max(1, n // 512)):
            mb = torch.as_tensor(mb)
            loss = ((tr.vf(X[mb]) - T[mb]) ** 2).mean()
            optv.zero_grad()
            loss.backward()
            optv.step()
    with torch.no_grad():
        r2 = 1 - float(((tr.vf(X) - T) ** 2).mean() / T.var(0).mean())
    return {"bc_accuracy_per_group": acc.tolist(), "bc_p_teacher_action": p_teacher.tolist(),
            "bc_harden_recall": recall_h, "bc_p_harden_when_teacher_hardens": p_h,
            "teacher_harden_share": float(hm.float().mean()), "critic_R2": r2,
            "n_states": int(n), "teacher_return": float(R.sum(axis=(1, 2)).mean())}


def train(base, seed):
    assert seed in DEV_SEEDS and base in BASES
    cfg = EnvConfig()
    name = f"{base}-ws"
    out = OUT / f"{name}_seed{seed}"
    tr = BlueTrainer(base, seed, cfg, mask=e4_masks(RES, seed).get(base), hp={"noop_bias": 0.0}, njobs=NJOBS,
                     outdir=out, stream=STREAMS["train"])
    t0 = time.perf_counter()
    ws = warm_start(tr, seed)
    t_ws = time.perf_counter() - t0
    tr.save("bc")
    print(f"[{name} s{seed}] warm start: acc {np.round(ws['bc_accuracy_per_group'], 3)} harden recall "
          f"{ws['bc_harden_recall']:.3f} critic R2 {ws['critic_R2']:.3f}", flush=True)
    with Parallel(n_jobs=NJOBS) as par:
        tr.train(N_TRAIN, lambda rng: DEV_REDS[int(rng.integers(len(DEV_REDS)))], par, ckpt_at={800},
                 label="r12 ws ")
    wall = time.perf_counter() - t0
    tr.save("final")
    tr.save_history()
    tr.save_last_data()
    h = pd.DataFrame(tr.history)
    save_json({"variant": name, "base": base, "seed": seed, "episodes": tr.episodes_done, "wall_s": wall,
               "t_warm_start_s": t_ws, "warm_start": ws, "hp": tr.hp,
               "mask": None if tr.mask is None else tr.mask.astype(int), "t_sim_s": float(h.t_sim_s.sum()),
               "t_update_s": float(h.t_update_s.sum()), "code_sha256": code_hashes(), "env": env_info()},
              f"r12_runs/{name}_seed{seed}/meta.json")
    print(f"done {name} seed {seed}: {wall:.0f} s", flush=True)


def evaluate(seeds):
    from e4_learning import load_policy
    cfg_dict = EnvConfig().to_dict()
    for s in seeds:
        jobs = []
        specs = [(f"{b}-ws", OUT / f"{b}-ws_seed{s}" / "model_final.pt") for b in BASES]
        specs.append(("BC-only", OUT / f"P-cm-M1-ws_seed{s}" / "model_bc.pt"))
        for lab, p in specs:
            Wb, _ = load_policy(p)
            for red in DEV_REDS:
                jobs.append(delayed(eval_block)(lab, ("np", Wb), cfg_dict, s, red, red, list(range(N_EVAL)),
                                                STREAMS["eval"]))
        res = Parallel(n_jobs=NJOBS, batch_size=1)(jobs)
        pd.DataFrame([r for b in res for r in b]).to_csv(RES / f"r12_eval_episodes_seed{s}.csv", index=False)


def aggregate():
    ev = pd.concat([pd.read_csv(RES / f"r12_eval_episodes_seed{s}.csv") for s in DEV_SEEDS], ignore_index=True)
    base = pd.read_csv(RES / "e4_eval_with_baselines.csv")
    allv = pd.concat([base, ev[base.columns.intersection(ev.columns)]], ignore_index=True)
    allv.to_csv(RES / "r12_eval_with_e4.csv", index=False)
    ps = allv.groupby(["variant", "seed"]).agg(ret=("return_scalar", "mean"), L=("L_sum", "mean"),
                                               cost=("cost", "mean")).reset_index()
    piv = ps.pivot(index="seed", columns="variant", values="ret")
    order = ["B1-alarm", "B2", "BC-only"] + [x for b in BASES for x in (b, f"{b}-ws")] + ["P-tucker"]
    summ = ps.groupby("variant").agg(ret_mean=("ret", "mean"), ret_min=("ret", "min"), ret_max=("ret", "max"),
                                     L=("L", "mean"), cost=("cost", "mean")).reindex(order).dropna(how="all")
    thr = float(piv["B1-alarm"].mean()) - 0.02
    d_ws = piv["P-cm-M1-ws"] - piv["P-cm-M1"]
    rule1 = bool(piv["P-cm-M1-ws"].mean() >= thr)
    rule2 = bool((d_ws >= 0.05).all())
    contrasts = {f"P-cm-M1-ws - {r}": {"mean": float((piv["P-cm-M1-ws"] - piv[r]).mean()),
                                       "per_seed": (piv["P-cm-M1-ws"] - piv[r]).tolist(),
                                       "k_better": int(((piv["P-cm-M1-ws"] - piv[r]) > 0).sum())}
                 for r in ("P-scalar-ws", "P-dec-ws")}
    ws_vs_orig = {b: {"mean": float((piv[f"{b}-ws"] - piv[b]).mean()), "per_seed": (piv[f"{b}-ws"] - piv[b]).tolist(),
                      "k_better": int(((piv[f"{b}-ws"] - piv[b]) > 0).sum())} for b in BASES}
    curves = []
    for b in BASES:
        for s in DEV_SEEDS:
            f = OUT / f"{b}-ws_seed{s}" / "history.csv"
            if f.exists():
                curves.append(pd.read_csv(f).assign(variant=f"{b}-ws", seed=s))
    pd.concat(curves, ignore_index=True).to_csv(RES / "r12_learning_curves.csv", index=False)
    metas = {f"{b}-ws_seed{s}": json.loads((OUT / f"{b}-ws_seed{s}" / "meta.json").read_text(encoding="utf-8"))
             for b in BASES for s in DEV_SEEDS if (OUT / f"{b}-ws_seed{s}" / "meta.json").exists()}
    out = {"summary": summ.reset_index().to_dict(orient="records"), "per_seed": ps.to_dict(orient="records"),
           "adoption": {"threshold_B1_alarm_minus_0.02": thr, "P-cm-M1-ws_mean": float(piv["P-cm-M1-ws"].mean()),
                        "rule1_reach_B1_alarm": rule1, "P-cm-M1-ws_minus_P-cm-M1_per_seed": d_ws.tolist(),
                        "rule2_plus_0.05_3of3": rule2, "ws_primary": rule1 or rule2},
           "secondary_contrast": contrasts, "ws_minus_original": ws_vs_orig,
           "warm_start": {k: m["warm_start"] for k, m in metas.items()},
           "wall_s": {k: m["wall_s"] for k, m in metas.items()}, "env": env_info(), "code_sha256": code_hashes()}
    save_json(out, "r12_warmstart.json")
    print(summ.round(3).to_string())
    print(json.dumps(out["adoption"], indent=1))
    print(json.dumps(contrasts, indent=1))
    print(json.dumps(ws_vs_orig, indent=1))
    from r12_figures import warmstart_figures
    warmstart_figures()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bc-data", type=int, nargs="*")
    ap.add_argument("--train")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--evaluate", type=int, nargs="*")
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.bc_data:
        bc_data(a.bc_data)
    if a.train:
        train(a.train, a.seed)
    if a.evaluate:
        evaluate(a.evaluate)
    if a.aggregate:
        aggregate()
