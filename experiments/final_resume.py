"""Interruption safety for the final run (orchestration only; the FROZEN experiment code is not modified).

Installed by final_run.py for every task when D3_RESUME=1 (set by final_scheduler.py). Two mechanisms, both exact: a resumed task
produces the same numbers as an uninterrupted one (verified by final_resume_check.py on the smoke pipeline).

1. Trainer checkpoints. BlueTrainer.train / RedTrainer.train (src/agents.py) are wrapped: the wrapper runs the
   original method one PPO batch at a time (identical to one call for the whole length: the method loops
   `while episodes_done < target`, with all state in the object) and every D3_CKPT_EVERY_S seconds (default 240)
   saves the full trainer state (policy and value networks, both Adam optimisers, the trainer's numpy Generator,
   episodes_done, iteration counter, history, Tucker basis, last batches; torch / numpy global RNG states) to
   results/final/_resume/<task>/call<k>_part.pt, and after the call to call<k>_done.pt (k = order of the train
   call in the task). On a rerun of the task a finished call is restored instead of re-trained; an unfinished one
   is restored and continued.
2. Job cache. joblib.Parallel.__call__ is wrapped: every job (evaluation block, E3 rollout / oracle block,
   attribution block ...) is stored in results/final/_resume/<task>/jobs/<hash>.pkl as soon as it finishes; the
   hash covers the function name and all its arguments (joblib.hash). A rerun takes finished jobs from the cache.
   Training roll-outs (rollout_blue / rollout_red) are not cached: they are covered by mechanism 1.
All files are written atomically (temporary file + os.replace). After a task finishes, its _resume folder is
removed; every restore is logged to results/final/resume_events.jsonl. Timing fields measured inside a resumed task
(wall_s and similar) cover only the last segment; the per-iteration times in the restored training histories are
the original ones.
Fault injection for the check only: D3_FAIL_AFTER_CKPT=n / D3_FAIL_AFTER_JOBS=n end the process hard (os._exit)
after the n-th checkpoint / cached job.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import joblib
import numpy as np

EVERY_S = float(os.environ.get("D3_CKPT_EVERY_S", "240"))
FAIL_CKPT = int(os.environ.get("D3_FAIL_AFTER_CKPT", "0"))
FAIL_JOBS = int(os.environ.get("D3_FAIL_AFTER_JOBS", "0"))
NO_CACHE = {"rollout_blue", "rollout_red"}
STATIC = {"pi", "vf", "opt_pi", "opt_v", "rng", "cfg", "cfg_dict", "hp", "mask", "w", "outdir", "njobs", "stream",
          "ep_offset", "variant", "seed", "kind", "n_v"}
_S = {"dir": None, "events": None, "task": None, "call": 0, "ckpts": 0, "jobs": 0}


def _event(**kw):
    with open(_S["events"], "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "task": _S["task"], **kw}) + "\n")


def _atomic(path: Path, write):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    write(tmp)
    os.replace(tmp, path)


def _ident(tr):
    return {"cls": type(tr).__name__, "seed": tr.seed, "stream": tr.stream, "ep_offset": tr.ep_offset,
            "variant": getattr(tr, "variant", None)}


def _save(tr, path, meta):
    import torch
    st = {"ident": _ident(tr), "meta": meta, "pi": tr.pi.state_dict(), "vf": tr.vf.state_dict(),
          "opt_pi": tr.opt_pi.state_dict(), "opt_v": tr.opt_v.state_dict(), "rng": tr.rng.bit_generator.state,
          "attrs": {k: v for k, v in tr.__dict__.items() if k not in STATIC},
          "torch_rng": torch.get_rng_state(), "np_rng": np.random.get_state()}
    _atomic(path, lambda p: torch.save(st, p))


def _restore(tr, path, meta):
    import torch
    st = torch.load(path, weights_only=False)
    if st["ident"] != _ident(tr) or {k: st["meta"][k] for k in ("n", "start")} != {k: meta[k] for k in ("n", "start")}:
        raise RuntimeError(f"checkpoint {path} does not match this train call: {st['ident']} {st['meta']} vs "
                           f"{_ident(tr)} {meta}")
    tr.pi.load_state_dict(st["pi"])
    tr.vf.load_state_dict(st["vf"])
    tr.opt_pi.load_state_dict(st["opt_pi"])
    tr.opt_v.load_state_dict(st["opt_v"])
    tr.rng.bit_generator.state = st["rng"]
    for k, v in st["attrs"].items():
        setattr(tr, k, v)
    torch.set_rng_state(st["torch_rng"])
    np.random.set_state(st["np_rng"])
    return st["meta"]


def _wrap_train(orig):
    def train(self, n_episodes, *args, **kw):
        k = _S["call"]
        _S["call"] += 1
        meta = {"call": k, "n": int(n_episodes), "start": int(self.episodes_done)}
        target = self.episodes_done + n_episodes
        done, part = _S["dir"] / f"call{k:03d}_done.pt", _S["dir"] / f"call{k:03d}_part.pt"
        if done.exists():
            _restore(self, done, meta)
            _event(event="restored_finished_train_call", call=k, cls=type(self).__name__, episodes=self.episodes_done)
            return self.history
        if part.exists():
            _restore(self, part, meta)
            _event(event="resumed_train_call", call=k, cls=type(self).__name__, episodes=self.episodes_done,
                   target=int(target))
        B = self.hp["batch_episodes"]
        last = time.time()
        while self.episodes_done < target:
            rem = target - self.episodes_done
            orig(self, B if rem > B else rem, *args, **kw)
            if self.episodes_done < target and time.time() - last >= EVERY_S:
                _save(self, part, meta)
                last = time.time()
                _S["ckpts"] += 1
                if FAIL_CKPT and _S["ckpts"] >= FAIL_CKPT:
                    os._exit(91)
        _save(self, done, meta)
        part.unlink(missing_ok=True)
        _S["ckpts"] += 1
        if FAIL_CKPT and _S["ckpts"] >= FAIL_CKPT:
            os._exit(91)
        return self.history
    train._d3_resume = True
    return train


def _indexed(i, f, a, k):
    return i, f(*a, **k)


def _fname(f):
    return f"{getattr(f, '__module__', '?')}.{getattr(f, '__qualname__', getattr(f, '__name__', repr(f)))}"


def _wrap_parallel(orig):
    def call(self, iterable):
        jobs = list(iterable)
        names = [_fname(j[0]) for j in jobs]
        if not jobs or any(n.rsplit(".", 1)[-1] in NO_CACHE for n in names):
            return orig(self, jobs)
        jd = _S["dir"] / "jobs"
        jd.mkdir(exist_ok=True)
        keys = [joblib.hash((n, j[1], j[2])) for n, j in zip(names, jobs)]
        out, todo = [None] * len(jobs), []
        for i, key in enumerate(keys):
            p = jd / f"{key}.pkl"
            if p.exists():
                out[i] = joblib.load(p)
            else:
                todo.append(i)
        if len(todo) < len(jobs):
            _event(event="jobs_from_cache", n_cached=len(jobs) - len(todo), n_total=len(jobs), function=names[0])
        if todo:
            inner = joblib.Parallel(n_jobs=self.n_jobs, batch_size=1, return_as="generator_unordered")
            gen = orig(inner, [joblib.delayed(_indexed)(i, *jobs[i]) for i in todo])   # orig: no re-entry
            for i, r in gen:
                _atomic(jd / f"{keys[i]}.pkl", lambda p, r=r: joblib.dump(r, p))
                out[i] = r
                _S["jobs"] += 1
                if FAIL_JOBS and _S["jobs"] >= FAIL_JOBS:
                    os._exit(92)
        return out
    call._d3_resume = True
    return call


def install(final_dir: Path, task: str):
    """Enable both mechanisms for this process; the task key names the checkpoint folder."""
    from src import agents
    _S.update(dir=final_dir / "_resume" / task, events=final_dir / "resume_events.jsonl", task=task)
    _S["dir"].mkdir(parents=True, exist_ok=True)
    for cls in (agents.BlueTrainer, agents.RedTrainer):
        if not getattr(cls.train, "_d3_resume", False):
            cls.train = _wrap_train(cls.train)
    if not getattr(joblib.Parallel.__call__, "_d3_resume", False):
        joblib.Parallel.__call__ = _wrap_parallel(joblib.Parallel.__call__)


def finish():
    """The task completed: its checkpoints are no longer needed."""
    if _S["dir"] is not None and _S["dir"].exists():
        shutil.rmtree(_S["dir"], ignore_errors=True)
