"""Cooperative CPU guard for experiment jobs launched by concurrent agents on one 6-core machine.

Two agents (D1 and D2) run experiments at the same time. Timing results (wall time, speedup,
latency) are only meaningful when nothing else heavy runs. This wrapper makes heavy jobs
register in research/.locks/ and makes timing-critical jobs run alone.

Usage (always from the research/ folder, with the project interpreter):
    .venv/Scripts/python.exe common/cpu_guard.py --mode shared    --tag d2_train -- .venv/Scripts/python.exe D2_ot_detector/experiments/e1.py
    .venv/Scripts/python.exe common/cpu_guard.py --mode exclusive --tag d1_e4    -- .venv/Scripts/python.exe D1_digital_twin/experiments/e4.py

Modes
  shared    : heavy but not timing-critical. Waits while a live EXCLUSIVE job is registered.
              Several shared jobs may run together (keep each to <= 3 threads).
  exclusive : timing-critical. Waits until NO other live job (shared or exclusive) is registered,
              then runs alone. While an exclusive job is WAITING it registers a pending entry
              (.locks/pend_<pid>.json) and no new shared job starts (writer preference, avoids
              starvation); running shared jobs are not interrupted.
Status:
    .venv/Scripts/python.exe common/cpu_guard.py --status

Notes
  * Registration entries of dead processes are cleaned automatically (psutil.pid_exists).
  * A job waiting more than --max-wait seconds (default 3 h) gives up with exit code 75.
  * The wrapper records machine load (cpu %) at start/end into the registry log
    research/.locks/history.jsonl so results can report the conditions they ran under.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
LOCKDIR = ROOT / ".locks"
LOCKDIR.mkdir(exist_ok=True)
MUTEX = LOCKDIR / "mutex"
HISTORY = LOCKDIR / "history.jsonl"


def _acquire_mutex(timeout: float = 60.0) -> int:
    t0 = time.time()
    while True:
        try:
            return os.open(MUTEX, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            # stale mutex (older than 120 s) is removed
            try:
                if time.time() - MUTEX.stat().st_mtime > 120:
                    MUTEX.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            if time.time() - t0 > timeout:
                raise TimeoutError("could not acquire guard mutex")
            time.sleep(0.2)


def _release_mutex(fd: int) -> None:
    os.close(fd)
    MUTEX.unlink(missing_ok=True)


def _live_entries() -> list[dict]:
    entries = []
    for f in LOCKDIR.glob("job_*.json"):
        try:
            e = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            f.unlink(missing_ok=True)
            continue
        if psutil.pid_exists(e.get("pid", -1)):
            e["_file"] = str(f)
            entries.append(e)
        else:
            f.unlink(missing_ok=True)
    return entries


def _live_pending(exclude_pid: int | None = None) -> list[dict]:
    out = []
    for f in LOCKDIR.glob("pend_*.json"):
        try:
            e = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            f.unlink(missing_ok=True)
            continue
        if not psutil.pid_exists(e.get("pid", -1)):
            f.unlink(missing_ok=True)
            continue
        if e.get("pid") != exclude_pid:
            out.append(e)
    return out


def _can_start(mode: str, entries: list[dict], pending: list[dict] | None = None) -> bool:
    if mode == "exclusive":
        return len(entries) == 0
    if pending:
        return False
    return not any(e["mode"] == "exclusive" for e in entries)


def _log(rec: dict) -> None:
    with HISTORY.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["shared", "exclusive"], default="shared")
    ap.add_argument("--tag", default="job")
    ap.add_argument("--max-wait", type=float, default=3 * 3600)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()

    if a.status:
        for e in _live_entries():
            print(f"{e['mode']:9s} {e['tag']:20s} pid={e['pid']} since {e['start']}")
        for e in _live_pending():
            print(f"PENDING exclusive {e.get('tag', '?'):12s} pid={e['pid']} since {e.get('since', '?')}")
        return 0

    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("no command given after --")

    t_wait0 = time.time()
    last_note = 0.0
    pend_path = LOCKDIR / f"pend_{os.getpid()}.json"
    if a.mode == "exclusive":
        pend_path.write_text(json.dumps({"pid": os.getpid(), "tag": a.tag,
                                         "since": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")
    while True:
        fd = _acquire_mutex()
        try:
            entries = _live_entries()
            pending = _live_pending(exclude_pid=os.getpid()) if a.mode == "shared" else None
            if _can_start(a.mode, entries, pending):
                me = {"pid": os.getpid(), "mode": a.mode, "tag": a.tag,
                      "start": time.strftime("%Y-%m-%d %H:%M:%S")}
                path = LOCKDIR / f"job_{os.getpid()}.json"
                path.write_text(json.dumps(me), encoding="utf-8")
                pend_path.unlink(missing_ok=True)
                break
        finally:
            _release_mutex(fd)
        waited = time.time() - t_wait0
        if waited > a.max_wait:
            pend_path.unlink(missing_ok=True)
            print(f"[cpu_guard] gave up after {waited:.0f}s waiting", file=sys.stderr)
            return 75
        if time.time() - last_note > 60:
            busy = ", ".join([f"{e['mode']}:{e['tag']}" for e in entries] +
                             [f"pending-exclusive:{e.get('tag', '?')}" for e in (pending or [])])
            print(f"[cpu_guard] {a.tag} ({a.mode}) waiting for: {busy}", file=sys.stderr, flush=True)
            last_note = time.time()
        time.sleep(5)

    load0 = psutil.cpu_percent(interval=1.0)
    t0 = time.time()
    _log({"event": "start", "tag": a.tag, "mode": a.mode, "pid": os.getpid(),
          "waited_s": round(t0 - t_wait0, 1), "cpu_percent_before": load0, "cmd": cmd})
    try:
        rc = subprocess.call(cmd)
    finally:
        _log({"event": "end", "tag": a.tag, "mode": a.mode, "pid": os.getpid(),
              "elapsed_s": round(time.time() - t0, 1)})
        (LOCKDIR / f"job_{os.getpid()}.json").unlink(missing_ok=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
