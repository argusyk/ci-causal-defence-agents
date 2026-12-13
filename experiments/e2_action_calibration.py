"""E2a Action economics (calibration of blue action costs on development seeds).

For each development seed, episode state and group g: exact paired counterfactuals from a checkpoint — one blue
action of type a on group g at epoch k0 (all other actions no-op), versus no-op — and the gain in summed
resilience reward from k0 to the end of the episode (12 channels; positive = less loss). States:
  during  : D1 S3 campaign active, k0 in {5, 8, 12}             (red pressure on all three groups)
  after   : D1 S3, campaign over,  k0 in {21, 25, 30}
  random  : open-loop random campaign, episodes 0-2, k0 in {5, 15, 25}
Net value of an action = gain - cost / B_blue (scalar reward with equal weights). Calibration criterion (stated
before choosing; ROUNDS R4.3): every action type should have positive net value for at least one group while a
campaign is active, and negative net value with no campaign (so that acting requires inferring the state).
Output: results/e2_action_calibration.json / .csv.
"""
from __future__ import annotations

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

from src.common import RES, code_hashes, env_info, save_json  # noqa: E402
from src.config import DEV_SEEDS, GROUPS, STREAMS, EnvConfig  # noqa: E402
from src.env import DefenceEnv  # noqa: E402
from src.red import make_red  # noqa: E402

NJOBS = int(os.environ.get("D3_NJOBS", "2"))
CASES = [("during", "S3", 0, (5, 8, 12)), ("after", "S3", 0, (21, 25, 30))] + \
        [("random", "random", ep, (5, 15, 25)) for ep in range(3)]
CALIBS = {"round1-2 (harden 2, isolate 0.25/min, restore 1)": (2.0, 0.25, 1.0),
          "round3 (harden 1, isolate 0.125/min, restore 0.5)": (1.0, 0.125, 0.5)}


def gains(seed, case):
    name, red, ep, k0s = case
    cfg = EnvConfig()
    env = DefenceEnv(cfg, seed=seed, stream=STREAMS["tune"])
    K = cfg.K
    rows = []
    for k0 in k0s:
        env.reset(ep, make_red(red))
        for _ in range(k0):
            env.step(np.zeros(3, np.int64))
        cp = env.get_state()
        y = np.zeros((3, 4))
        for g in range(3):
            for a in range(4):
                env.set_state(cp)
                act = np.zeros(3, np.int64)
                act[g] = a
                tot = 0.0
                for _ in range(K - k0):
                    _, r, _, _ = env.step(act)
                    tot += r[:12].sum()
                    act = np.zeros(3, np.int64)
                y[g, a] = tot
        for g in range(3):
            for a, an in ((1, "harden"), (2, "isolate"), (3, "restore")):
                rows.append({"seed": seed, "case": name, "red": red, "episode": ep, "k0": k0, "group": GROUPS[g],
                             "action": an, "gain": y[g, a] - y[g, 0]})
    return rows


def main():
    t0 = time.perf_counter()
    jobs = [(s, c) for s in DEV_SEEDS for c in CASES]
    out = Parallel(n_jobs=NJOBS, batch_size=1)(delayed(gains)(s, c) for s, c in jobs)
    df = pd.DataFrame([r for o in out for r in o])
    B = EnvConfig().B_blue
    cfg = EnvConfig()
    for tag, (ch, ci, cr) in CALIBS.items():
        cost = df.action.map({"harden": ch, "isolate": ci * cfg.Delta / 60, "restore": cr})
        df[f"net[{tag}]"] = df.gain - cost / B
    df.to_csv(RES / "e2_action_calibration.csv", index=False)
    summ = df.groupby(["case", "group", "action"]).mean(numeric_only=True).drop(
        columns=["seed", "episode", "k0"]).reset_index()
    print(summ.round(4).to_string())
    save_json({"summary": summ.to_dict(orient="records"), "calibrations": CALIBS, "B_blue": B,
               "cases": [list(map(str, c)) for c in CASES], "wall_s": time.perf_counter() - t0,
               "code_sha256": code_hashes(), "env": env_info()}, "e2_action_calibration.json")


if __name__ == "__main__":
    main()
