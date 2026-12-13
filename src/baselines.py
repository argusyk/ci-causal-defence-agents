"""Blue baselines and the randomised intervention policy.

B0 NoDefence        : always no-op (adaptive defence off).
B1 (D1 adaptive)    : always no-op with the environment built with adaptive=True (D1 rule, eta_on = 1/300 s^-1).
B2 Playbook         : per group g, from the detector alarms of the previous epoch:
                        n_iso consecutive alarms           -> isolate (for as long as alarms continue)
                        n_harden consecutive alarms and
                        hardening not active               -> harden
                        m_quiet alarm-free epochs after an
                        alarmed period ("after campaign")  -> restore (once; m_quiet = 99: never)
                      thresholds (n_harden, n_iso, m_quiet) tuned on the development seeds (E2; round 1 had
                      n_harden = 1 fixed).
RandomBlue          : i.i.d. randomised interventions per group and epoch (E3), sampled from env.prng.
"""
from __future__ import annotations

import numpy as np


class NoDefence:
    name = "B0"

    def reset(self, env):
        pass

    def act(self, obs, env):
        return np.zeros(3, np.int64)


class Playbook:
    name = "B2"

    def __init__(self, n_iso=2, m_quiet=2, n_harden=1):
        self.n_iso, self.m_quiet, self.n_harden = n_iso, m_quiet, n_harden

    def reset(self, env):
        self.consec = np.zeros(3, np.int64)
        self.quiet = np.zeros(3, np.int64)
        self.alarmed = np.zeros(3, bool)

    def act(self, obs, env):
        od = env.obs_dict()
        if od["k"] == 0:
            return np.zeros(3, np.int64)
        al = od["alarms"].astype(bool)
        self.consec = np.where(al, self.consec + 1, 0)
        self.quiet = np.where(al, 0, self.quiet + 1)
        self.alarmed |= al
        a = np.zeros(3, np.int64)
        for g in range(3):
            if self.consec[g] >= self.n_iso:
                a[g] = 2
            elif self.consec[g] >= self.n_harden and od["harden_left"][g] == 0:
                a[g] = 1
            elif self.alarmed[g] and not al[g] and self.quiet[g] == self.m_quiet:
                a[g] = 3
                self.alarmed[g] = False
        return a

    def get_state(self):
        return {"consec": self.consec.copy(), "quiet": self.quiet.copy(), "alarmed": self.alarmed.copy()}

    def set_state(self, s):
        self.consec, self.quiet, self.alarmed = s["consec"].copy(), s["quiet"].copy(), s["alarmed"].copy()


class RandomBlue:
    name = "random_blue"

    def __init__(self, probs=(0.55, 0.15, 0.15, 0.15)):
        self.probs = np.asarray(probs, float)

    def reset(self, env):
        pass

    def act(self, obs, env):
        return env.prng.choice(4, size=3, p=self.probs).astype(np.int64)
