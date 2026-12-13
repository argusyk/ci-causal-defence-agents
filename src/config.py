"""Environment configuration (every parameter is listed with its justification in results/parameters.md)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

GROUPS = ["LAA", "GOV", "PLC"]                       # managed asset groups (= D1 S1 / S2 / S3-PLC target sets)
BLUE_ACTIONS = ["noop", "harden", "isolate", "restore"]
CRIT = ["F", "D", "Rc"]
SUB = ["G", "T", "C", "W"]
CHANNELS = [f"{c}_{s}" for c in CRIT for s in SUB] + ["cost"]   # 12 resilience channels + cost
N_CH = len(CHANNELS)


@dataclass
class EnvConfig:
    # time discretisation / integration
    Delta: float = 120.0           # s, decision epoch (chosen in E1 from throughput)
    T_ep: float = 7200.0           # s, episode horizon (2 h)
    rtol: float = 1e-4             # SDIRK4-Newton relative tolerance for training
    atol_factor: float = 0.1       # atol = atol_factor * rtol (1e-5 at rtol 1e-4; checked in E1)
    h0_mode: str = "carry"         # step size carried across epoch restarts (part of the checkpoint)
    ramp: float = 60.0             # s, red ramp width (D1 smootherstep edge width)
    # environment parameter draw (per development / final seed)
    p0_range: tuple = (0.6, 0.8)   # baseline protection p0_a ~ U[p0_range] per asset
    p0_fixed: float | None = None  # if set: p0_a = p0_fixed for all assets (verification runs)
    adaptive: bool = False         # D1 rule-based adaptive defence (eta_on); True only for B1
    # red stressor interface
    red_levels: tuple = (0.0, 0.5, 1.0)   # theta_a for level none / low / high (D1: 1.0; E6 range [0.5, 1])
    B_red: float = 90.0            # episode effort budget, group-high-minutes (= D1 S3 campaign)
    # blue actions
    dp_harden: float = 0.2         # protection increase of harden (p0 0.7 -> 0.9)
    H_h_s: float = 1200.0          # s, hardening duration (H_h = H_h_s / Delta epochs)
    zeta_iso: float = 0.9          # fraction of external intrusion pressure blocked while isolated
    k_iso: float = 3e-4            # 1/s, functionality stress on the dependent subsystem while isolated
    k_rest: float = 1.0 / 120.0    # 1/s, restoration clean-up rate at full recovery capability
    cost_harden: float = 1.0       # cost units per harden action (round 3; was 2.0, ROUNDS R4.3)
    cost_isolate_per_min: float = 0.125  # cost units per minute isolated (round 3; was 0.25)
    cost_restore: float = 0.5      # cost units per restore action (one epoch; round 3; was 1.0)
    B_blue: float = 20.0           # episode blue budget (cost units)
    # observation model
    obs_model: str = "d2_refined"  # none | d2_original | d2_refined | perfect | d2_refined_drift
    window_s: float = 60.0         # D2 detector window
    c_on: float = 0.05             # compromise level below which a group counts as clean (FPR applies)
    stage_edges: tuple = (0.2, 0.5, 0.8)  # c -> D2 stage A|B|C|D
    sigma_f_hz: float = 0.005      # telemetry noise of the RMS COI frequency deviation
    sigma_w: float = 0.02          # telemetry noise of the water service-level proxy
    # reward
    weights: tuple = field(default_factory=lambda: tuple([1.0] * 13))

    @property
    def K(self) -> int:
        return int(round(self.T_ep / self.Delta))

    @property
    def H_h(self) -> int:
        return max(1, int(round(self.H_h_s / self.Delta)))

    @property
    def atol(self) -> float:
        return self.atol_factor * self.rtol

    def to_dict(self):
        d = asdict(self)
        d["K"] = self.K
        d["H_h"] = self.H_h
        return d

# RNG stream ids (episode RNG = default_rng([seed, stream, episode, k])); final seeds 3-7 are never used before
# the freeze. Development seeds: 0, 1, 2.
STREAMS = {"train": 0, "tune": 1, "eval": 2, "interv": 3}
DEV_SEEDS = [0, 1, 2]
