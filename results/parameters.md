# D3 parameters (environment, observation, red/blue interfaces, baselines, causal discovery)

All values are the code defaults in `src/config.py` (`EnvConfig`) unless stated otherwise; E-numbers point to the
experiment that justifies or checks the value. Twin parameters not listed here are D1's defaults, unchanged
(`../D1_digital_twin/docs/parameters.md`). Cost units are abstract (harden = 2 units is the reference); they are
modelling choices, not data.

## Time discretisation and integration

| Parameter | Value | Justification |
|---|---|---|
| decision epoch Δ | 120 s | E1: 2.16 episodes/s per 2-worker job (1.12 at w = 1, 5.57 at w = 6) → projected Phase-2 workload (≈ 5·10⁴ episodes) ≈ 2 h wall with 3 jobs; Δ = 60 s costs 1.4× more per episode at twice the decisions; 240/300 s would coarsen control (red ramps of 60 s already fill half an epoch at 120 s) |
| horizon T_ep | 7200 s (2 h), K = 60 epochs | SPEC default; not shortened (throughput sufficient) |
| integrator | D1 SDIRK4 (Hairer–Wanner, γ = 1/4) + simplified Newton, sparse LU | D1 solver, restarted at every epoch boundary |
| rtol (training) | 1e-4 | SPEC; E1: max \|Δs\| 4.5e-5 vs rtol 1e-6 (18 episodes, identical actions); vs D1 E3 S3 1.5e-5 |
| atol | 0.1·rtol = 1e-5 | ≈ 25 % fewer steps than 1e-3·rtol at equal accuracy (E1 pilot, DEVIATIONS 9) |
| initial step after restart | previous epoch's last step (max of last two), part of the checkpoint | 3× fewer steps than h0 = 1e-4 (0.54 vs 1.51 s per no-op S3 episode) |
| red ramp | 60 s C2 smootherstep from the previous to the new level | D1's campaign edge width; also used for the physical effect of isolation (DEVIATIONS 3) |
| breakpoint | t_k + 60 s (end of the ramp) | as D1 E3 |
| verification setting | rtol 1e-6, atol 1e-9 | D1 E3 |

## Twin and asset groups

| Item | Value |
|---|---|
| case | IEEE 39-bus + water subsystem, physical layer on, n = 124 states (+13 epoch quadratures) |
| LAA group | 5 aggregators of D1 S1, buses 20, 8, 4, 16, 3 (1-based) — subsystem C |
| GOV group | 3 largest governors of D1 S2, buses 30, 38, 39 — subsystem G |
| PLC group | 4 water PLCs, pump buses 4, 8, 16, 21 — subsystem W |
| unmanaged assets | CC, 4 RTUs, 7 governors, 3 aggregators (contagion only) |
| environment draw (per seed s) | baseline protection p0_a ~ U[0.6, 0.8] i.i.d. per asset, RNG `default_rng([20261212, s])` (D1 headline p0 = 0.7; D1 epidemic threshold p_c = 0.387). Dev seeds: mean p0 0.700 / 0.729 / 0.700 |
| initial state | unattacked equilibrium of D1 (c = 0, s = 1); campaign start chosen by the red |
| adaptive defence | off (η = 0) for B0, B2 and all RL agents; on (η_on = 1/300 s⁻¹) for B1 |

## Red stressor interface (abstract; simulation only)

| Parameter | Value | Justification |
|---|---|---|
| levels | none / low / high → ϑ_a = 0 / 0.5 / 1.0 for the group's assets | D1 S1–S3 use 1.0; D1 E6 intensities U[0.5, 1] |
| campaign threat τ(t) | max_g ϑ(level_g), ramped | D1's τ_c = 1 during campaigns |
| effort | Σ_g ϑ(level_g)·Δ/60 (group-high-minutes) per epoch | proportional to pressure × time |
| budget B_red | 90 | = effort of D1 S3 (3 groups × 30 min high); S1/S2 use 30 |
| learned red action set | 7 (none, or one group × {low, high}) | SPEC |
| development reds | S1 (LAA), S2 (GOV), S3 (LAA+GOV+PLC), high, t0 = 600 s, 1800 s; random campaign (start U[0, 60 min], pause prob. 0.2, keep group prob. 0.7, level uniform); switcher (closed loop: start U[0, 30 min], high, switches group after blue hardens/isolates it) | D1 timings; random and adaptive variety |
| obs_red | epoch index, own past levels, blue actions of the previous epoch | SPEC |

## Blue actions, costs and budget

| Parameter | Value | Justification |
|---|---|---|
| harden | p0_a += Δp = 0.2 (cap p_max = 0.98) for H_h = 10 epochs (20 min) | 0.7 → 0.9: D1 E2b shows S3 loss falls from 0.069 to 0.021 over that range — a strong but not total lever |
| isolate | A rows/cols of g zeroed; ingress × (1 − ζ_iso), ζ_iso = 0.9; λ_a, β_fdi → 0 (ramped), PLC term removed; functionality stress k_iso = 3e-4 s⁻¹ on Φ_F of the dependent subsystem | k_iso ≈ 0.2·ρ_F: sustained isolation alone pulls s_F,j towards ρ/(ρ + k_iso) ≈ 0.83 — a visible but smaller cost than an unchecked campaign (s_F,W min 0.34 in D1 S3) |
| restore | c_a' −= k_rest·s_Rc,j·c_a, k_rest = 1/120 s⁻¹ | about the size of D1's clean-up rate γp (5.6e-3 s⁻¹ at p = 0.7): roughly doubles clean-up at full recovery capability |
| costs (round 3) | harden 1 per action; isolate 0.125 per minute (0.25 per epoch); restore 0.5 per action | abstract units, calibrated on dev seeds (`e2_action_calibration.json`, ROUNDS R4.3) so that every action type has positive net value (resilience gain − cost/B_blue) for at least one group while a campaign is active and negative net value without a campaign. Rounds 1–2 used 2 / 0.25 per min / 1: restore then had negative net value in every state |
| budget B_blue | 20 units per episode | 20 hardens or 80 isolation epochs; binds for aggressive policies (random interventions: ≈ 27 harden-units per episode) |
| infeasible action | becomes no-op (groups processed LAA, GOV, PLC) | — |

## Observation model (blue)

D2 numbers (synthetic OT testbed; illustrative calibration), read from `../D2_ot_detector/results/` at import.
Stage map of the group-mean compromise c_g at each 1-min window midpoint: clean c < 0.05 (FPR applies),
A [0.05, 0.2), B [0.2, 0.5), C [0.5, 0.8), D ≥ 0.8; epoch alarm P = 1 − Π_w(1 − p_w) (2 windows per epoch).

| Variant | recall A / B / C / D (per window) | FPR (per window) | epoch FPR | source |
|---|---|---|---|---|
| none | — | — | 0 | no alarms |
| D2-original | 0.689 / 0.110 / 0.775 / 0.244 | 0.0516 | 0.101 | r3_t2.json summary.original |
| D2-refined (default) | 0.840 / 0.547 / 0.788 / 0.447 | 0.0170 | 0.034 | r3_t2.json summary.refined_all |
| perfect | 1 / 1 / 1 / 1 | 0 | 0 | idealised |
| D2-refined under drift (development: FPR-only drift) | 0.840 / 0.547 / 0.788 / 0.447 | 0.0899 | 0.172 | recalls r3_t2.json summary.refined_all; FPR r4_t2.json summary.refined_all.r4.r4_window (coordinator decision, DEVIATIONS 13) |

Telemetry: RMS COI frequency deviation over the epoch (quadrature of ω_COI²) + N(0, 0.005 Hz) (PMU-class
accuracy); water service-level proxy = epoch mean of s_F,W + N(0, 0.02), clipped (DEVIATIONS 6).
Observation vector (25): alarms of the last two epochs, the two telemetry values (scaled ×10), hardening time
left / H_h per group, last blue action one-hot, k/K, remaining budget fraction.

## Reward

r_ij,k = −∫_epoch (1 − s_ij) dt / T_ep (12 channels; Σ_k r_ij,k = −L_ij of D1), r_cost,k = −cost_k / B_blue;
scalar reward = Σ of the 13 channels with equal weights 1 (default).

## Baselines (E2)

| Baseline | Parameters |
|---|---|
| B0 | no-op |
| B1 | no-op, D1 adaptive defence on (η_on = 1/300 s⁻¹, c_th = 0.2, p_max = 0.98), cost 0 in the environment |
| B1 imputed cost (coordinator decision, reported next to B1 in E2 and every later table) | protection increase × time priced at the harden rate (Δp = 0.2 on every asset of a group for 20 min = 1 unit): cost = Σ_g [mean_{a∈g} ∫ (p_a − p0_a) dt] / (0.2 · 1200 s) × cost_harden over the three managed groups, with p_a − p0_a = (p_max − p0_a) α_a(t) integrated by Simpson's rule (9 dense-output points per epoch); supplementary: all 27 assets, each priced at the rate of an average managed group (4 assets). Return = −L_sum − cost/B_blue (`experiments/e2_b1_imputed.py`) |
| B2 | playbook per group: n_harden consecutive alarms → harden (if not hardened), n_iso consecutive alarms → isolate, m_quiet alarm-free epochs after alarms → restore once; tuned on dev seeds (stream "tune") over n_harden ∈ {1, 2, 3} × n_iso ∈ {2, 3, never} × m_quiet ∈ {4, 8, never} (round 3). **Selected: n_harden = 1, n_iso = never, m_quiet = never** (`e2_baselines.json → b2_selected`) |

## Causal discovery (E3)

| Parameter | Value |
|---|---|
| interventional design | blue i.i.d. per group and epoch: P(no-op, harden, isolate, restore) = (0.55, 0.15, 0.15, 0.15); no blue budget; red = open-loop random campaign |
| outcome | window sum of the per-epoch channel rewards over W = 10 epochs (20 min) after the action; sensitivity W ∈ {1, 5, 10, 20} |
| covariates | other groups' action indicators, deficits 1 − s_ij(t_k) (12), red pressure per group in the window (3) |
| test | randomisation test (permute g's assignments), B = 1999 permutations; BH q = 0.05 over 3 × 13 hypotheses |
| sample sizes | n ∈ {50, 100, 200, 400, 800} episodes, disjoint subsets (≤ 8 per n) |
| oracle | 50 states per seed, exact paired re-simulation of each action type for W epochs, paired t-test, Bonferroni ×3, BH q = 0.05 |
| relevance filter (post hoc in E3; frozen for E4) | keep (g, c) only if max over action types of the effect magnitude ≥ τ × the largest effect of group g over the 12 resilience channels; **τ = 0.05**; learned mask for E4 from the first n = 200 interventional episodes of each seed (subset 0, W = 10) |

## PPO blue variants (E4; shared by all six variants)

| Parameter | Value |
|---|---|
| policy | MLP 25-64-64 (tanh), 3 heads × 4 logits (factorised multi-discrete), orthogonal init, last layer gain 0.01; initial no-op logit bias 4 (P(no-op) ≈ 0.95 per group) |
| critic | MLP 25-64-64 (tanh); heads: P-scalar 1, P-dec / P-cm-* 13, P-tucker 4 (latent) |
| PPO | γ = 0.99, GAE λ = 0.95, clip 0.2, 4 epochs × 4 minibatches per batch, entropy 0.01, Adam lr 1e-3 (policy) / 1e-3 (critic), grad-norm 0.5, value coefficient 1, reward scale ×10 for the critics |
| batch, budget | 16 episodes per update; **N = 1600 training episodes** (100 updates) per variant and seed |
| training reds | uniform over the development reds S1, S2, S3, random, switcher; RNG stream "train"; D2-refined alarms |
| advantage | per head g: P-scalar A; P-dec Σ_c A_c; P-cm A_g = Σ_c M[g,c] A_c; P-tucker A_g = Σ_c M1[g,c] (U A_lat)_c; each head's advantage normalised per batch |
| P-tucker | batch reward tensor episode × epoch × channel × (group, action) = 16 × 60 × 13 × 12, Tucker ranks (8, 8, 4, 6) by HOSVD-initialised ALS (tensorly, ≤ 100 iterations), refit every 5 updates; channel factor U (13 × 4) aligned to the previous fit by orthogonal Procrustes with sign fixing |
| evaluation | greedy = no; stochastic policy with fixed per-decision uniforms (env.prng), stream "eval", 20 episodes per development red and seed, paired with E2 |

## E5–E7

| Parameter | Value |
|---|---|
| E5 samples | 70 per variant and seed (210 per variant), stream 4; state = epoch k0 ~ U{0..58} of an own-policy episode; a′ = a with one group's action changed (uniform) |
| E5 truth / prediction | discounted (γ = 0.99) per-channel return difference to episode end, paired CRN re-simulation; prediction = one-step TD advantage difference of the critic heads; noise floor 1e-6 |
| E5 P-scalar post hoc critic | 13 heads, same architecture, 300 epochs Adam 1e-3 on the last 160 training episodes |
| E6 | blue = best E4 variant on development data (`e6_config.json`); R = 2 rounds; red PPO (MLP 21-64-64-7, same PPO settings, uniform initial policy) N_RED = 768 episodes per round (attempt 2; attempt 1: 256), warm-started; blue N_BLUE = 320 episodes per round vs 50 % learned-red pool / 50 % development reds; control blue 640 episodes vs development reds; exploiter reds 768 episodes from scratch (development; final run: see FROZEN_CONFIG `e6.N_EXPL`) |
| E7 | observation models none / D2-original / D2-refined / perfect / D2-refined drift (FPR-only, development); best E4 variant retrained from scratch for 1600 episodes under each (D2-refined = E4 run); also the D2-refined-trained policy and B2 evaluated under each model |

## R12 (refinement round, development seeds 0–2; pre-registered in ROUNDS.md)

| item | value |
|---|---|
| warm-start teacher | projection of B1-alarm onto the blue action set = B2 (n_harden 1, isolate/restore never); observables only |
| BC data | 160 teacher episodes per seed, stream train, episodes 900000–900159, development reds uniform (rng [seed, 79]), D2-refined alarms |
| BC actor | cross-entropy over 3 heads, label smoothing 0.05, Adam 1e-3, 20 epochs, minibatch 512; initial weights net seed 1000 + seed; no no-op bias |
| critic warm start | variant's heads regressed on discounted (γ 0.99) head returns of the teacher data (×10), Adam 1e-3, 50 epochs |
| PPO after warm start | shared hyper-parameters, N = 1600, same training episodes and red sampler as E4 |
| variants | P-scalar-ws, P-dec-ws, P-cm-M1-ws, P-cm-learned-ws, P-cm-oracle-ws; BC-only actor evaluated as reference |
| adoption rule | ws primary if P-cm-M1-ws ≥ B1-alarm − 0.02 (seed mean) or P-cm-M1-ws − P-cm-M1 ≥ 0.05 in 3/3 seeds |
| K-step attribution | 100 states per variant and seed (first 70 = E5), stream 4; H = 5, 15 epochs; truth Σ_{t=1..H−1} γ^t Δr_c; prediction γΔV_c(o_{k0+1}) − γ^H ΔV_c(o_{k0+H}); terminal value 0 |
| K-step reading | informative if top-channel ≥ 1/6 and ρ ≥ 0.3 in 3/3 seeds for ≥ 1 variant at ≥ 1 horizon |
| SNR | RMS over samples of truth_H,c / SD over samples of the branch-a window return; median over the 12 channels |
