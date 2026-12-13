# D3 — progress (development phase; seeds 0–2 only)

Status: Phase 1 complete (E1–E3); Phase 2 (E4–E7) not started — awaiting go. No D1/D2 file edited (D1 hashes
identical before/after, `results/e1_verification.json → d1_integrity_after`). Seeds 3–7 never generated.

## E1 — verification and throughput

Files: `results/e1_verification.json`, `e1_reproduction.csv`, `e1_reproduction_traj.npz`, `e1_rtol.csv`,
`e1_throughput.json/.csv`, logs `e1_verification_log.txt`, `e1_throughput_log.txt`;
figures `figures/e1_reproduction_{en,uk}.png`, `figures/e1_throughput_{en,uk}.png`.

| Check | Result |
|---|---|
| D1 import, integrity | 20 D1 files, sha256 unchanged; D1 `__pycache__` untouched (byte-code writing disabled) |
| fast RHS vs D1 `Model.f` | max relative difference 4.2e-16 / 4.5e-16 (500 random states, adaptive off/on) |
| augmented Jacobian vs finite differences | relative Frobenius error 5.0e-12, largest relative entry error 9.5e-7, 0 missing entries (20 states) |
| reproduction of D1 E3 S3 (6 h, p0 ∈ {0.5, 0.7, 0.9} × adaptive off/on), env through 180 restarts vs one D1 run | rtol 1e-6: max \|Δs\| 1.21e-6, \|Δc\| 1.65e-7, \|ΔL\| vs D1 table 1.8e-7; rtol 1e-4: max \|Δs\| 1.45e-5, \|Δc\| 1.17e-4, \|ΔL\| 6.6e-7 |
| checkpoint / restart (k = 1, 15, 30, 45, 59; resumed in a different process) | bit-exact: max \|ΔX\| = \|ΔR\| = \|Δobs\| = 0 |
| restarted vs uninterrupted integration (same inputs, one DIRK run over 2 h) | max \|Δs\| 1.6e-4 (rtol 1e-4), 1.6e-7 (rtol 1e-6) |
| rtol 1e-4 vs 1e-6 (18 episodes: B0/B2/random blue × S3/random/switcher, seeds 0–2) | actions identical 18/18; max \|Δs\| at epoch ends 4.5e-5, \|ΔL\| 5.8e-6, \|Δr\| 6.9e-7; 0.98 s vs 5.0 s per episode |
| rtol 1e-3 (not used) | actions identical 18/18, max \|Δs\| 3.6e-3, 0.66 s per episode |

**Throughput (exclusive mode, 24 episodes per point; workload: random/S3/switcher red × random blue/B2):**

| Δ (s) | K | ep/s w = 1 | w = 2 | w = 3 | w = 6 | mean episode (s, w = 1) | real-time factor |
|---|---|---|---|---|---|---|---|
| 60 | 120 | 0.85 | 1.54 | 2.22 | 3.79 | 1.18 | 6 110 |
| **120** | **60** | **1.12** | **2.16** | **3.30** | **5.57** | **0.89** | **8 070** |
| 240 | 30 | 1.47 | 2.71 | 4.02 | 6.14 | 0.68 | 10 600 |
| 300 | 24 | 1.73 | 3.18 | 4.65 | 7.05 | 0.58 | 12 500 |

Results identical for every w (max \|ΔL\| vs w = 1 is 0). **Choice: Δ = 120 s, T_ep = 2 h (K = 60), the SPEC
defaults.** Under the machine rules (3 jobs × 2 workers ≈ 6.5 episodes/s at Δ = 120 s) one hour of wall time
gives ≈ 23 000 episodes (1.4 M decisions). Projected Phase-2 workload (5 PPO variants × 3 seeds × ≈ 2 000 training
episodes, red learner, evaluation 5 reds × 3 observation variants, counterfactual audit) ≈ 5·10⁴ episodes ≈ 2–2.5 h
wall. Δ = 60 s would cost 1.4× per episode with doubled credit-assignment horizon; Δ ≥ 240 s makes the 60 s red
ramp and the 20-min hardening coarse relative to the epoch; neither is needed.
PPO overhead (pilot micro-benchmark, 1 thread): one PPO update on 16 episodes (960 samples, 10 epochs ×
4 minibatches, 13 value heads) 0.27 s vs ≈ 7 s to simulate those episodes with 2 workers; numpy policy forward
21 µs per decision → training cost is dominated by the simulator; PPO is feasible within the budget.
Note: the timing used the round-1/2 action costs; the round-3 cost change (E2) makes more actions affordable
to the random workload and may lengthen episodes slightly (more isolation epochs); not re-timed.

## E2 — baselines B0–B2 (round 3 = current calibration)

Files: `results/e2_action_calibration.json/.csv` (action economics), `e2_b2_tuning.csv`, `e2_episodes.csv`,
`e2_baselines.json`, `e2_log.txt`; earlier rounds `e2_*_round1.*`, `e2_*_round2.*`; figures
`figures/e2_loss_by_red_{en,uk}.png`, `figures/e2_channels_S3_{en,uk}.png`. Evaluation: 3 seeds × 5 reds ×
20 episodes per baseline (stream "eval", common random numbers), D2-refined alarms.

Action economics (paired counterfactuals, one action vs no-op, gain in summed resilience reward to the episode
end; LAA / GOV / PLC): during an S3 campaign harden 0.415 / 0.182 / 0.136, isolate (one epoch) 0.054 / 0.021 /
0.014, restore 0.029 / 0.014 / 0.008; after the campaign every |gain| ≤ 0.006. Costs recalibrated to harden 1,
isolate 0.125 per min, restore 0.5 (B_blue = 20) by the criterion in ROUNDS R4.3. **Restore is nearly worthless in
this twin** (compromise self-clears after a campaign because every p0 is above D1's epidemic threshold).

B2 tuning (27 configurations, 6 episodes per seed × red, stream "tune"): best = harden on every alarm, never
isolate, never restore (n_harden = 1, n_iso = never, m_quiet = never; tuning return −1.17). Every configuration
with isolation or restoration was worse.

| baseline | S1 | S2 | S3 | random | switcher | mean L_sum | mean cost | mean return |
|---|---|---|---|---|---|---|---|---|
| B0 no defence | 1.375 | 0.621 | 2.158 | 1.244 | 2.064 | 1.492 | 0 | −1.492 |
| B1 D1 adaptive (oracle-informed rule: true c_a, not observable; no cost model) | 0.679 | 0.447 | 1.117 | 0.865 | 1.253 | 0.872 | 0 | −0.872 |
| B2 playbook (tuned) | 0.614 | 0.326 | 0.911 | 0.604 | 1.117 | 0.714 | 9.0 | −1.165 |

| B1 (oracle-informed) with imputed cost (Phase-2 addendum) | 0.679 | 0.447 | 1.117 | 0.865 | 1.253 | 0.872 | 2.69 | −1.007 |

(entries: total resilience loss L_sum = Σ_ij L_ij; return = −L_sum − cost/B_blue. B1 imputed cost by red:
S1 1.56, S2 0.95, S3 4.07, random 2.87, switcher 4.01 units; all-asset variant 2.88 units, return −1.016;
never above B_blue; `e2_b1_imputed.json/.csv`; L_sum identical to E2 B1, max |ΔL| 2e-16.) Even with its
protection priced at the harden rate, B1 has the best scalar return (−1.01 vs B2 −1.16): D1's adaptive rule
raises protection only on assets that are actually compromised (c > c_th), which a detector-driven playbook
cannot target as precisely. **B1 is an oracle-informed rule**: it reads the true per-asset compromise c_a,
responds continuously and per asset, and no blue policy observes c_a (coordinator note); it is an upper
reference, not a fair competitor. The fair rule-based comparator is B1-alarm (E7 / `e2_b1_alarm.json`). B2 has the lowest resilience
loss for every red and beats B0 on the scalar return in every seed (−1.23 / −1.04 / −1.23 vs −1.52 / −1.37 / −1.59)
and every red except S2 (−0.624 vs −0.621). B1 has the best scalar return only because the D1 adaptive defence
carries no cost. The switcher costs B2 most (14.4 units, return −1.83). t_rec (max over channels, on the epoch
grid) and channels not recovered by the end of the 2 h horizon are in `e2_baselines.json`; under random and
switcher campaigns that start late, ≈ 9–12 of 12 channels have not recovered at 2 h for every baseline.

## E3 — causal discovery (action group × channel mask)

Files: `results/e3_seed{0,1,2}.json` (per seed: structural masks, oracle effects, all discovery runs),
`e3_rollouts_seed{s}.npz` (800 interventional episodes per seed), `e3_oracle_effects_seed{s}.npy`,
`e3_discovery.csv`, `e3_posthoc_relevance.csv`, `e3_causal_discovery.json`, logs `e3_seed{s}_log.txt`,
`e3_aggregate_log.txt`; figures `figures/e3_shd_vs_n_{en,uk}.png`, `figures/e3_masks_{en,uk}.png`.

Ground truths (12 resilience channels × 3 groups = 36 entries; the cost channel is trivially connected):
* full structural reachability: **36/36** (the twin is strongly connected) → uninformative (DEVIATIONS 11);
* structural first-order M1: **21/36** (LAA 9, GOV 9, PLC 3); identical for all seeds;
* oracle total-effect mask, significance only (50 states, exact paired re-simulation, paired t-test, Bonferroni
  over action types, BH q = 0.05; **no effect threshold**): **33 / 34 / 33 of 36** (seeds 0/1/2);
* oracle, relevance-filtered (post hoc): effect ≥ **τ = 0.05 × the group's largest effect**: **13 / 14 / 14 of 36**
  — LAA → F_G, F_T, F_C, F_W, D_C, Rc_C; GOV → F_G, F_T, Rc_G (+ D_G in seeds 1–2); PLC → F_G, F_W, D_W, Rc_W.
  All of these except PLC → F_G (a W → G cascade) are in M1; M1's other 8 edges have total effects < 5 % of the
  group maximum (e.g. GOV → Rc_C/Rc_W ≈ 0.3 %).

Learned masks (randomisation test, BH q = 0.05, W = 10 epochs; mean ± sd over seeds × disjoint subsets):

| n episodes | 50 | 100 | 200 | 400 | 800 |
|---|---|---|---|---|---|
| runs | 24 | 24 | 12 | 6 | 3 |
| edges (of 36) | 16.0 | 17.7 | 19.3 | 21.3 | 25.0 |
| SHD vs M1 | 6.5 ± 1.3 | 5.8 ± 1.5 | 5.9 ± 1.3 | 7.0 ± 2.4 | 8.7 ± 2.1 |
| precision / recall vs M1 | 0.96 / 0.73 | 0.93 / 0.78 | 0.90 / 0.82 | 0.83 / 0.84 | 0.75 / 0.89 |
| SHD vs oracle (significance) | 17.8 ± 1.8 | 15.8 ± 1.3 | 14.3 ± 1.1 | 12.3 ± 2.2 | 9.0 ± 2.6 |
| SHD vs oracle relevance (τ = 0.05), unfiltered | 5.6 | 5.8 | 6.9 | 8.7 | 12.0 |
| SHD vs oracle relevance, learned also filtered (τ = 0.05, post hoc) | 2.8 | 2.1 | 1.3 | 2.0 | 2.7 |

Window sensitivity (n = 800): SHD vs M1 6.0 / 6.7 / 8.7 / 7.3 for W = 1 / 5 / 10 / 20; longer windows add
cascade edges (recall vs M1 0.79 → 0.94, precision 0.91 → 0.77).

Reading: interventional tests estimate total effects; in this strongly connected twin every action group
reaches every channel, so significance-based masks keep adding (weak, mostly second-order) edges as n grows
and converge to the dense total-effect mask, not to M1. False positives vs M1 are cascade edges
(LAA → D_T, D_W; GOV → D_T; PLC → F_G, D_G); false negatives are M1 edges with negligible effect (GOV → F_W,
Rc_C, Rc_W). A relevance filter (post hoc) makes the learned mask stable in n and close to the oracle relevance
mask (SHD ≤ 3 of 36 from n = 50). **Proposal for E4 (coordinator decides):** P-cm-true = M1 (structural, as in
SPEC), P-cm-learned = learned mask with relevance filter τ = 0.05 from n = 200 dev episodes per seed, and
optionally P-cm-oracle = oracle relevance mask; freeze τ before the final run.

## Compute used (Phase 1)

Summed job time of all D3 jobs launched through the CPU guard: **6 971 s = 1.94 h** (each job ≤ 2 single-threaded
workers; `research/.locks/history.jsonl`, tags d3_*): E1 verification 129 s, E1 throughput (exclusive) 260 s,
E2 rounds 1–3 716 / 911 / 1 362 s, action calibration 153 s, E3 seeds 0/1/2 1 211 / 1 184 / 1 044 s. Wall-clock
time with D3 jobs running: ≈ 1.1 h (04:43–05:51, up to 3 concurrent jobs). Untimed single-process pilots
(scratchpad probes, smoke tests, figure redraws, E3 aggregation): ≈ 0.3 h. No size was shrunk in Phase 1.
Phase-2 projection at Δ = 120 s: ≈ 5·10⁴ episodes ≈ 2–2.5 h wall with 3 jobs (≈ 6–7 job-hours). Under the
wall-clock reading of the 6 h budget the total stays ≈ 3.5–4 h; if the budget means summed job time, Phase 2 must
shrink (e.g. 1 000 instead of 2 000 training episodes per PPO run).

## Phase 2 (development seeds 0–2)

### E4 Learning (N = 1600 episodes per run; evaluation 20 episodes × 5 development reds × 3 seeds, paired with E2)

| Policy | return (seed mean) | min–max over seeds | L_sum | cost | Δ vs P-scalar (k/3 better) | Δ vs P-dec (k/3) |
|---|---|---|---|---|---|---|
| B0 | −1.492 | −1.588 … −1.370 | 1.492 | 0 | | |
| B1 — oracle-informed rule (true c_a), not observable; cost 0 in env | −0.872 | −0.915 … −0.819 | 0.872 | 0 | | |
| B1 — oracle-informed, imputed cost | −1.007 | −1.055 … −0.943 | 0.872 | 2.69 | +0.158 (3/3) | +0.172 (3/3) |
| B1-alarm (α driven by the group alarms; imputed cost; fair rule) | −0.960 | −1.005 … −0.884 | 0.723 | 4.74 | +0.205 (3/3) | +0.218 (3/3) |
| B2 | −1.165 | −1.231 … −1.036 | 0.714 | 9.00 | +0.000 (2/3) | +0.014 (2/3) |
| P-scalar | −1.165 | −1.253 … −1.096 | 0.951 | 4.27 | — | +0.014 (2/3) |
| P-dec | −1.178 | −1.275 … −1.066 | 0.957 | 4.42 | −0.014 (1/3) | — |
| P-cm-M1 | **−1.118** | −1.170 … −1.042 | 0.964 | 3.08 | +0.047 (3/3) | +0.061 (3/3) |
| P-cm-learned | −1.129 | −1.181 … −1.059 | 1.005 | 2.50 | +0.036 (2/3) | +0.049 (3/3) |
| P-cm-oracle | −1.128 | −1.165 … −1.071 | 0.981 | 2.94 | +0.037 (2/3) | +0.050 (2/3) |
| P-tucker | −1.141 | −1.191 … −1.076 | 1.026 | 2.30 | +0.024 (2/3) | +0.038 (2/3) |

Findings (development data, 3 seeds, no inference): all three causal-mask variants learn faster (curves separate
from ≈ 200 episodes) and end ≈ 0.04–0.06 above P-scalar and P-dec; the learned relevance-filtered mask is as good
as the oracle mask and slightly below the structural M1 mask. P-dec (13 critics, summed advantages) is no better
than P-scalar. P-tucker lies between. **No PPO variant reaches B1**, D1's built-in adaptive protection (an oracle-informed rule driven by the
true per-asset compromise, not observable by the blue), even when B1's protection is priced at the harden rate (−1.007 vs −1.118); the learned policies trade a higher resilience
loss (0.95–1.03 vs B2 0.71) for a much lower spend (2.3–4.4 vs 9.0 units). P-tucker: Tucker refit 0.09–0.19 s per
fit, 20 fits per run, 0.3–0.7 % of training wall time (O3's "slow decomposition" is not a bottleneck at this
size); relative reconstruction error of the batch tensor 0.45–0.53, the 4 channel components capture 99 % of the
channel-mode energy. Seed-0 pilot curves to 3200 episodes: both reference variants still improve slowly
(ROUNDS R7; `e4_pilot_eval.csv` evaluates the pilot checkpoints). Best variant for E6/E7 (rule fixed before the
run: highest seed-mean evaluation return): **P-cm-M1** (`e6_config.json`).
**B1-alarm** (added at the coordinator's request; same α dynamics as B1 but driven by the previous epoch's group
alarms, managed groups only, priced at the harden rate) reaches −0.960: better than every PPO variant (+0.15 to
+0.17 over P-cm-M1 in each seed), than B2 (+0.15 to +0.24) and even than the oracle-informed B1 with imputed cost
(+0.03 to +0.06). Reading: B1-alarm reaches B2's resilience loss (0.72 vs 0.71) at about half of B2's spend
(4.7 vs 9.0 units). The protection magnitudes are similar (harden: Δp = 0.2; α → 1 gives Δp = p_max − p0 ≈ 0.2–0.4,
mean 0.28), so the advantage comes from granularity: protection ramps up and decays with a 5-min time constant and
is paid per unit of protection-time, whereas the blue buys fixed 20-min harden blocks at 1 unit each. The learned
policies sit at the other end of the trade-off (L 0.95–1.03 at 2.3–4.4 units). With the alarms as its only
information, the alarm-driven rule is a fair comparator; under perfect alarms it reaches −0.859 (E7). B1-managed
(c-driven rule on the managed groups only) is identical to B1 (−1.007 with imputed cost): the adaptive protection of
the other 15 assets plays no role.
Files: `e4_eval_episodes.csv`, `e4_eval_with_baselines.csv`, `e4_learning_curves.csv`, `e4_learning.json`,
`e4_runs/<variant>_seed<s>/` (model, history, last training data, meta with timings); figures `e4_learning_curves`,
`e4_final_returns`, `e4_pilot_curves`.

### E6 Adaptive adversary (blue = P-cm-M1; attempt 2: R = 2, N_RED = 768, exploiters 768; attempt 1 in ROUNDS R9)

Evaluation return, seed means (20 episodes per red and seed; paired, common random numbers). π1 = blue_E4
(trained vs development reds), π2 = blue_ctrl (π1 + 640 more episodes vs development reds), π3 = blue_co (π1 +
2 × 320 episodes vs 50 % learned-red pool / 50 % development reds).

| red class | π1 | π2 | π3 | π3 − π1 (k/3 > 0) | π3 − π2 (k/3) |
|---|---|---|---|---|---|
| development reds (S1–S3, random, switcher) | −1.118 | −1.105 | −1.125 | −0.007 (1/3) | −0.020 (1/3) |
| learned red, final co-training round | −1.794 | −1.812 | −1.700 | +0.094 (3/3) | +0.112 (2/3) |
| fresh exploiter of π1 | −1.308 | −1.350 | −1.216 | +0.092 (3/3) | +0.134 (3/3) |
| fresh exploiter of π2 | −1.253 | −1.286 | −1.155 | +0.097 (3/3) | +0.131 (3/3) |
| fresh exploiter of π3 | −1.021 | −1.047 | −0.994 | +0.026 (2/3) | +0.052 (3/3) |

Findings: the co-training red becomes the strongest adversary seen so far (blue return −1.70 to −1.81 vs −1.10
to −1.13 against the development reds; per seed −2.11 / −1.29 / −1.98 for π1), i.e. a learner acting only
through the abstract 7-action pressure interface finds pressure schedules far more damaging than the scripted
campaigns. Co-training (π3) is better than both controls against every learned red (+0.03 to +0.13) at a small
cost on the development reds (−0.01 / −0.02); the extra training on development reds alone (π2) does not help
against learned reds (π2 − π1 < 0 in 11 of 12 seed × exploiter comparisons). Caveats: the final-round red is
in-sample for π3 (it is in π3's training pool); the fresh exploiters at 768 episodes had mostly not left the
initial dip of red learning (final return below the initial in 5 of 9 runs), so they are weak and the
out-of-sample robustness evidence is limited; 3 seeds, no inference. Wall time 50–76 min per seed.
Files: `e6_eval_episodes.csv`, `e6_adversary.json` (incl. red learning curves), `e6_runs/seed<s>/`; figure
`e6_adversary`; attempt 1: `e6_attempt1/`.

### E5 Attribution fidelity (210 samples per variant = 70 × 3 seeds; exact paired counterfactuals with CRN)

| variant | Spearman ρ (12 ch.) | sign agreement | top-channel | ρ, large-effect half (post hoc) | null samples |
|---|---|---|---|---|---|
| P-scalar (post hoc 13-head critic, train R² 0.70–0.73) | 0.042 | 0.563 | 0.157 | 0.143 | 44 |
| P-dec | 0.047 | 0.520 | 0.112 | 0.117 | 50 |
| P-cm-M1 | 0.027 | 0.533 | 0.088 | 0.072 | 50 |
| P-cm-learned | 0.051 | 0.585 | 0.119 | 0.103 | 50 |
| P-cm-oracle | 0.027 | 0.552 | 0.150 | 0.074 | 50 |
| P-tucker | −0.018 | 0.560 | 0.156 | 0.035 | 50 |
| chance | 0 | 0.5 | 0.083 | 0 | |

Negative result: per-channel attributions from the critics (one-step TD advantage difference, the quantity the
PPO advantage uses) are at chance level for every variant; causal masks and the Tucker heads do not make them
more faithful. Including the cost channel the top-channel agreement is 0.65–0.87, but that only reflects the
immediate, deterministic cost of the changed action. Diagnosis (post hoc): the true per-channel effects of a single
group action are tiny (median |Δ| ≈ 4–5·10⁻⁵ per channel) and the predicted differences are 6–13× larger in norm,
i.e. dominated by critic error; pooled across samples, per-channel predictions correlate weakly with the truth
(median ρ 0.12–0.21). 44–50 of 210 samples per variant are null interventions (no channel above 10⁻⁶, e.g.
restoring an uncompromised group). Files: `e5_samples.csv`, `e5_attribution.json`; figure `e5_attribution`.

### E7 Detector coupling (blue = P-cm-M1, retrained from scratch for 1600 episodes under each model; 3 seeds)

Evaluation return, seed means (in brackets: gain over "none", k/3 seeds > 0). B1 / B1-imputed / B1-managed are
oracle-informed (true c_a; not observable) and do not depend on the observation model.

| policy | none | D2 original | D2 refined | perfect | drift (FPR only) |
|---|---|---|---|---|---|
| P-cm-M1 trained under the model | −1.158 | −1.170 (−0.012, 1/3) | −1.118 (+0.040, 3/3) | −1.095 (+0.063, 3/3) | −1.155 (+0.003, 2/3) |
| P-cm-M1 trained under D2 refined | −1.199 | −1.167 (+0.032, 3/3) | −1.118 (+0.081, 3/3) | −1.095 (+0.104, 3/3) | −1.148 (+0.051, 3/3) |
| B2 playbook | −1.492 | −1.399 (+0.093) | −1.165 (+0.328) | −1.015 (+0.478) | −1.367 (+0.125) |
| B1-alarm (alarm-driven α; imputed cost) | −1.493 | −1.368 (+0.125) | −0.960 (+0.533) | **−0.859** (+0.633) | −1.036 (+0.457) |
| B1 (oracle-informed; cost 0) | −0.872 | | | | |
| B1 (oracle-informed; imputed cost) / B1-managed | −1.007 | | | | |

Findings: (1) The learned policy gains little from the detector: +0.04 (D2 refined) and +0.06 (perfect alarms) over
a policy trained without any alarm, which still reaches −1.158 from telemetry, budget and time alone; for the
rule-based policies the detector is worth +0.33 (B2) and +0.53 (B1-alarm) under D2 refined. (2) Under drift
(FPR 0.09) the rules lose most (B2 −0.20, B1-alarm −0.08 relative to D2 refined) and B2 overspends (14.3 units);
the learned policies lose ≤ 0.04. (3) The D2-refined-trained policy transfers to the other models at least as well
as the policy retrained under each of them (no retraining needed; the policy retrained without alarms is the only
one clearly better than the transferred one, −1.158 vs −1.199). (4) Information gap vs policy-class gap
(coordinator request), all with perfect alarms: P-cm-M1 −1.095, B2 −1.015, B1-alarm −0.859, against B1 −0.872
(oracle, free) and −1.007 (oracle, imputed cost). With perfect alarms an alarm-driven rule matches the oracle rule,
so the information gap between alarms and true per-asset compromise is ≈ 0 once alarms are perfect; the remaining
gap of the learned policy (−0.24 to B1-alarm, −0.08 to B2) is a policy/optimisation gap (discrete, block-priced
actions and an incompletely trained PPO, ROUNDS R7/R11). Files: `e7_eval_episodes.csv`, `e7_detector.json`,
`e7_runs/`, `e2_b1_alarm.csv/.json`; figure `e7_detector`.

## Compute used (Phase 2)

Summed job time of all Phase-2 D3 jobs (CPU guard history, tags d3_*; each job ≤ 2 single-threaded workers):
**≈ 12.9 h** = 12.44 h recorded + ≈ 0.5 h for jobs killed without an end record (setting-1 pilots, the three E7
jobs interrupted at 09:30). By step: E4 pilots 0.97 h, E4 main runs 2.79 h (the seed-0 P-scalar / P-dec runs are
the pilots), E4 evaluation 0.31 h, B1 imputed 0.03 h, B1-alarm 0.20 h, E5 0.22 h, **E6 4.43 h** (attempt 1 ≈ 1.1 h,
attempt 2 ≈ 3.1 h), E7 retraining 2.96 h (incl. ≈ 0.4 h of technical reruns), E7 evaluation 0.53 h. Wall clock
05:55–10:45 ≈ 4.8 h with up to 3 concurrent jobs. **This exceeds the Phase-2 guidance (≈ 2–2.5 h wall, ≤ ≈ 10 h job
time)**: the E6 rerun with longer red training (+3.1 h; attempt-2 E6 took 50–76 min per seed instead of the
≈ 35 min estimated), the B1 comparators and the technical reruns. No experiment was shrunk to compensate.
Phase 1 + 2: ≈ 14.8 job-hours. D1 sources re-hashed after Phase 2: identical (20 files); no D2 file touched.

## R12 (bounded refinement round, coordinator decision)

Pre-registration: `ROUNDS.md`, block between `<!-- R12-PREREG-BEGIN -->` and `<!-- R12-PREREG-END -->`
(inclusive, UTF-8), written 2026-12-12 10:45 before any R12 run; **sha256 8321939fd159aa50b7e7022fa617cfed1b55d79ecdb0210c08e76a280578b83e**.

## Final run (seeds 3–7; coordinator go 2026-12-12)

**Freeze written 2026-12-12 12:33:26** (`results/FROZEN_CONFIG.json`, status "FROZEN (coordinator go 2026-12-12)";
sha256 of the file `8a7d0d00ffb0be484860ce6f040bd9a6a2e63f100618dcc1dcb3a9d1608d6547`). Written by
`experiments/freeze.py --freeze --n-train 1600 --n-expl 1536` (freeze.py extended before the freeze with `--freeze`:
coordinator decisions, corrected final protocol, integrity checks; its own sha256 `e9bfbe8d…3136` is in the config).
Contents: the R12 decision (warm start not adopted, primary = the six original PPO variants, ws not run on the final
seeds; K-step attribution repeated for the six original variants), N = 1600, E6 blue P-cm-M1 with exploiters
N_EXPL = 1536, final seeds 3–7, B2 thresholds fixed, sha256 of all 39 code files in `src/` and `experiments/` plus
`../common/cpu_guard.py`. Final-run estimate without ws: **21.7 job-h** (E6 7.6, E7 5.4, E4 5.3, E3 1.6, E5 1.0,
rest 0.9; held-out assumed 0.3 until the spec is read).
Integrity at the freeze: D1 sources (20 files) identical to the 04:30 baseline and to the proposed config; D2
calibration files r3_t2.json / r4_t2.json identical to the proposed config (no D2 file written by D3); R12
pre-registration block unchanged (8321939f…). No file for seeds 3–7 existed before the freeze.
From here on no frozen code file is modified; new orchestration / aggregation scripts are listed below with their
sha256.

### Held-out condition and final orchestration (written after the freeze)

Held-out spec `_coordinator/D3_heldout_spec.md`: sha256 verified (dad8802f…976de) after the freeze; implemented in
`experiments/final_heldout.py` as an evaluation condition only (H1 slow-burn, H2 decoy-switch, H3 reactive evader,
H4 FDIA pulses; O-drift observation model). Interpretations: DEVIATIONS 25. Unit check of the open-loop schedules
and of H3's switching rule passed; red effort per episode H1 58, H2 90, H3 90, H4 48 (B_red 90).
New scripts (none of the frozen files changed; sha256 at launch 12:50):
* `experiments/final_run.py` 5886c72e38af78976ddc40c64b7f6c8687d26d0d15da5f1375ed29c8777631ce
* `experiments/final_scheduler.py` 7164ffd20c2f6bff2afd8c39c3567d470fbfd3ce468a3c4ff3e58f6dfde88d3d
* `experiments/final_heldout.py` ca4de3eeb3818fbc17c6cbbaed988d59d6468c39c70a2d76198eed6ffe189516
* `experiments/final_aggregate.py`, `experiments/final_figures.py` (aggregation only; final hashes in
  `results/final_manifest.json`)
Smoke test 12:41–12:50 (development seed 0, tiny sizes, scratch directory; pipeline check only): all 23 tasks ran;
the seed-0 baselines and the first 200 E3 episodes reproduce the development files bit for bit (DEVIATIONS 24).
**Final scheduler launched 12:50:51** (`results/final_scheduler_log.txt`; 91 tasks; outputs `results/final/`).

### Final run completed (2026-12-12 21:22)

- **Run.** The scheduler finished at 21:22:17 with "failed: []" and "inline aggregate rc=0".
  - Wall clock 12:50:51–21:22:17, 8.52 h, including the 17:05 scheduler handover, the 17:13–17:20 import failure
    and the 18:14–18:30 PC reboot (DEVIATIONS 28).
  - 21.91 job-h (budget ≤ 24); the projection stayed within 20.9–25.9 job-h.
- **Results.** `results/FINAL_SUMMARY.md`, with every number traced to a `results/final_*.json`/`.csv` file. Figures
  are `figures/final_*_{en,uk}.png`.
- **Integrity** (`results/final_manifest.json`). Frozen code files changed since the freeze: none. D1 unchanged.
  FROZEN_CONFIG sha256 8a7d0d00…6547.
- **Final orchestration hashes (sha256, first 8 hex digits).** They supersede the launch-time hashes above; the full
  values are in the manifest.

  | script | sha256 |
  |---|---|
  | final_run.py | 396efb4c |
  | final_scheduler.py | de44dcbb |
  | final_heldout.py | ca4de3ee |
  | final_aggregate.py | 4d7eee91 |
  | final_figures.py | 41d71bd6 |
  | final_resume.py | 990cc13b |
  | final_resume_check.py | 23153541 |
  | final_env.py | 9effb690 |

- **Changes to my scripts after launch.** The aggregation script now also hashes the coordinator's scripts and
  reports the wall clock in the manifest. In the figures script, legends were moved so they no longer hide data
  points. Neither change affects any number.
- **Results in brief.**
  - **E4.** No PPO variant beats B1-alarm (0/5, −0.18 to −0.23). The best PPO variant (P-cm-oracle) is level with
    B2 (+0.014, CI includes 0). The causal masks beat P-scalar by +0.04–0.05 (4/5) and P-dec (5/5).
  - **E5.** Negative: the pre-registered K-step reading fails for every variant.
  - **E6.** Co-training gains +0.15–0.18 against learned reds (5/5), but the gain is unclear on the held-out reds.
  - **E7 and held-out.** Under O-drift the PPO policies beat B1-alarm and B2 (5/5). Under the standard detector they
    beat neither.
