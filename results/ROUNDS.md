# D3 — every variant tried (development data only; failures included)

Chronological. "Pilot" = untimed shared-mode probe whose numbers are not reported as results.

## Phase 1

### R1 Environment construction (pilots, 2026-12-12)
1. **Integrator restart, initial step.** h0 = 1e-4 at every epoch restart: 753 steps / 1.51 s per no-op S3
   episode (Δ = 120 s, rtol 1e-4); carrying the previous epoch's last step: 198 steps / 0.54 s; Δ = 300 s:
   348 / 0.73 s vs 136 / 0.38 s. → carried step size (stored in the checkpoint).
2. **Isolation as a step change** of λ_a / β_fdi at the epoch boundary: isolation epochs needed 400–860 steps
   (1.2–1.7 s per epoch; B2 vs S3 episode 9.0 s). **Fix:** ramp λ_a, β_fdi with the 60 s smootherstep:
   25–80 steps per isolation epoch (B2 vs S3 episode 1.7 s). Kept.
3. **atol** = {1e-3, 1e-2, 1e-1}·rtol at rtol 1e-4 (3 episodes vs rtol 1e-6 reference): max |Δs| 1.2e-5 /
   1.5e-5 / 2.9e-5, all actions identical; wall 1.75/1.53/1.23 s (B2 vs S3). → 0.1·rtol.
4. **Fast RHS** (D3 re-implementation of D1 Model.f): 106 vs 154 µs per augmented RHS call, max relative
   difference 3.8e-16 (200 states). Kept (E1 re-verifies on 500 states).
5. **Profile** (random blue vs random red, Δ = 120 s): RHS ≈ 55 % of the episode time before (4); numba not
   available; no further optimisation.
6. **Decision-epoch candidates** (single-core pilot, 3 episodes each, atol 0.1·rtol): Δ = 60/120/240/300 s →
   random-blue episodes 1.19/0.91/0.75/0.74 s; B2 vs S3 1.88/1.11/0.84/0.58 s. Formal timing in E1.

### R2 Structural ground-truth mask (src/causal.py)
1. Full dependency graph (Jacobian sparsity ∪ action incidence): transitive closure all-ones (3 × 12).
2. First-order v1 (exclude contagion c→c, cascades s→s across subsystems, Rc → F/D feedback): still all-ones —
   isolation of g changes the neighbours' compromise inflow (cut edges), so the incidence of "isolate" includes
   other groups' c.
3. First-order v2 (+ action incidence restricted to g's own assets): LAA still reaches D_G and D_W through the
   restore term (efficacy ∝ s_Rc, edge s_Rc,j → c_a of a restoring group: LAA → F_G → Rc_G → c_GOV → D_G).
4. First-order v3 (+ exclude s → c feedback): final M1 — LAA: F_G..F_W, D_C, Rc_G..Rc_W; GOV: F_G..F_W, D_G,
   Rc_G..Rc_W; PLC: F_W, D_W, Rc_W (+ cost for all). Matches the hand derivation from the equations.
   (DEVIATIONS 11.)

### R3 E1 runs
1. `e1_verification.py` first launch failed: loky workers could not unpickle references to the dynamically
   registered package `d1src`. Fix: experiment scripts reference D1 through the module `src.d1bridge`.
   Relaunch completed (114 s).
2. `e1_throughput.py` (exclusive mode): Δ ∈ {60, 120, 240, 300} s × w = 1..6, 24 episodes each. Δ = 120 s chosen
   (parameters.md).

### R4 E2 baselines
1. **Round 1** (`e2_b2_tuning_round1.csv`, `e2_baselines_round1.json`, `e2_episodes_round1.csv`, 709 s):
   B2 with harden on every alarm (n_harden = 1), grid n_iso ∈ {2, 3, never} × m_quiet ∈ {1, 2, 4}, 6 tuning
   episodes per (seed, red). Best = (never isolate, m_quiet = 4), return −1.70, on the grid edge; all nine
   configurations spent 18.2–19.7 of the 20 budget units, much of it on hardening/restoring after false alarms
   (per-epoch FPR 0.034 per group → ≈ 6 false alarms per episode). Evaluation with the round-1 choice:
   mean return B0 −1.49, B1 −0.87, B2 −1.70 (L_sum 1.49 / 0.87 / 0.78, cost 0 / 0 / 18.4) — the playbook
   lowered resilience loss below B1 but lost more to cost than it gained, i.e. worse than no defence on the
   equal-weight scalar return.
2. **Round 2** (`e2_*_round2.*`, 904 s): add n_harden (consecutive alarms before hardening) to the grid:
   n_harden ∈ {1, 2, 3} × n_iso ∈ {3, never} × m_quiet ∈ {4, 8, never}. Best: harden after 2 consecutive alarms,
   never isolate, never restore (tuning return −1.45). Evaluation: B2 return −1.44 (L_sum 0.88, cost 11.1) vs
   B0 −1.49 and B1 −0.87; against the switcher B2 is worse than no defence (−2.47 vs −2.06). Isolation and
   restore were never selected.
3. **Action economics probe → cost recalibration** (`experiments/e2_action_calibration.py`,
   `e2_action_calibration.json/.csv`; paired counterfactuals of one action vs no-op, gain to the episode end,
   3 dev seeds). Gains in summed resilience reward (mean over seeds, LAA / GOV / PLC):
   during an S3 campaign harden 0.415 / 0.182 / 0.136, isolate (one epoch) 0.054 / 0.021 / 0.014,
   restore 0.029 / 0.014 / 0.008; after the campaign all |gain| ≤ 0.006 (isolate negative).
   With costs 2 / 0.25 per min / 1 (cost/B_blue = 0.10 / 0.025 / 0.05) restore had negative net value in every
   state and isolate was positive only for LAA. Criterion (stated before choosing): every action type positive for
   at least one group during a campaign, negative without a campaign. Halved costs (1 / 0.125 per min / 0.5)
   meet it (restore LAA +0.004, isolate +0.042 / +0.008 / +0.002 during; all negative after); B_blue = 20 kept.
   Pilot probe with k_iso ∈ {3e-4, 1e-4, 0} (dev seed 0, S3): isolation gain changes by ≤ 0.004 → k_iso kept.
   Finding: restore has little value in this twin because compromise self-clears quickly after a campaign
   (all p0 above D1's epidemic threshold 0.387).
4. **Round 3** (current `e2_*` files): round-3 costs; grid n_harden ∈ {1, 2, 3} × n_iso ∈ {2, 3, never} ×
   m_quiet ∈ {4, 8, never}. 1 362 s. Best: harden on every alarm, never isolate, never restore (tuning return
   −1.17; the best configuration with isolation −1.34, with restoration −1.26). Evaluation: B2 return −1.16
   (L_sum 0.71, cost 9.0) vs B0 −1.49, B1 −0.87. Kept as B2.

### R5 E3 causal discovery
1. Smoke test (4 episodes, 49 permutations, 1 oracle state) before launch: pipeline OK.
2. **Main run as specified** (seeds 0, 1, 2 as separate jobs, ≈ 20 min each): 800 interventional episodes per
   seed, randomisation test (1999 permutations, FWL residualisation on other groups' actions, deficits and red
   pressure), BH q = 0.05, W ∈ {1, 5, 10, 20}; oracle: 50 states, exact paired re-simulation (W = 10).
   Result: significance masks grow with n (16.0 → 25.0 of 36 edges, n = 50 → 800, W = 10) and SHD to the
   structural M1 does not fall (6.5 → 8.7); the oracle significance mask keeps 33/34/33 of 36 entries, i.e. the
   total-effect mask of this strongly connected twin is nearly full (SHD learned-vs-oracle 17.8 → 9.0).
3. **Post hoc (after inspecting seeds 0–1):** relevance filter — keep an edge only if its effect is ≥ τ times the
   largest effect of the same action group (oracle: mean paired effect; learned: FWL least-squares effect),
   τ ∈ {0.01, 0.02, 0.05, 0.1}. At τ = 0.05 the oracle relevance mask keeps 13/14/14 of 36 entries (the same
   13 in all seeds, plus GOV → D_G in seeds 1–2: relative effect 0.041 / 0.103 / 0.106) and the filtered learned
   mask matches it within SHD 2.8 / 2.1 / 1.3 / 2.0 / 2.7 (n = 50 … 800). τ = 0.1: SHD 0.7–1.8, 12–13 edges.
   τ = 0.05 preferred (keeps more edges; a missing edge removes credit from the policy head, an extra weak edge
   only adds variance). `e3_posthoc_relevance.csv`, `e3_causal_discovery.json → posthoc_relevance`.

## Phase 2 (development seeds 0–2; coordinator go 2026-12-12)

### R6 Shared PPO hyper-parameters (seed-0 pilot with P-scalar and P-dec; `results/e4_pilot*/`)
Fixed throughout: γ 0.99, GAE λ 0.95, clip 0.2, 4 epochs × 4 minibatches, entropy 0.01, value lr 1e-3,
grad-norm 0.5, batch 16 episodes, reward scale ×10 for the critics, MLP 64-64 (tanh). Training reds uniform
over the development reds; D2-refined alarms. Last-10-iteration training return at the checkpoint:
1. **Setting 1** (lr_pi 3e-4, uniform initial policy): uniform exploration attempts ≈ 130 actions per episode
   and exhausts the 20-unit budget in the first epochs; KL per update ≈ 1e-4; P-scalar −1.96 at 800 episodes
   (cost 20), P-dec −1.94 at 400. Stopped (P-dec at 480, P-scalar at 800 episodes).
2. **Setting 2** (lr_pi 1e-3, initial no-op logit bias 2 → P(no-op) 0.71 per group): P-scalar −1.31 at 800
   (cost 7.6); P-dec −1.90 at 400 (still budget-exhausting). Stopped (P-scalar 800, P-dec 480 episodes).
3. **Setting 3** (lr_pi 1e-3, no-op bias 4 → P(no-op) 0.95): P-scalar −1.26 at 800 (cost 3.8), P-dec −1.30 at
   400; 6.1 s per iteration vs 8.6 s (fewer isolation epochs to integrate). **Adopted** for all variants
   (the pilot runs of setting 3 are the seed-0 main runs of P-scalar and P-dec: training is deterministic
   given the seed, so a run of N episodes equals the first N episodes of the pilot).

### R7 Training budget (seed-0 pilot, setting 3; mean training return per 400-episode block, ± s.e. ≈ 0.02)
| episodes | 0–400 | –800 | –1200 | –1600 | –2000 | –2400 | –2800 | –3200 |
|---|---|---|---|---|---|---|---|---|
| P-scalar return | −1.537 | −1.269 | −1.240 | −1.216 | −1.169 | −1.144 | −1.131 | −1.105 |
| P-scalar L_sum | 1.170 | 1.037 | 0.998 | 0.946 | 0.964 | 0.966 | 0.985 | 0.913 |
| P-scalar cost | 7.34 | 4.63 | 4.84 | 5.39 | 4.10 | 3.56 | 2.92 | 3.85 |
| P-dec return | −1.522 | −1.273 | −1.231 | −1.234 | −1.202 | −1.168 | −1.159 | −1.140 |
| P-dec L_sum | 1.255 | 1.036 | 1.015 | 1.038 | 0.999 | 0.958 | 0.964 | 0.930 |
| P-dec cost | 5.34 | 4.75 | 4.33 | 3.92 | 4.06 | 4.20 | 3.91 | 4.19 |

Choice: **N = 1600 episodes** for every variant and seed. Honest reading of the curves: the fast phase ends at
≈ 800 episodes for both variants; between 800 and 1600 both are nearly flat (P-dec −1.231 → −1.234), but both
improve again slowly to 3200 (≈ +0.03 per 400 episodes; P-scalar −1.216 → −1.105, P-dec −1.234 → −1.140),
so the curves have **not** flattened by 3200. N = 1600 is therefore partly a budget-driven choice: 18 E4 runs plus
12 E7 retraining runs at N = 3200 (≈ 20 min each with 3 concurrent jobs) would need ≈ 10 h of job time for these
two experiments alone. The two reference variants improve at the same rate, so the P-scalar vs P-dec comparison
at 1600 is not obviously biased; this is checked on the evaluation set with the pilot checkpoints at 800/1600/
2400/3200 episodes (`e4_pilot_eval.csv`). Logged as DEVIATIONS 16, with N = 3200 proposed as an alternative for the
final run.
The seed-0 pilot runs continued to 3200 episodes (full curves: `e4_pilot_curves.csv`, figure `e4_pilot_curves`);
their 1600-episode checkpoints are the seed-0 main runs of P-scalar and P-dec, and the P-cm-M1 seed-0 run
(launched for 3200 before the choice) was stopped after its 1600-episode checkpoint and promoted the same way
(identical to a 1600-episode run: training is deterministic, no schedule depends on the total length, and the
checkpoint is taken after the 100th update).

### R8 Masks entering E4 (coordinator decision)
τ = 0.05 (relevance filter) was chosen at development time after the first E3 pass (R5 item 3, post hoc label
kept on that analysis); τ and n = 200 are frozen with the rest. Masks per seed (12 resilience channels; cost column
always 1): P-cm-M1 21/36; P-cm-learned 13/16/13 (seeds 0/1/2); P-cm-oracle 13/14/14. Full reachability (all
ones) equals P-dec and is not run separately.

### R9 E6 attempt 1 (failure of the red learner's training length; kept in `results/e6_attempt1/`)
Blue = P-cm-M1 (E4 rule). R = 2 rounds, N_RED = 256 red episodes per round (16 PPO updates, warm-started),
N_BLUE = 320, control blue 640, exploiters 256 episodes (red_1 used as the exploiter of blue_E4). The red learning
curves show the same initial dip as the blue curves (ROUNDS R7): in round 1 the red return falls (seed 1:
0.51 → 0.41, seed 2: 0.65 → 0.53) while the red mainly cuts its effort (≈ 78 → 40 of B_red = 90); it rises again
only in round 2 (seed 1: 0.35 → 0.52, seed 2: 0.60 → 0.73). The exploiters (256 episodes from scratch) ended
inside the dip. Results of attempt 1 (seed means of the evaluation return; dev = development reds):
blue_E4 / blue_ctrl / blue_co vs dev −1.118 / −1.105 / −1.118; vs learned_final −1.191 / −1.230 / −1.121;
vs exploiter_E4 −1.183 / −1.188 / −1.107. Co-training helps against learned reds by ≈ 0.07–0.11 and costs nothing
on the development reds, but the learned reds are weak (comparable to the random red), so the test is not
informative. **Attempt 2:** N_RED = 768 per round (48 updates), fresh exploiters of 768 episodes for all three
blues (equal budget; no reuse of red_1), everything else unchanged.

### R10 B1 comparators (coordinator note on the E4 table)
B1 drives α_a from the true per-asset compromise c_a: an oracle-informed rule, continuous and per asset, not
observable by any blue policy (now stated in PROGRESS and in every figure legend that shows B1). Added
(`experiments/e2_b1_alarm.py`; `src/twin.py` gained optional `alpha_drive` / `alpha_mask`, default None = D1 rule,
unchanged arithmetic; Jacobian verified against finite differences, max error 2e-12 in the α rows):
* **B1-alarm**: same α dynamics (η_on, p_max) driven by the per-group alarm of the previous epoch for the managed
  groups' assets, no adaptive protection elsewhere; evaluated under all five E7 observation models.
* **B1-managed**: D1's c-driven rule restricted to the managed groups (separates scope from information).
Both priced with B1's imputed cost. In E7 the best E4 variant under the perfect observation model is reported
next to B1, B1-imputed, B1-managed, B1-alarm and B2 (`e7_detector.json → perfect_information_comparison`).

### Incident (08:05)
Restarting the job scheduler (to add the B1-alarm task and E6 attempt 2) also terminated its three running
child jobs (E7 retraining none / D2-original / perfect, seed 0, ≈ 3–8 min each). They are rerun from scratch by
the new scheduler (deterministic; no result affected; ≈ 15 job-minutes lost). The scheduler now recognises jobs
started by a previous instance.

### Technical rerun after the session restart (≈ 09:30)
The Claude Code session restarted at ≈ 09:30 and terminated every background job. Inventory at 09:31: complete
and kept — E4 (all), E5 parts P-scalar/P-dec and P-cm-M1/P-cm-learned (210 samples each), E6 attempt 2 (3 seeds ×
540 evaluation rows, logs, policies, aggregate), E7 retraining none / D2-original / perfect for seed 0 (1600
episodes each). Interrupted, no output written (the E7 trainer writes only at the end): E7 D2-refined-drift seed 0
(at 880 of 1600 episodes), none seed 1 (480), D2-original seed 1 (400); their logs are kept in
`results/logs_interrupted_0930/`. Not yet started: E5 part P-cm-oracle/P-tucker, B1-alarm, pilot evaluation,
9 E7 retraining runs, E7 evaluation. No stale lock files of mine were left (`research/.locks` held only the
history). All missing jobs were relaunched unchanged at 09:33 (same seeds, streams and code; deterministic, so
the results are identical by construction to an uninterrupted run).

### R11 Training length for the final run (coordinator: choose N from `e4_pilot_eval.csv` against the final budget)
Seed-0 pilot checkpoints on the E4 evaluation set (20 episodes × 5 development reds, paired; ± = s.e. of the
paired episode differences):

| checkpoint | 800 | 1600 | 2400 | 3200 |
|---|---|---|---|---|
| P-scalar return | −1.245 | −1.146 | −1.128 | −1.109 |
| P-dec return | −1.254 | −1.195 | −1.155 | −1.188 |
| P-scalar − P-dec | +0.009 ± 0.012 | +0.049 ± 0.012 | +0.027 ± 0.011 | +0.079 ± 0.015 |

Gain over 1600: P-scalar +0.018 ± 0.011 (2400), +0.037 ± 0.010 (3200); P-dec +0.040 ± 0.011 (2400),
+0.007 ± 0.013 (3200), i.e. not monotone for P-dec. Between 800 and 1600 both gain ≈ 0.06–0.10; beyond 1600 the
evaluation gains are ≤ 0.04, below the mask effect seen in E4 (+0.04 to +0.06) and of the order of the seed-to-seed
spread (≈ 0.1). The sign of P-scalar − P-dec is the same at 1600, 2400 and 3200.
Final-run cost (measured ≈ 0.375 s per training episode per job with 2 workers): E4 = 6 variants × 5 seeds × N
and E7 retraining = 4 models × 5 seeds × N (+ the held-out condition): N = 1600 → ≈ 5.0 + 3.3 job-h; N = 3200 →
≈ 10.0 + 6.7 job-h; E6 (≈ 1 h per seed, independent of N), E3 on the final seeds (≈ 0.35 h per seed), E5 and the
evaluations add ≈ 8 job-h either way. Total ≈ 17 job-h (≈ 6 h wall with 3 jobs) at N = 1600 vs ≈ 26 job-h
(≈ 9 h wall) at N = 3200.
**Proposal: N = 1600** (as in development). The extra 1600 episodes buy ≤ 0.04 per variant on seed 0, not
consistently, at +9 job-hours; E6/E7 were configured at 1600. The comparison is reported as a fixed-budget
comparison ("after 1600 episodes"), and the slow late improvement is stated as a limitation. Alternative if the
coordinator prefers convergence over budget: N = 2400 (+4.5 job-h), where both reference variants are better than
at 1600 on the evaluation set.
<!-- R12-PREREG-BEGIN -->
### R12 Pre-registration: bounded refinement round (coordinator decision; written before any R12 run)
Development seeds 0–2 only; seeds 3–7 and the sealed held-out spec are not touched. Both the original and the
refined variants are reported either way. Budget ≤ 6 job-h and ≤ 2.5 h wall (estimate: (a) ≈ 3.3 job-h,
(b) ≈ 0.5 job-h); if (a) + (b) would exceed it, (b) is run for P-cm-M1 and P-scalar only, and this is stated.

**(a) Warm start from the observable rule.**
- Teacher. B1-alarm acts on the continuous protection state α, which is outside the blue's action set
  {no-op, harden, isolate, restore}, so its actions cannot be cloned literally (flagged as ill-posed as worded).
  Teacher = the projection of B1-alarm onto the blue action set: per group g, harden if the group's alarm of the
  previous epoch is on and no hardening is active (harden_left_g = 0), otherwise no-op. This equals the selected
  B2 playbook (n_harden = 1, n_iso = never, m_quiet = never; E4 return −1.165). It uses observables only; B1
  (true c_a) is not used.
- BC data: 160 teacher episodes per seed, stream "train", episode indices 900000–900159 (disjoint from all PPO
  training episodes), reds drawn uniformly from the development reds (rng [seed, 79]), D2-refined alarms; labels
  = executed teacher actions; inputs = the blue's 25-dim observation.
- BC actor: the variants' actor architecture and initial weights (net seed 1000 + seed); cross-entropy over the
  3 heads with label smoothing 0.05; Adam lr 1e-3, 20 epochs, minibatch 512. The BC actor is the same for all
  variants of a seed. Critic warm start: the variant's critic heads regressed on the discounted (γ = 0.99) head
  returns of the teacher data (reward scale ×10), Adam lr 1e-3, 50 epochs. No no-op bias.
- PPO: unchanged (shared hyper-parameters, N = 1600 episodes, the same training episode indices and red sampler as
  E4) from the BC actor and critic.
- Variants: P-scalar-ws, P-dec-ws, P-cm-M1-ws, P-cm-learned-ws, P-cm-oracle-ws (masks as in E4). Evaluation as in
  E4 (stream "eval", 20 episodes × 5 development reds × 3 seeds, paired with E4 and the baselines), plus the
  BC-only actor of each seed.
- Adoption rule: the ws variants become the primary RL variants of the final run if P-cm-M1-ws seed-mean
  evaluation return ≥ B1-alarm − 0.02 = −0.980 (B1-alarm under D2-refined: −0.960), or if P-cm-M1-ws − P-cm-M1 ≥
  0.05 in 3/3 seeds. Otherwise the original variants stay primary and ws is a secondary result.
- Secondary contrast: P-cm-M1-ws vs P-scalar-ws and vs P-dec-ws (paired seed-level differences, k/3).

**(b) E5 at a measurable horizon (K-step attribution).**
- Samples: the E5 sample plan extended to 100 states per variant and seed (the first 70 are E5's), stream 4;
  variants: the six E4 variants and the five ws variants. For each sample both branches (a, a′ = a with one
  group's action changed) are re-simulated with common random numbers to the episode end; per-epoch per-channel
  rewards and the branch observations are stored.
- Horizons H ∈ {5, 15} epochs (10, 30 min); windows truncated at the episode end (terminal value 0).
- Primary quantities (critic only; no realized reward after the decision epoch):
  truth_H,c = Σ_{t=1..H−1} γ^t Δr_c(k0 + t);  pred_H,c = γ ΔV_c(o_{k0+1}) − γ^H ΔV_c(o_{k0+H})
  (Δ = branch a − branch a′; V_c as in E5: 13 value heads; P-tucker V = V_lat Uᵀ; P-scalar post hoc 13-head
  critic fitted on its own last training data, as in E5).
- Secondary: tail Σ_{t≥H} γ^t Δr_c vs γ^H ΔV_c(o_{k0+H}); full H-step advantage difference
  Σ_{t<H} γ^t Δr_c + γ^H ΔV_c(o_{k0+H}) vs the full discounted effect (contains realized rewards; reported only).
- Metrics per sample over the 12 resilience channels: Spearman ρ, sign agreement (|truth| > 1e-6), top-channel
  hit (chance 1/12); null samples (no channel above 1e-6) excluded; seed-level means; also by action class of the
  change (harden / isolate / restore vs no-op; other pairs).
- SNR per channel and horizon: RMS over samples of truth_H,c divided by the SD over samples of the branch-a window
  return Σ_{t=1..H−1} γ^t r_c; critic error ratio RMS(pred − truth) / RMS(truth).
- Reading: attributions are "informative" if top-channel hit ≥ 2× chance (≥ 1/6) and ρ ≥ 0.3 in 3/3 seeds
  (seed-level means of the primary quantities) for at least one variant at one horizon; otherwise E5 stays a
  negative result, reported with the SNR explanation. The one-epoch E5 is kept unchanged.

**After R12:** FROZEN_CONFIG.json updated (code hashes, primary variants by the rule above, N = 1600); final E6
exploiters trained for 1536 episodes if the final-run estimate stays ≤ 24 job-h, else 768 with the limitation
stated.
<!-- R12-PREREG-END -->

### R12 outcome and coordinator decision before the final run (2026-12-12 12:45; development seeds only)
The R12 pre-registration hash was re-checked: 8321939f…; it is unchanged.

**(a) Warm start: not adopted.**
- Rule 1: P-cm-M1-ws −1.095 < −0.980 (B1-alarm −0.960 − 0.02).
- Rule 2: P-cm-M1-ws − P-cm-M1 = +0.023 / +0.056 / −0.009 per seed, not ≥ 0.05 in 3/3.
- The original six variants stay primary.
- The warm start improved every variant a little:
  - ws − original: P-scalar +0.045 (2/3), P-dec +0.030 (3/3), P-cm-M1 +0.023 (2/3), P-cm-learned +0.022 (3/3), P-cm-oracle +0.007 (1/3);
  - P-cm-M1-ws beats P-dec-ws by +0.054 (3/3) and P-scalar-ws by +0.025 (2/3).
- The BC-only actor reached −1.428, worse than its teacher B2 (−1.165): harden recall was 0.64–0.71 on a 5 % action share.
- These are reported as a secondary result on development seeds (R12) and are NOT repeated on the final seeds.

**(b) K-step attribution: not informative.** For every variant at H = 5 and H = 15, top-channel hit and Spearman ρ fail in at least one of three seeds. E5 stays a negative result, explained by low SNR:
- median per-channel SNR is 0.07–0.08 at H = 5 and 0.14–0.15 at H = 15;
- the median critic error ratio is 4–40.

The secondary full H-step advantage, which contains realized rewards, correlates (ρ ≈ 0.53–0.55 at H = 15), but only because realized rewards dominate it. It is reported only.

**Final run**:
- frozen code plus orchestration and aggregation scripts;
- seeds 3–7; N = 1600; the six original PPO variants;
- E5 one-epoch plus the K-step attribution for the six original variants;
- E6 blue P-cm-M1 with exploiters at 1536 episodes, because the final-run estimate without ws is 21.7 job-h ≤ 24;
- E7 with the five observation models plus the sealed held-out condition: `_coordinator/D3_heldout_spec.md`, sha256 dad8802f…, verified unchanged at 12:45.
