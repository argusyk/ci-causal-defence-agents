# D3 final run: summary (seeds 3–7)

This page reports the results only; it is not the paper. Each number below comes from a file in `results/`, and the
file is named in the heading of the section or next to the number. The statistics follow the protocol fixed in the frozen configuration before the final run
(`FROZEN_CONFIG.json` → `final_protocol`; computed by `experiments/final_aggregate.py`).

- **Unit.** One seed is one environment draw plus one training seed. A policy's value on a seed is its mean return
  over the evaluation episodes: 20 per red, stream eval, with common random numbers across all policies.
- **Paired difference** d_s = value(a) − value(b) on seed s. For returns, d > 0 means a is better. For losses and
  costs, d > 0 means a is higher.
- **Each comparison reports:**
  - the mean d;
  - an exact bootstrap 95 % CI over seeds (all 5^5 ordered resamples, 2.5/97.5 percentiles);
  - k/5, the number of seeds with d > 0;
  - an exact two-sided sign-flip p over 32 patterns.
- **What the p-values can show.** The smallest attainable p is 0.0625. With 5 seeds no comparison can reach p < 0.05,
  so every interval below is descriptive.
- **Returns.** Return = −(sum of the 12 resilience-loss channels) − cost. It is about −1 per episode and higher is
  better.

## 0. Provenance and integrity

- **Freeze.** `results/FROZEN_CONFIG.json` has status "FROZEN (coordinator go 2026-12-12)", written 12:33:26, file
  sha256 `8a7d0d00ffb0be484860ce6f040bd9a6a2e63f100618dcc1dcb3a9d1608d6547`.
  - It hashes 39 code files.
  - D1 matched its 20-file baseline, and the D2 r3/r4 files and the hash-committed R12 block (sha `8321939f…`) were
    unchanged.
  - No seed 3–7 output existed before the freeze.
- **Manifest.** `results/final_manifest.json` (written after the run) records:
  - frozen code files changed since the freeze: none (`frozen_code_files_changed_since_freeze: []`);
  - D1 unchanged: true;
  - sha256 of every orchestration and aggregation script (`final_*.py`, `start_final_detached.*`) and of every
    `final_*` output.
- **Held-out condition.** It was read from `_coordinator/D3_heldout_spec.md` (sha256
  `dad8802f951cd41b77da0a77ab07e4a4368cd1c2d41e6a4d55122ec072f976de`, verified before implementation) and
  implemented in `experiments/final_heldout.py`.
  - It was used for evaluation only: no tuning or selection was done on it.
  - Interpretations (a)–(f) are in DEVIATIONS item 25.
- **Seeds.** Every row uses the final seeds 3–7. The development values quoted for reference are from seeds 0–2
  (`final_e4.json` → `development_reference`).

## 1. E3: causal masks (`final_e3.json`, `final_e3_discovery.csv`)

| seed | M1 (structural) | learned (n = 200, BH q 0.05, τ_rel 0.05) | oracle, relevance-filtered | oracle, significance only | SHD learned vs M1 | SHD learned vs oracle-rel |
|---|---|---|---|---|---|---|
| 3 | 21 | 13 | 19 | 35 | 8 | 6 |
| 4 | 21 | 14 | 17 | 36 | 9 | 3 |
| 5 | 21 | 14 | 16 | 36 | 9 | 2 |
| 6 | 21 | 16 | 12 | 32 | 9 | 4 |
| 7 | 21 | 14 | 12 | 26 | 9 | 2 |

- **Learned mask vs M1.** The learned masks are sparse and precise: precision 0.88–1.00 and recall 0.62–0.67
  against M1.
- **Learned mask vs the relevance-filtered oracle.** Mean SHD is 3.4; per seed it is 2–6.
- **More data, more edges.** With more interventional data the unfiltered discovery finds more edges: 25.6 at
  n = 800, SHD vs M1 8.2.
- **M1** is identical on all seeds.

## 2. E4: return of the six PPO variants and the baselines on the development reds

Sources: `final_e4_table.csv`, `final_e4_paired.csv`, `final_e4.json`.

| policy | mean return [95 % CI] | min…max over seeds | Σ L | cost |
|---|---|---|---|---|
| B1 (oracle-informed, not observable) | −0.882 [−0.909, −0.855] | −0.928…−0.837 | 0.882 | 0 |
| **B1-alarm** (observable alarm rule) | **−0.969** [−1.015, −0.924] | −1.034…−0.889 | 0.724 | 4.90 |
| B1-imputed | −1.021 [−1.058, −0.989] | | 0.882 | 2.77 |
| B1-managed | −1.021 [−1.058, −0.989] | | 0.883 | 2.77 |
| P-cm-oracle (rank 1 of the PPO variants) | −1.150 [−1.207, −1.093] | −1.234…−1.048 | 1.028 | 2.44 |
| P-cm-M1 (2) | −1.151 [−1.219, −1.087] | −1.265…−1.073 | 0.982 | 3.38 |
| P-cm-learned (3) | −1.158 [−1.226, −1.092] | −1.277…−1.054 | 1.017 | 2.82 |
| **B2** (fixed playbook) | **−1.163** [−1.236, −1.091] | −1.253…−1.033 | 0.706 | 9.14 |
| P-tucker (4) | −1.170 [−1.233, −1.114] | −1.281…−1.073 | 1.034 | 2.73 |
| P-scalar (5) | −1.197 [−1.238, −1.159] | −1.269…−1.131 | 0.989 | 4.14 |
| P-dec (6) | −1.200 [−1.257, −1.139] | −1.291…−1.105 | 0.948 | 5.03 |
| B0 (no defence) | −1.500 [−1.602, −1.403] | | 1.500 | 0 |

### Paired differences in return

From `final_e4_paired.csv`; d > 0 means the first policy is better.

| comparison | mean d [95 % CI] | k/5 |
|---|---|---|
| P-cm-oracle − B1-alarm | −0.181 [−0.193, −0.168] | 0/5 |
| P-cm-M1 − B1-alarm | −0.182 [−0.208, −0.157] | 0/5 |
| P-cm-learned − B1-alarm | −0.189 [−0.218, −0.164] | 0/5 |
| P-tucker − B1-alarm | −0.201 [−0.226, −0.181] | 0/5 |
| P-scalar − B1-alarm | −0.227 [−0.255, −0.200] | 0/5 |
| P-dec − B1-alarm | −0.230 [−0.251, −0.210] | 0/5 |
| P-cm-oracle − B2 | +0.014 [−0.007, +0.034] | 3/5 |
| P-cm-M1 − B2 | +0.012 [−0.019, +0.042] | 3/5 |
| P-cm-learned − B2 | +0.006 [−0.018, +0.030] | 3/5 |
| P-tucker − B2 | −0.007 [−0.037, +0.032] | 2/5 |
| P-scalar − B2 | −0.033 [−0.091, +0.013] | 1/5 |
| P-dec − B2 | −0.036 [−0.059, −0.009] | 1/5 |
| P-cm-M1 − P-scalar | +0.045 [+0.010, +0.081] | 4/5 |
| P-cm-learned − P-scalar | +0.039 [+0.009, +0.080] | 4/5 |
| P-cm-oracle − P-scalar | +0.047 [+0.011, +0.089] | 4/5 |
| P-tucker − P-scalar | +0.027 [−0.006, +0.063] | 3/5 |
| P-cm-M1 / -learned / -oracle − P-dec | +0.048 / +0.042 / +0.050 (all CIs > 0) | 5/5 each |
| P-scalar − P-dec | +0.003 [−0.032, +0.024] | 4/5 |
| P-cm-learned − P-cm-M1 | −0.007 [−0.027, +0.012] | 2/5 |
| P-cm-oracle − P-cm-M1 | +0.002 [−0.019, +0.022] | 2/5 |
| B1-alarm − B2 | +0.194 [+0.163, +0.221] | 5/5 |

- **Losses and costs.** The PPO policies trade higher resilience loss for lower action cost (`final_e4.json` →
  `paired_L_sum`, `paired_cost`). P-cm-M1 against B1-alarm: Σ L +0.258, cost −1.52. Against B2: Σ L +0.276,
  cost −5.76.
- **Per red** (`final_e4.json` → `return_by_red`):
  - the causal PPO variants beat B2 on S1 and switcher;
  - they are about equal on random;
  - they lose on S2 and S3.
- **Development reference (seeds 0–2).** B1-alarm −0.960, B2 −1.165, P-cm-M1 −1.118, P-scalar −1.165.
  - The final-seed baselines reproduce these within 0.01.
  - Every PPO variant is 0.02–0.03 lower on the final seeds. As a result the margin of P-cm-M1 over B2 shrinks from
    +0.047 (development) to +0.012 (final).

## 3. E5: attribution (`final_e5.json`, `final_e5.csv`, `final_e5_samples.csv`, `final_kstep_samples.csv`)

### One-epoch attribution

- **Setup.** 70 samples per variant and seed. The attribution is the critic's TD advantage difference per channel,
  compared with the true one-epoch effect over the 12 resilience channels.
- **Seed-level means [95 % CI]** (`final_e5.csv`; `final_e5.json` → `one_epoch`). Chance is ρ 0, sign 0.5 and
  top-channel hit 1/12 = 0.083.

| variant | Spearman ρ | sign agreement | top-channel hit |
|---|---|---|---|
| P-scalar | 0.075 [0.004, 0.147] | 0.588 [0.571, 0.605] | 0.133 [0.110, 0.157] |
| P-dec | 0.094 [0.028, 0.160] | 0.540 [0.512, 0.566] | 0.155 [0.126, 0.189] |
| P-cm-M1 | −0.011 [−0.067, 0.046] | 0.551 [0.526, 0.578] | 0.130 [0.076, 0.187] |
| P-cm-learned | 0.096 [0.016, 0.167] | 0.565 [0.540, 0.598] | 0.190 [0.146, 0.233] |
| P-cm-oracle | 0.071 [−0.018, 0.160] | 0.559 [0.541, 0.576] | 0.161 [0.102, 0.227] |
| P-tucker | 0.037 [−0.000, 0.066] | 0.578 [0.521, 0.642] | 0.123 [0.079, 0.201] |

- **Agreement with the true effects is barely above chance.**
- **Causal masking does not make the per-channel critics more faithful** (`final_e5.json` → `one_epoch.vs_P_scalar`):
  - P-cm-M1 − P-scalar in ρ is −0.086 [−0.140, −0.017], 1/5;
  - P-cm-learned − P-scalar in top-channel hit is +0.056 [+0.012, +0.103], 4/5;
  - every other difference has a CI that includes 0.
- **Diagnostics** (`final_e5.json` → `one_epoch.diagnostics`):
  - the median absolute true one-epoch effect per channel is 0, so most channels do not move within one epoch;
  - the predicted attribution vector is 8–13× the norm of the true one.

### K-step attribution

- **Setup.** This is the R12 b protocol: 100 samples per variant and seed, H ∈ {5, 15}, primary critic-only
  quantities. Sources: `final_e5.json` → `kstep`; `final_kstep_samples.csv`.
- **Reading rule (fixed in the frozen configuration before the final run).** Attributions count as informative only if, for at least one variant at one horizon,
  the top-channel hit is ≥ 1/6 and ρ ≥ 0.3 in all 5 seeds.
- **Result: not met.** No variant passes in even one seed: `n_seeds_pass` is 0 in all 12 variant × horizon cells,
  and `attributions_informative` is false.
- **Seed-level values:**
  - ρ ranges from −0.112 (P-tucker, H = 5) to +0.031 (P-cm-learned, H = 15);
  - top-channel hit ranges from 0.098 to 0.172.
- **Why: low signal-to-noise ratio.**

  | horizon | median per-channel SNR | median critic error ratio |
  |---|---|---|
  | H = 5 | 0.067–0.080 | 22–39 |
  | H = 15 | 0.127–0.168 | 3.8–7.7 |

  The SNR is the RMS of the true K-step effect divided by the SD of the window return. The critic error ratio is
  RMS(pred − truth) / RMS(truth).
- **Null samples** (no channel above 1e-6) were excluded: 132–144 of 500 per variant at H = 5 and 117–124 at H = 15.
- **Conclusion.** E5 stays a negative result, as on the development seeds (R12 b).

## 4. E6: adversarial robustness of P-cm-M1 (`final_e6.json`, `final_e6_table.csv`, `final_e6_paired.csv`)

### Setup

- R = 2 rounds, with 768 red episodes and 320 blue episodes per round.
- Exploiters are trained for 1536 episodes against each frozen blue.
- The blue policies are:
  - blue_E4, the E4 P-cm-M1 policy;
  - blue_ctrl, trained for 640 more episodes against the development reds;
  - blue_co, co-trained with a pool that is half learned reds.
- Red learning: in 11 of 15 exploiters the mean red reward over the last 5 updates is above that over the first 5.

| red class | blue_E4 | blue_ctrl | blue_co | blue_co − blue_E4 [CI], k/5 | blue_co − blue_ctrl [CI], k/5 |
|---|---|---|---|---|---|
| development reds | −1.151 | −1.138 | −1.152 | −0.001 [−0.012, +0.011], 2/5 | −0.014 [−0.043, +0.023], 1/5 |
| final learned red | −1.722 | −1.739 | −1.553 | +0.170 [+0.078, +0.264], 5/5 | +0.186 [+0.073, +0.309], 5/5 |
| exploiter of blue_E4 | −1.465 | −1.460 | −1.283 | +0.181 [+0.084, +0.293], 5/5 | +0.176 [+0.111, +0.241], 5/5 |
| exploiter of blue_ctrl | −1.597 | −1.658 | −1.415 | +0.182 [+0.072, +0.292], 5/5 | +0.243 [+0.080, +0.481], 5/5 |
| exploiter of blue_co | −1.532 | −1.513 | −1.378 | +0.153 [+0.077, +0.259], 5/5 | +0.135 [+0.076, +0.197], 5/5 |
| held-out H1–H4 (standard detector) | −1.491 | −1.507 | −1.476 | +0.015 [−0.008, +0.037], 3/5 | +0.031 [+0.004, +0.072], 4/5 |
| H1 slow burn | −1.504 | −1.515 | −1.429 | +0.074 [+0.042, +0.103], 5/5 | +0.085 [+0.043, +0.155], 5/5 |
| H2 decoy switch | −1.843 | −1.853 | −1.812 | +0.031 [−0.024, +0.091], 3/5 | +0.041 [−0.003, +0.093], 4/5 |
| H3 reactive evader | −1.788 | −1.776 | −1.803 | −0.015 [−0.078, +0.049], 3/5 | −0.027 [−0.115, +0.071], 2/5 |
| H4 FDIA pulses | −0.828 | −0.884 | −0.860 | −0.032 [−0.055, −0.008], 2/5 | +0.024 [−0.036, +0.119], 2/5 |

- **Learned adversaries.** Every learned adversary, including the exploiters trained against blue_co, lowers the
  return of P-cm-M1 by 0.31–0.57 from −1.151.
- **Co-training against learned reds.** Co-training recovers 0.15–0.18 against them in 5/5 seeds. The final-round
  red is in-sample for blue_co, but the exploiters of blue_co are not.
- **Extra training on the development reds** (blue_ctrl) changes nothing against any class.
- **Held-out reds.** The co-training gain does not clearly carry over: it is +0.015 overall, CI includes 0. It
  holds on H1 only, is null on H2 and H3, and is slightly negative on H4 (−0.032, 2/5).

## 5. E7: detector models (`final_e7.json`, `final_e7_table.csv`, `final_e7_paired.csv`)

P-cm-M1 was retrained under each observation model ("own"). The E4 policy, trained under d2_refined, is called the
"refined policy".

| observation model | own policy | refined policy | B2 | B1-alarm |
|---|---|---|---|---|
| none | −1.194 | −1.343 | −1.500 | −1.500 |
| d2_original | −1.220 | −1.236 | −1.388 | −1.370 |
| d2_refined (default) | −1.151 | −1.151 | −1.163 | −0.969 |
| perfect | −1.110 | −1.124 | −1.017 | −0.874 |
| d2_refined_drift | −1.185 | −1.192 | −1.362 | −1.041 |
| held-out O-drift | — | −1.232 | −1.406 | −1.288 |

### Value of the detector for a policy trained under it (own policy − own policy under "none")

| detector | mean d [CI] | k/5 | reading |
|---|---|---|---|
| d2_original | −0.026 [−0.078, +0.026] | 3/5 | null |
| d2_refined | +0.042 [+0.012, +0.073] | 5/5 | |
| perfect | +0.083 [+0.032, +0.134] | 5/5 | |
| d2_refined_drift | +0.009 [−0.021, +0.041] | 2/5 | null |

### Other comparisons

- **Transfer.** Retraining matters only when there is no detector: own − refined policy under "none" is +0.150
  [+0.028, +0.271], 5/5. Under every other model the difference is null.
- **Perfect information.** P-cm-M1 stays below both rule baselines:
  - own − B1-alarm is −0.237 [−0.284, −0.179], 0/5;
  - own − B2 is −0.093 [−0.113, −0.062], 0/5.
- **Held-out O-drift (development reds).** The detector shift costs every policy:
  - refined policy −0.080 against d2_refined (0/5) and −0.039 against the FPR-only drift (0/5);
  - B2 −0.243 against d2_refined;
  - B1-alarm −0.319 against d2_refined.

  Under O-drift the order of the observable policies reverses:

  | comparison under O-drift | mean d [CI] | k/5 |
  |---|---|---|
  | refined policy − B1-alarm | +0.056 [+0.036, +0.081] | 5/5 |
  | refined policy − B2 | +0.175 [+0.142, +0.207] | 5/5 |
  | B1-alarm − B2 | +0.118 [+0.088, +0.148] | 5/5 |

  The P-cm-M1 policies retrained under none, d2_original, perfect or the FPR-only drift are no better under O-drift
  than the refined policy: all four CIs include 0.

## 6. Held-out reds and detector

Sources: `final_heldout.json`, `final_heldout_table.csv`, `final_heldout_by_red.csv`, `final_heldout_paired.csv`.

### Conditions

- The four held-out reds are H1 slow burn, H2 decoy switch, H3 reactive evader and H4 FDIA pulses. Their mean red
  efforts are 58, 90, 90 and 48 (budget 90).
- They are combined with the standard detector (d2_refined) and with the held-out O-drift detector. O-drift is also
  evaluated on the development reds.
- B0, B1, B1-imputed and B1-managed do not use alarms, so their O-drift rows copy the standard condition.

### Mean return over H1–H4

| policy | standard detector | O-drift detector |
|---|---|---|
| B1 (oracle-informed) | −1.301 | −1.301 |
| B1-alarm | −1.341 | −1.763 |
| P-tucker | −1.476 | −1.514 |
| blue_co | −1.476 | −1.533 |
| P-cm-oracle | −1.486 | −1.538 |
| P-cm-M1 | −1.491 | −1.549 |
| B2 | −1.494 | −1.700 |
| P-cm-learned | −1.534 | −1.578 |
| P-scalar | −1.573 | −1.627 |
| P-dec | −1.611 | −1.656 |
| B0 | −2.047 | −2.047 |

### Paired differences (`final_heldout_paired.csv`)

- **Standard detector, held-out reds.**
  - Every PPO variant is below B1-alarm in 0/5 seeds; d ranges from −0.135 (P-tucker) to −0.270 (P-dec).
  - Against B2:

    | variant | mean d [CI] | k/5 |
    |---|---|---|
    | P-cm-M1 | +0.004 [−0.045, +0.049] | 3/5 |
    | P-cm-oracle | +0.008 [−0.021, +0.042] | 2/5 |
    | P-tucker | +0.019 [−0.022, +0.059] | 3/5 |
    | P-cm-learned | −0.039 [−0.094, +0.007] | 2/5 |
    | P-scalar | −0.079 [−0.161, +0.010] | 1/5 |
    | P-dec | −0.117 [−0.148, −0.080] | 0/5 |

  - The advantage of the masked variants over the unmasked ones carries over, at about twice the E4 size:

    | comparison | mean d [CI] | k/5 |
    |---|---|---|
    | P-cm-M1 − P-scalar | +0.082 [+0.011, +0.168] | 4/5 |
    | P-cm-oracle − P-scalar | +0.087 [+0.030, +0.151] | 4/5 |
    | P-tucker − P-scalar | +0.097 [+0.034, +0.174] | 5/5 |
    | P-cm-learned − P-scalar | +0.040 [−0.020, +0.098] | 3/5 |
    | P-cm-M1 / -oracle / P-tucker − P-dec | +0.12 to +0.135 | 5/5 |

  - The learned mask generalises worse than M1: P-cm-learned − P-cm-M1 is −0.043 [−0.071, −0.008], 1/5.
- **O-drift, development reds.**
  - The masked variants beat B1-alarm, from P-tucker +0.055 [+0.011, +0.088] (4/5) to P-cm-oracle +0.075
    [+0.059, +0.092] (5/5).
  - P-scalar and P-dec do not (+0.022 and +0.014, CIs include 0).
  - All PPO variants beat B2 by +0.13 to +0.19 (5/5).
- **O-drift, held-out reds (both shifts at once).**
  - Every PPO variant beats B1-alarm, by +0.106 (P-dec) to +0.248 (P-tucker), 5/5.
  - P-cm-M1, P-cm-learned, P-cm-oracle and P-tucker beat B2, by +0.122 to +0.185 (5/5). P-scalar does not:
    +0.072 [−0.022, +0.162], 4/5. P-dec gives +0.043 [+0.004, +0.081], 4/5.
  - B1-alarm falls below B2: −0.063 [−0.107, −0.028], 0/5.
- **Per red** (`final_heldout_by_red.csv`, standard detector):
  - H2 and H3 are the hardest held-out reds for the PPO variants (−1.79 to −1.98).
  - On H2 every PPO variant is below B2 (P-cm-M1 −1.843 against B2 −1.760).
  - On H3 and H4, P-cm-M1, P-cm-oracle and P-tucker are at or above B2.
  - On H3, B1-alarm (−1.558) is better than the oracle-informed B1 (−1.669).
- **PPO ranking.** Over the held-out reds it is P-tucker > P-cm-oracle > P-cm-M1 > P-cm-learned > P-scalar > P-dec
  under both detectors (`final_heldout.json` → `ppo_ranking_by_condition`). The differences among the top three are
  inside the CIs.

## 7. Negative and null results, stated plainly

1. **No PPO variant beats the observable alarm-driven rule B1-alarm** under the standard detector, on the
   development reds or the held-out reds: 0/5 in every case, with a gap of 0.18–0.27.
2. **No PPO variant is better than the fixed playbook B2** under the standard detector. The best differences are
   +0.014 (development reds) and +0.019 (held-out reds), and both CIs include 0.
3. **Causal masks over the structural M1.**
   - Neither the learned nor the oracle mask improves on M1 (E4: −0.007 and +0.002, null).
   - On the held-out reds the learned mask is worse than M1 (−0.043, 1/5).
4. **Unmasked decomposition** (P-dec) is not better than the scalar critic (+0.003 in E4, null) and is the worst
   PPO variant on the held-out reds.
5. **Perfect information.** P-cm-M1 trained with it stays below B2 (−0.093) and B1-alarm (−0.237).
6. **d2_original and FPR-only drift.** Training under the d2_original detector or under the FPR-only drift gives no
   gain over training without a detector.
7. **Co-training** helps against learned adversaries but not clearly against the held-out reds (+0.015, CI includes
   0; −0.032 on H4). More training on the development reds (blue_ctrl) has no effect anywhere.
8. **Attribution (E5) is a negative result.**
   - The one-epoch attributions are barely above chance: ρ ≤ 0.10 and top-channel hit 0.12–0.19 against 0.083.
   - The K-step reading rule, fixed in the frozen configuration before the final run, fails for every variant and horizon: 0 of 5 seeds pass in any cell.
   - Causal masks do not make the per-channel critics more faithful: P-cm-M1 ρ is below P-scalar by −0.086, 1/5.
9. **What holds up.**
   - The causal masks give a modest but consistent gain over the scalar and the unmasked-decomposed critic:
     +0.04–0.05 in E4 (4/5 against P-scalar, 5/5 against P-dec) and +0.08–0.10 on the held-out reds.
   - The learned policies degrade much less than the alarm-driven rules when the detector shifts (O-drift).
   - With 5 seeds all of this is descriptive (p ≥ 0.0625).

## 8. Compute (`final_manifest.json` → `compute`; `results/final_scheduler_log.txt`; `results/final/resume_events.jsonl`)

- **Job-hours: 21.91** against a budget of ≤ 24 (`compute.job_h_total`).
  - The running projection stayed between 20.9 and 25.9 job-h and never reached the 28 job-h pause threshold.
  - By kind:

    | kind | job-h |
    |---|---|
    | E3 | 1.63 |
    | E2 | 0.43 |
    | E4 training | 5.77 |
    | E4 evaluation | 0.33 |
    | E5 | 0.35 |
    | K-step | 0.49 |
    | E6 | 6.52 |
    | E7 training | 3.29 |
    | E7 evaluation | 0.67 |
    | held-out part a | 1.64 |
    | held-out part b | 0.80 |

  - The sum counts the 11 short failed attempts from the 17:13 import failure, which ended within seconds.
  - It does not count the pre-reboot segments of three E7 trainings, about 5 min each (≈ 0.3 job-h). These segments
    have no CPU-guard "end" event.
- **Wall clock: 12:50:51 to 21:22:17, 8.52 h.** Timestamps come from `results/final_scheduler_log.txt`:
  "start: 91 tasks" at 12:50:51, then "scheduler done" and "inline aggregate rc=0" at 21:22:17. No task failed in
  the end ("failed: []").
- **Interruptions.** None changed any result.
  - 17:05: the coordinator replaced the scheduler with a detached, resumable one.
  - 17:13–17:20: an import failure caused by the MSIX user-site redirection. The 9 E4 jobs it hit were requeued,
    and the scheduler restarted at 17:20:34.
  - 18:14–18:30: a PC reboot, followed by a scheduler restart at 19:06:50. The three running E7 trainings resumed
    from checkpoints at 560, 592 and 528 of 1600 episodes (`results/final/resume_events.jsonl`).
- **Jobs.** CPU-guard history (`research/.locks/history.jsonl`, tags `d3_final_*`): 105 starts and 102 ends.
- **Resources.** At most 3 jobs ran at once, each with ≤ 2 workers, under the shared CPU guard.

## 9. Deviations (`results/DEVIATIONS.md`, items 23–28)

- **23 — freeze.py extended before the freeze.** Added the `--freeze` flag, the integrity checks and the
  coordinator decision.
- **24 — orchestration without editing frozen code.** It uses monkeypatching of results paths, seeds and N_EXPL, and
  was reproduced bit-exactly against the development files.
- **25 — held-out spec interpretations (a)–(f).** These cover:
  - 0-based epochs;
  - the "high while the budget lasts" rule;
  - the start and switching of H3;
  - the O-drift recalls B 0.192 / C 0.532 and FPR 0.090, with the spec's denominators slightly different;
  - runtime registration of the observation model;
  - the evaluation grid.
- **26 — K-step reading.** The "3/3 seeds" criterion, fixed in the frozen configuration before the final run, is applied as "all 5 final seeds". The warm-start variants
  are not run.
- **27 — development-phase note.** The cost channel in the development E3 rollouts of seeds 0–1 is 2× the current
  cost. The masks are unaffected and there is no effect on the final run.
- **28 (coordinator) — interruption safety.**
  - The detached, resumable scheduler with checkpointed trainers and cached jobs was added at 17:05.
  - The MSIX user-site import failure (17:13–17:20) ran no job to completion; 9 E4 jobs were requeued.
  - After the PC reboot (18:14–18:30) the scheduler restarted at 19:06:50, and three E7 trainings resumed from
    checkpoints.
  - No method change.

No method change was made during the final run. B2 thresholds and the E6 blue were not re-selected. The R12
warm-start variants were not run.

## 10. Figures (`figures/`; each has an English `_en.png` and a Ukrainian `_uk.png` version)

| figure | content |
|---|---|
| `final_e4_returns` | E4 returns per seed and the means, PPO variants and baselines |
| `final_e4_paired` | E4 paired differences against B1-alarm, B2 and P-scalar |
| `final_e4_learning_curves` | E4 training curves |
| `final_e5_attribution` | E5 one-epoch and K-step attribution |
| `final_e6_adversary` | E6 robustness against learned and held-out reds |
| `final_e7_detector` | E7 detector models, including O-drift |
| `final_heldout_reds` | held-out reds H1–H4 under the standard detector |
