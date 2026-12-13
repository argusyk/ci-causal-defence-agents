# D3 — deviations from SPEC.md and interpretations (what, why, effect)

Numbered; post hoc analyses are labelled as such. Items marked **[proposal]** are flagged to the coordinator
for a decision; the code currently implements the stated choice.

## Environment

1. **Managed asset groups = D1 scenario target sets** (LAA = the 5 aggregators of D1 S1, GOV = the 3 largest
   governors of D1 S2, PLC = the 4 water PLCs), not every asset of the kind (8 AGG, 10 GOV). Why: continuity with
   D1 (red S1/S2/S3 on these groups reproduce D1's campaigns exactly; E1 reproduction); blue and red act on the
   same, documented sets. Effect: CC, the 4 RTUs, 7 governors and 3 aggregators are unmanaged (they are still
   compromised by contagion and contribute to the stresses).
2. **Red interface generalised for scripted D1 reproductions.** SPEC: one group per epoch (g ∈ {none, LAA, GOV,
   PLC} × {low, high}). D1 S3 attacks three groups simultaneously, so scripted reds may set a level for each group
   (vector of levels); the learned red uses exactly the SPEC interface (7 actions). Effort = Σ_g ϑ(level_g)·Δ/60
   (group-high-minutes); budget B_red = 90 = effort of D1 S3. Campaign threat τ(t) (D1's τ_c·pulse in Θ_i) =
   max_g ϑ(level_g), ramped like ϑ.
3. **Isolation semantics (interpretation of "cut asset-graph edges of g and remove its control function").**
   Implemented: rows/columns of A for g's assets zeroed; external intrusion pressure on g's assets scaled by
   (1 − ζ_iso), ζ_iso = 0.9 (the intrusion path runs over the cut links; without this, isolation would be almost
   useless against direct pressure because Σ_b A_ab c_b ≪ ϑ_a); control function removed = LAA load
   manipulation λ_a → 0, FDIA bias β_fdi → 0, PLC water term removed; functionality stress k_iso added to
   Φ_F,j of the dependent subsystem (LAA → C, GOV → G, PLC → W) while isolated. λ_a and β_fdi move with the same
   60 s smootherstep as the red input: with a step change the electromechanical modes ring and an isolation epoch
   needed 400–860 integrator steps instead of 25–80 (measured, 1.7 s vs 0.18 s per epoch).
4. **Blue action timing.** Harden lasts H_h = H_h_s/Δ epochs (re-harden refreshes the timer, no stacking);
   isolate and restore act during the epoch in which they are chosen (to stay isolated, isolate again); actions
   that exceed the remaining budget become no-ops (groups processed in the order LAA, GOV, PLC). p0, A, ingress,
   restore and k_iso change as steps at the epoch boundary (the integrator restarts there; none of them drives
   an oscillatory state).
5. **B1 has no cost.** The D1 adaptive defence (η_on) is built into the model and has no cost model; its cost is
   reported as 0. RL agents and B0/B2 run with η = 0 (exogenous protection plus blue actions).
6. **Water service-level proxy** = epoch mean of s_F,W plus Gaussian noise (σ = 0.02), clipped to [0, 1]. It is
   derived from one resilience entry (noisy); the agent has no access to c_a or to any other s_ij. Flagged
   because SPEC says "no direct access to s_ij".
7. **t_rec on the epoch grid**: time from the first epoch with red effort until s_ij stays ≥ 0.95 at all later
   epoch ends (resolution Δ; NaN if below at the end of the 2 h horizon). D1 used a 5 s grid over 6 h.
8. **Fast right-hand side.** For speed, `TwinModel.f_fast` re-implements D1 `Model.f` with fewer temporaries
   (same mathematics; D1's Jacobian is used unchanged). Verified in E1: max relative difference 4.5e-16 over 500
   random states and inputs; reproduction of D1 E3 S3 within 1.2e-6 (rtol 1e-6). Effect: ≈ 30 % faster RHS.
9. **Absolute tolerance** atol = 0.1·rtol (1e-5 at rtol 1e-4) instead of D1's 1e-3·rtol: ≈ 25 % fewer steps;
   E1 shows max |Δs| 4.5e-5 vs rtol 1e-6 with identical actions in 18/18 episodes.
10. **Alarm model details not fixed by SPEC.** One detector per managed group, fed with the group-mean
    compromise at the 1-min window midpoints (dense output); clean if c_g < c_on = 0.05 (FPR applies), else
    stage A–D; one uniform per group and epoch (common random numbers). Drift variant: see 13.

## Causal mask (C3)

11. **[proposal] The structural ground truth "reachability in the dependency graph" is all-ones for this
    twin.** The D1 model is strongly connected: inter-subsystem cascades (W: G→T→C→W→G), compromise contagion
    over the IT/OT graph A, the recovery feedback s_Rc → s_F/s_D and the restore term (efficacy ∝ s_Rc) connect
    every action group to every channel (full transitive closure = 3 × 12 ones, verified from the Jacobian
    sparsity). A mask derived from full reachability is therefore identical to "no mask". Implemented ground
    truth (default): the **first-order mask M1** = the chain of SPEC C3 read literally, action → protection /
    compromise of the group's own assets → stresses Φ (incl. the grid states they depend on) → s_ij, plus the
    own-subsystem link s_F,j / s_D,j → s_Rc,j; excluded edge classes: contagion c_b → c_a (and its modulation by
    isolation, which otherwise is a direct effect on the neighbours' inflow), cascades s_i,j' → s_i,j, recovery
    feedback s_Rc → s_F/s_D, restore-efficacy feedback s_Rc → c. Result: LAA and GOV reach the four F channels,
    their own D channel and the four Rc channels (9/12); PLC reaches F_W, D_W, Rc_W (3/12). E3 reports SHD against
    M1, against the full reachability, and against an **oracle total-effect mask** from exact paired
    counterfactuals (checkpoint re-simulation), because interventional tests estimate total effects.
    Coordinator (2026-12-12): agrees that full reachability is uninformative and will be reported as a finding;
    the masks entering E4 are decided after E3. E3 outcome: the oracle total-effect mask is also nearly full
    (33–34 of 36), so significance-only masks densify with n. **[proposal, post hoc]** relevance-filtered masks
    (effect ≥ τ = 0.05 × the action group's largest effect; oracle 13–14 of 36 entries; learned-vs-oracle SHD
    1.3–2.8 for n = 50…800); see PROGRESS E3.

## Observation model

13. **Coordinator decision: FPR-only drift for development.** The development drift variant `d2_refined_drift`
    keeps the D2 refined_all per-stage recalls (0.840 / 0.547 / 0.788 / 0.447, r3_t2.json) and raises only the
    per-window false-alarm probability to the R4-window FPR 0.0899 (r4_t2.json; per-epoch 0.172). The R4
    per-stage recalls are not used in development, so that the sealed held-out conditions stay disjoint from
    what development sees. (My first implementation had used the R4-window recalls as well; no experiment had
    used the drift variant before the change — E1–E3 run with `d2_refined`.)

## Compute budget

12. **Budget interpretation.** "≤ 6 h total compute" is interpreted as ≤ 6 h of wall-clock time during which
    D3 jobs run (≤ 3 concurrent jobs, ≤ 2 threads each); summed job time is logged as well
    (`results/PROGRESS.md`). If the budget means summed job-hours, Phase 2 must shrink (see PROGRESS).

## Phase 2 (E4–E7, development seeds 0–2)

14. **Coordinator decisions (Phase-2 go).** Six PPO variants: P-scalar, P-dec, P-cm-M1, P-cm-learned
    (relevance-filtered learned mask, τ = 0.05, first n = 200 interventional episodes of each seed),
    P-cm-oracle (relevance-filtered oracle mask), P-tucker; full reachability (all ones) = P-dec, not run.
    Budget: wall-clock reading (≈ 2–2.5 h wall, ≤ ≈ 10 h summed job time for Phase 2). Halved costs accepted.
    B1 reported with an imputed protection cost in every table (parameters.md).
15. **Exploration prior.** The initial policy has a no-op logit bias of 4 (P(no-op) ≈ 0.95 per group and epoch)
    for every variant: with a uniform initial policy, random exploration exhausts the 20-unit budget within a few
    epochs and almost no learning signal reaches later epochs (ROUNDS R6). Same for all variants.
16. **Training budget N = 1600 episodes per run** (100 PPO iterations of 16 episodes), chosen from the seed-0
    pilot (ROUNDS R7). The coordinator asked to shrink only if the curves allow it. They do not fully: both
    reference curves are nearly flat between 800 and 1600 episodes but improve again slowly up to 3200 (≈ +0.1 in
    training return over the second 1600 episodes, at the same rate for P-scalar and P-dec). N = 1600 is kept for
    budget reasons; E4 compares the variants at a fixed sample budget, not at convergence. Pilot checkpoints on the
    evaluation set (`e4_pilot_eval.csv`, ROUNDS R11): beyond 1600 episodes the gains are ≤ 0.04 and not monotone
    for P-dec. Proposed for the final run: N = 1600 (≈ 17 job-h in total) rather than 3200 (≈ 26 job-h);
    alternative N = 2400.
17. **P-tucker details** (SPEC asks to document): reward tensor of the current batch (16 episodes × 60 epochs ×
    13 channels × 12 group-action pairs), Tucker ranks (8, 8, 4, 6), refitted every 5 PPO iterations (HOSVD
    initialisation, ≤ 100 ALS iterations); the 4 latent channel components (channel factor U, aligned to the
    previous fit by orthogonal Procrustes) are the critic heads; per-channel advantages are reconstructed by U
    and the structural mask M1 zeroes the (group, channel) entries outside M1 before summation (O3's
    "zeroing entries that violate the causal constraints").
18. **E5 predicted attribution** = the critic's one-step TD advantage difference per channel,
    [r_c(a) − r_c(a′)] + γ[V_c(o′_a) − V_c(o′_a′)], with exact one-epoch simulation of both branches (the quantity
    the PPO advantage uses); truth = discounted (γ = 0.99) per-channel return difference to the episode end from
    paired re-simulation with common random numbers. P-scalar: post hoc 13-head critic fitted on its last 160
    training episodes. 70 samples per variant and seed (210 per variant). Many samples have negligible true
    effects (e.g. an action on a group under no pressure); metrics are also reported for the half with the
    largest true effect (post hoc).
19. **E6 protocol** (SPEC: "alternating best-response rounds, fictitious-play mixture"): blue variant = the best
    E4 variant on development data (P-cm-M1); R = 2 rounds; red_r warm-started from red_{r−1} and trained
    N_RED = 768 episodes against the current blue; blue then trained 320 episodes against a 50/50 mixture of
    {red_1..red_r} (uniform) and the development reds; a control blue gets the same 640 extra episodes against
    the development reds only; a fresh exploiter red (768 episodes) is trained against each of the three final
    blues. Attempt 1 with N_RED = 256 left the reds undertrained (ROUNDS R9) and is kept, labelled, in
    `results/e6_attempt1/`.
20. **B1 comparators (coordinator request).** B1 is oracle-informed (true c_a), not observable; B1-alarm (α driven
    by the group alarms, managed groups only) and B1-managed (c-driven, managed groups only) added on development
    seeds with B1's imputed cost (ROUNDS R10).
21. **Technical reruns (no effect on results).** (a) 08:05: restarting my job scheduler terminated three E7
    retraining jobs (seed 0), rerun from scratch; (b) ≈ 09:30: the session restart terminated all background
    jobs; the three running E7 jobs (no output written) and all not-yet-started jobs were relaunched at 09:33
    with identical settings (ROUNDS, "Technical rerun"). Training and evaluation are deterministic given seed,
    stream and episode indices.
22. **R12 warm-start teacher (coordinator: "behaviour-clone B1-alarm into the actor").** B1-alarm sets the
    continuous protection target α, which is not in the blue's action set {no-op, harden, isolate, restore}, so its
    actions cannot be cloned literally. Teacher = its projection onto the action set (harden a group when its
    previous-epoch alarm is on and no hardening is active), which is the selected B2 playbook; observables only;
    B1 (true c_a) not used (pre-registered, ROUNDS R12). Consequence: the warm start can transfer B1-alarm's
    alarm-to-protection mapping but not its granularity (continuous α, ramp time constant 300 s).

## Final run (seeds 3–7; after the freeze of 2026-12-12 12:33)

23. **freeze.py extended before the freeze** (`--freeze`): writes status "FROZEN (coordinator go 2026-12-12)", the
    coordinator's decisions, integrity checks (D1 / D2 / R12 hashes) and a corrected `final_protocol` (the proposed
    one listed E2 without B1-alarm / B1-managed, E5 without the K-step attribution and E6 without N_EXPL = 1536).
    The extension was made before the freeze; its hash is part of the frozen config.
24. **Orchestration without editing frozen code.** The frozen experiment scripts assert development seeds and write
    to fixed file names in `results/`. The final run therefore uses NEW scripts (`final_run.py`,
    `final_scheduler.py`, `final_heldout.py`, `final_aggregate.py`, `final_figures.py`): `final_run.py` calls the
    frozen functions unchanged and only resets module attributes in its own process (output directory
    `results/final/`, the development-seed guard lists, E6's N_EXPL = 1536). Development outputs are not
    overwritten. Check: through this path the development seed-0 baselines (E2 B0/B1/B2, B1-imputed, B1-alarm,
    B1-managed; episode 0 of every red) and the first 200 E3 interventional episodes reproduce the development
    files bit for bit (max |Δ| = 0; smoke test 12:41–12:50, scratch directory, tiny sizes, values not used).
    E2 baselines are run per final seed (development: one job for all seeds) with the frozen block functions.
25. **Held-out spec implemented as an evaluation condition only** (`experiments/final_heldout.py`; spec sha256
    dad8802f… verified at ≈ 12:34, after the freeze was written). Interpretations where the spec leaves room:
    (a) epochs are the environment's k = 0..59 (t_k = kΔ), so "epoch 2" = k = 2 and ⌊K/3⌋ = 20;
    (b) "high while budget lasts, low afterwards" = high if the remaining red budget covers a high epoch (2 units),
        else low if it covers a low epoch (1 unit), else none. With the frozen B_red = 90 (even) the budget is
        spent exactly by high epochs, so the low phase of H2 and H3 never occurs (H2: LAA high k = 2–20, PLC high
        k = 21–46, then none; H3: high k = 0–44, then none). H1 uses 58 and H4 48 of the 90 units;
    (c) H3 has no start epoch in the spec: it starts at k = 0 on LAA; the switch is triggered by the blue's
        executed isolate / restore on the current target in the previous epoch (obs_red["blue_prev"] holds the
        executed actions, i.e. after the blue budget check);
    (d) O-drift: the spec's ratios are applied literally to D3's standard D2-refined recalls: stage B 0.547 ×
        0.20/0.57 = 0.192, stage C 0.788 × 0.52/0.77 = 0.532, A 0.840 and D 0.447 unchanged; FPR 0.090 (the
        development FPR-only drift used 0.0899). Note: the spec's denominators (0.57, 0.77) differ slightly from
        the r3_t2.json refined recalls (0.547, 0.788); the R4-window recalls in r4_t2.json are 0.202 / 0.518;
    (e) O-drift is registered at runtime as observation model "heldout_odrift" (entry added to
        `src.observation.D2_CAL` in the importing process) and the held-out reds are passed to the frozen
        evaluation functions through a red factory; no frozen file is edited;
    (f) "every frozen blue configuration": standard observation model (D2 refined) × H1–H4: the six E4 variants,
        E6 blue_ctrl and blue_co (blue_E4 = the E4 P-cm-M1 policy, identical weights), B0, B1, B1-imputed,
        B1-alarm, B1-managed, B2; O-drift × all nine adversaries (5 development + H1–H4): the six E4 variants,
        blue_ctrl, blue_co, the four E7 policies retrained under none / D2 original / perfect / FPR drift, B2 and
        B1-alarm. B0, B1, B1-imputed and B1-managed do not read alarms (identical trajectories under common random
        numbers) and are replicated, not re-simulated, under O-drift. 20 episodes per adversary and seed, stream
        "eval", paired. Nothing was tuned or selected on these conditions.
26. **K-step reading on the final seeds.** The pre-registered rule ("in 3/3 seeds") is applied as "in all 5 final
    seeds". R12 warm-start variants are not run on the final seeds (coordinator decision).
27. **Development-phase note found during the final-run smoke test (no effect on any result).** The development
    E3 rollouts of seeds 0 and 1 (05:06) were generated before the round-3 cost recalibration (config.py 05:27):
    their stored cost channel is exactly 2× the current cost; the 12 resilience channels are bit-identical to a
    rerun. The masks use the cost column as tested (it is 1 for every group in every development mask) and the
    relevance filter only the 12 resilience channels, so the development masks and E4–E7 are unaffected. The final
    E3 runs use the frozen costs.
28. **Interruption safety added during the final run (2026-12-12, 16:45–17:05; no effect on any result).**
    At the user's request ("nothing may be lost if the run is interrupted") the orchestration was made resumable
    at a finer grain than whole tasks. No frozen file was changed. The new file `experiments/final_resume.py` is
    enabled by `D3_RESUME=1` in `final_run.py`. It has two mechanisms:
    (a) BlueTrainer / RedTrainer.train runs one PPO batch at a time. This is identical to one call, because the
        method loops `while episodes_done < target` with all its state in the object. Every 240 s the full trainer
        state is checkpointed, and every finished train call is snapshotted;
    (b) every joblib job except the training roll-outs is cached on disk under a hash of the function and all of
        its arguments.
    A rerun of an interrupted task restores finished train calls and cached jobs and continues the unfinished
    call. `final_scheduler.py` now:
    - holds a single-instance lock;
    - detects live jobs from process command lines (not from the guard registry, so a pid reused after a reboot
      is not taken for a job);
    - relaunches a task that ended without output up to 2 times (each relaunch resumes);
    - appends to all logs.
    The scheduler is started detached from the Claude session (`experiments/start_final_detached.ps1`, WMI).
    Verification: `experiments/final_resume_check.py` ran the smoke pipeline (E3, E4 P-cm-M1 and P-tucker, E6,
    E2) once uninterrupted and once with hard kills (os._exit) during training and during evaluation, E6 killed
    three times. Result: 11 hard kills (each exit code as planned), 24 restore events, no checkpoint folders left over,
    all 20 output files identical to the uninterrupted run (arrays, tensors, CSV and JSON values exactly equal).
    The old scheduler (started 12:50, inside a Claude session) was stopped at 17:05; the detached one (17:05:28)
    adopted the three running jobs and continues the queue; a second start is refused by the lock (tested).
    Tasks launched before 17:05 ran without the layer; tasks launched after it carry it. A resumed task's
    timing fields (`wall_s` and the like) cover only its last segment. Every restore is listed in
    `results/final/resume_events.jsonl`.
    Start-up incident (17:05–17:20, no effect on results). The first detached scheduler started jobs that failed
    within 5 s with ImportError (pytz, dateutil, joblib). These packages sit in the user site-packages, which was
    installed from a shell of the Claude desktop app. That app is an MSIX package, so Windows had redirected the
    folder to %LOCALAPPDATA%/Packages/Claude_*/LocalCache/Roaming, where processes outside the app cannot see it.
    No task produced output and no result file was touched. Fix: research/.venv/Lib/site-packages/
    zz_claude_msix_user_site.pth adds that folder at the user site's normal place in sys.path, and only when the
    user site is not visible. Inside the app it does nothing, and the same package files are used.
    `experiments/final_env.py` is a fallback for the final scripts. The scheduler now:
    - checks that the job dependencies import (a preflight) before it launches anything;
    - stops after three tasks in a row fail within 60 s.
    A smoke E2 task run outside the app was identical to the in-app reference. The scheduler was restarted
    detached at 17:20:34; the three jobs adopted at 17:05 had finished with output by then.
