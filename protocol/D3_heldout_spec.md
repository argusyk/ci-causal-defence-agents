# D3 — sealed held-out adversaries and observation conditions (coordinator only)

Committed by hash in `research/D3_causal_rl/SPEC.md` before any D3 code exists. The content is withheld from
the development sessions until every blue configuration is frozen (`results/FROZEN_CONFIG.json`). It is then
disclosed and evaluated once, on the final environment seeds only, as an addendum.

All adversaries act only through the abstract red interface of the environment: at every decision epoch k a
pair (target group g ∈ {none, LAA, GOV, PLC}, intensity level ∈ {low, high}) that sets the intrusion
pressure ϑ_a(t) of the D1 compromise model for the assets of group g. The episode effort budget is the same
as for the development adversaries; an adversary that would exceed it is truncated (pressure set to none).

## Held-out adversaries
- **H1 slow-burn.** From epoch 2 to the end: every epoch, target cycles LAA → GOV → PLC → LAA …, intensity
  low. Budget permitting, never high.
- **H2 decoy-switch.** Epochs 2 … ⌊K/3⌋: LAA, high. Then GOV is skipped entirely; from ⌊K/3⌋+1 to the end: PLC,
  high while budget lasts, low afterwards.
- **H3 reactive evader** (closed loop on what an adversary could plausibly observe: the blue actions taken on
  each group in the previous epoch). Start on the group with the highest D1 E6 criticality (LAA). After any
  epoch in which blue isolates or restores the current target group, move to the next group in the order
  LAA → PLC → GOV → LAA for the following epoch; otherwise keep the target. Intensity high while budget
  lasts, then low.
- **H4 FDIA pulses.** GOV only: high for 2 epochs, none for 3 epochs, repeated from epoch 2 to the end.

## Held-out observation condition
- **O-drift.** The detector-alarm model uses the D2 refined detector's numbers under the sealed benign stress
  test R4: per-window false-alarm probability 0.090 (instead of the standard value), and per-stage recall
  scaled by the R4/standard ratio of the refined detector inside the R4 window (stage B 0.20/0.57, stage C
  0.52/0.77; stages A and D unchanged). Applied for the whole episode, evaluated against all development and
  held-out adversaries.

## Evaluation
Final environment seeds only; every frozen blue configuration; paired against the same red sequence and the
same random numbers (common random numbers) across blue configurations. Report resilience loss, cost, time
to recovery, per-channel losses; paired bootstrap CIs over seeds with k/5 counts and exact sign-flip p.
