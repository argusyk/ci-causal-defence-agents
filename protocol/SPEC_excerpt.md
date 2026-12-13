# Excerpt from the internal working specification (SPEC.md)

The working specification of the study is not distributed, because most of it consists of coordination notes
addressed to the experiment sessions. This file reproduces verbatim its protocol section (§5, lines 96–107 of 117), which records the sha256 of the sealed held-out specification before any D3
code existed. Paths in it are those of the original project layout: `_coordinator/D3_heldout_spec.md` is
`protocol/D3_heldout_spec.md` in this repository.

- sha256 of the full SPEC.md: `c33878c108a923f0bb265bdbc43a4b0a41a189117d7457ebc64303561a92f71f`
- sha256 of `protocol/D3_heldout_spec.md`: `dad8802f951cd41b77da0a77ab07e4a4368cd1c2d41e6a4d55122ec072f976de`
- Local file modification times recorded on the machine of the study (self-attested; no external time stamp):
  - held-out specification: 2026-12-12T04:20:40+02:00
  - SPEC.md (not modified afterwards): 2026-12-12T04:21:23+02:00
  - earliest D3 source file (`src/__init__.py`): 2026-12-12T04:30:17+02:00

---

## 5. Protocol (binding; same as D2's hash-committed protocol)
1. Development = environment parameter draws and training seeds 0–2. Final = fresh seeds 3–7 (environment draws +
   training seeds), not generated or inspected before the freeze.
2. All choices (hyper-parameters, Δ, budgets, mask thresholds, playbook thresholds) on development data only.
   Log every variant tried in `results/ROUNDS.md`, including failures.
3. Freeze: `results/FROZEN_CONFIG.json` with all settings and the sha256 of every code file used. Then one final
   run on seeds 3–7. Paired comparisons with common random numbers; bootstrap 95 % CIs over seeds, k/5 counts and
   exact sign-flip p (with five seeds intervals are descriptive).
4. Sealed held-out adversaries/observation condition: `_coordinator/D3_heldout_spec.md`,
   sha256 `dad8802f951cd41b77da0a77ab07e4a4368cd1c2d41e6a4d55122ec072f976de`, committed here before any D3 code
   existed. Disclosed by the coordinator only after the freeze; evaluated once on the final seeds as an addendum.
5. Deviations in `results/DEVIATIONS.md` (what, why, effect). Post hoc analyses labelled as such.
