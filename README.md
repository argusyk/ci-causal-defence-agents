# ci-causal-defence-agents

**Causally masked reward decomposition for cyber-defence agents on a stiff digital twin of critical infrastructure** —
companion code of a paper by I. Dorohyi and a monograph chapter by I. Nazarova and I. Dorohyi (both in preparation;
see [Citation](#citation)).

* **Environment.** An episodic, partially observable defence problem on the stiff dynamic tensor twin of
  [ci-dynamic-tensor-twin](https://github.com/argusyk/ci-dynamic-tensor-twin) (D1). D1 couples the IEEE 39-bus swing
  model, cyber compromise of the assets and a resilience tensor S ∈ [0,1]^{3×4}. Here it is integrated with D1's
  SDIRK4 solver, restarted exactly at every decision epoch (Δ = 120 s, K = 60 epochs per 2 h episode). Checkpoint and
  restart are exact, so any state can be re-simulated counterfactually with common random numbers.
* **Blue side.** One action per managed asset group (LAA, GOV, PLC): no-op, harden, isolate or restore, each with a
  cost and an episode budget. Observations are detector alarms per group plus telemetry. The alarm model is calibrated
  on the operating characteristics of the OT detector of
  [ot-topological-tensor-detector](https://github.com/argusyk/ot-topological-tensor-detector) (D2). The reward has
  13 channels: the 12 resilience-loss channels (criterion × subsystem of S) and a cost channel.
* **Agents.** PPO defence agents with a multi-head critic in six variants:
  * a scalar reward;
  * a decomposed reward;
  * a decomposed reward whose per-group advantages are restricted by a causal mask, with the mask taken from the
    model structure (M1), learned from randomised interventions, or from an oracle;
  * a Tucker-decomposed variant in the style of O3.

  They are compared with rule-based baselines.
* **Analyses.**
  * causal discovery from interventional roll-outs (randomisation tests with Benjamini–Hochberg control);
  * attribution fidelity of the per-channel critics against exact counterfactual re-simulation;
  * co-training against a learned adversary;
  * five detector models;
  * a sealed held-out evaluation.

**Scope.** This is a cyber-defence study. The red side is an abstract stressor inside the ODE simulator. At each
decision epoch it only chooses which asset group receives intrusion pressure ϑ_a(t) in D1's compromise equations,
and at which level. There is no attack code anywhere in this repository: no exploits, no vulnerability scanning, no
network traffic and no interaction with any real system. The red agents (scripted, random and learned) exist only to
train and test defensive policies. Every result is a numerical simulation. The detector calibration comes from D2's
synthetic testbed and is illustrative only.

The evaluation follows a hash-committed (internally registered) protocol (see [Protocol](#protocol)). Development
used seeds 0–2. The configuration was then frozen and evaluated once on fresh seeds 3–7. With five seeds every
interval is descriptive: the smallest attainable sign-flip p is 0.0625. The results, including the negative and null
ones, are in `results/FINAL_SUMMARY.md`.

**Labels used in the code and logs**

| Label | Meaning |
|---|---|
| O1, O2, O3 | Earlier publications the method builds on (references in the paper). O1/O2: resilience tensor (criterion × subsystem × stage), risk chain resource → vulnerability → threat → protection, adaptive defence coefficient. O3: reward tensor with a Tucker decomposition into interpretable channels used in policy-gradient updates. |
| D1 | The stiff dynamic tensor twin (repository `ci-dynamic-tensor-twin`). |
| D2 | The OT detector (repository `ot-topological-tensor-detector`): its per-stage recalls and false-alarm rates, including under its sealed stress test R4, calibrate the alarm model. |
| D3 | The internal label of this study. |
| E1–E7 | Experiments: E1 verification and throughput, E2 baselines, E3 causal discovery, E4 learning, E5 attribution fidelity, E6 adaptive adversary, E7 detector coupling. |
| R1–R12 | Entries of the development log `results/ROUNDS.md`. R12 is the bounded refinement round on development seeds (warm start from an observable rule; K-step attribution). The warm start was not adopted. |
| S1–S3, `random`, `switcher` | Development adversaries: D1's scripted scenarios, random campaigns and a target switcher. |
| H1–H4 | Sealed held-out adversaries: slow-burn, decoy-switch, reactive evader, FDIA pulses. |
| O-drift | Sealed held-out observation condition: D2's refined detector under its stress test R4. |
| B0, B1, B1-imputed, B1-alarm, B1-managed, B2 | Baselines: no defence; D1's adaptive defence (oracle-informed, reference only) and its observable comparators; the alarm playbook. |
| P-scalar, P-dec, P-cm-M1, P-cm-learned, P-cm-oracle, P-tucker | The six PPO variants. `-ws`: R12 warm-start variants (development only). |
| `none`, `d2_original`, `d2_refined`, `perfect`, `d2_refined_drift` | The five observation models of E7. `heldout_odrift` is O-drift. |

## Layout

| Path | Content |
|---|---|
| `src/d1bridge.py` | read-only import of D1 from `../D1_digital_twin/src` (as package `d1src`, byte-code writing disabled); location of the D2 results `../D2_ot_detector/results`; D1 file hashes |
| `src/twin.py` | `TwinModel`: D1 `Model` subclass with per-epoch red/blue inputs, epoch quadratures of the reward channels, analytic Jacobian, fast right-hand side (identical mathematics to D1, verified in E1) |
| `src/config.py` | `EnvConfig` (all environment parameters), groups, actions, channels, RNG streams, development seeds |
| `src/env.py` | `DefenceEnv` (reset / step / exact checkpoint `get_state` / `set_state`), episode runner, time to recovery |
| `src/observation.py` | D2-calibrated detector-alarm model; reads `../D2_ot_detector/results/r3_t2.json` and `r4_t2.json` at import |
| `src/red.py` | abstract red stressor interface and the development reds |
| `src/baselines.py`, `src/agents.py`, `src/evaluation.py` | B0 / B2 / randomised blue; PPO blue variants, red learner, Tucker variant; paired evaluation with common random numbers |
| `src/causal.py` | structural masks, interventional discovery (randomisation test + BH), SHD, the masks used by E4 |
| `src/plotting.py`, `src/common.py` | EN/UK figure helper; paths (relative to the repository root), JSON writer, environment record, code hashes |
| `experiments/e1_*.py` … `e7_*.py` | development experiments E1–E7 (seeds 0–2); `e*_figures.py` redraw the figures from `results/` |
| `experiments/r12_*.py` | R12 refinement round (warm start, K-step attribution), its scheduler and figures |
| `experiments/freeze.py` | writes `results/FROZEN_CONFIG.json` (settings and the sha256 of all frozen code) |
| `experiments/scheduler.py`, `run_queue.sh`, `orchestrate_e4.sh` | job orchestration of the development runs (part of the run record; `orchestrate_e4.sh` contains process ids of that session) |
| `experiments/final_run.py` | task runner of the final run (seeds 3–7): calls the frozen experiment functions unchanged, with outputs redirected to `results/final/` |
| `experiments/final_heldout.py` | sealed held-out adversaries H1–H4 and observation condition O-drift (evaluation only) |
| `experiments/final_scheduler.py` | final-run scheduler: 91 tasks, at most 3 jobs at once, dependency order, restart-safe |
| `experiments/final_resume.py`, `final_resume_check.py` | interruption-safety layer (trainer checkpoints, job cache) and its exactness check |
| `experiments/final_aggregate.py`, `final_figures.py` | final statistics (paired, bootstrap over seeds, k/5, exact sign-flip p) and manifest; final figures |
| `experiments/final_env.py`, `start_final_detached.ps1`, `start_final_detached.cmd` | Windows-specific launch helpers of the final run (see [Reproduction](#3-final-run-seeds-37)) |
| `infrastructure/cpu_guard.py` | cooperative CPU guard through which every heavy job was started (recorded in `FROZEN_CONFIG.json` as `../common/cpu_guard.py`) |
| `protocol/D3_heldout_spec.md` | the sealed held-out specification |
| `protocol/SPEC_excerpt.md` | verbatim protocol section of the internal specification, with the held-out hash commitment |
| `tools/verify_hashes.py` | verifies every hash commitment of the protocol |
| `results/FROZEN_CONFIG.json` | frozen configuration with the sha256 of the frozen code, the CPU guard, D1, the D2 calibration files and the development E3 outputs |
| `results/final_manifest.json` | written after the final run: sha256 of the orchestration scripts and of every aggregate output, compute accounting |
| `results/FINAL_SUMMARY.md` | results of the final run, with the file each number comes from |
| `results/ROUNDS.md`, `PROGRESS.md`, `DEVIATIONS.md`, `parameters.md` | every variant tried on development data (R1–R12, failures included); development progress log; deviations and interpretations (items 1–28); every environment parameter |
| `results/final_*.json`, `final_*.csv` | aggregate outputs of the final run (hashed in the manifest); `final_scheduler_log.txt` is the scheduler log |
| `results/final/` | per-task outputs of the final run (71 MB). It holds: the trained policies (`e4_runs/*/model_final.pt`, `e7_runs/*/model_final.pt`, `e6_runs/seed*/policies.npz`); training histories and `meta.json`; the last PPO batches (`e4_runs/*/last_data.npz`, read by E5); the E3 interventional roll-outs and oracle effects; every evaluation and held-out episode; the task logs (`logs/`); and `resume_events.jsonl` |
| `results/*` (other files) | development outputs (seeds 0–2) of E1–E7 and R12: JSON, CSV and logs, the CPU-guard job logs `sched_*.log`, `scheduler_log*.txt`, `logs_interrupted_0930/` |
| `results/e4_runs/`, `e4_pilot*/`, `r12_runs/`, `e6_runs/`, `e6_attempt1/`, `e7_runs/` | development runs: policies and checkpoints (`.pt`, `policies.npz`), histories, `meta.json` (the PPO roll-out buffers are not included, see below) |
| `figures/` | every figure as `<name>_en.png` and `<name>_uk.png` (300 dpi) |

All paths are resolved relative to the repository root. The scripts can be started from any working directory; the
commands below are written for the workspace folder described under Installation.

**Not included**

| Item | Size | Reason |
|---|---|---|
| `last_data*.npz` in the development run folders (`e4_runs/`, `e4_pilot*/`, `r12_runs/`) | 136 files, 122 MB | The last PPO batches saved with each development checkpoint. Only the development E5 / R12 K-step reruns read them; regenerate them by retraining (E4 / R12). |
| `results/e3_rollouts_seed{0,1,2}.npz` | 3 files, 11.7 MB | Development E3 interventional roll-outs. The development E3 aggregation and the development masks of `src/causal.e4_masks` read them; regenerate them with `e3_causal_discovery.py --seeds 0 1 2`. The final-seed roll-outs are in `results/final/`. |
| `results/cache/case39_base.pkl` | 1 file | Cache; rebuilt automatically from D1 on first use. |
| The internal working specification of the study (`SPEC.md`) | 1 file | It contains coordination notes that are not part of the run record. Its protocol section is distributed verbatim as `protocol/SPEC_excerpt.md`; see the note under [Protocol](#protocol). |
| The CPU-guard history (`.locks/history.jsonl` in the workspace) | 1 file | A machine-level log shared with other projects. Its summary is in `final_manifest.json` → `compute`. |
| Manuscripts | — | Not part of the code record. |

The repository is about 146 MB in all (results 141 MB); no file exceeds 8 MB.

## Installation

Python 3.14 (3.11+ should work), CPU only. D3 imports the D1 twin and reads two D2 result files from sibling folders
with fixed names, so the three repositories must be cloned side by side into one workspace folder. The code comments
and logs call this folder `research/`.

```text
workspace/
├── .venv/                 Python environment (the schedulers expect .venv/Scripts/python.exe)
├── common/cpu_guard.py    copy of D3_causal_rl/infrastructure/cpu_guard.py (only needed by the schedulers)
├── D1_digital_twin/       git clone https://github.com/argusyk/ci-dynamic-tensor-twin D1_digital_twin
├── D2_ot_detector/        git clone https://github.com/argusyk/ot-topological-tensor-detector D2_ot_detector
└── D3_causal_rl/          git clone https://github.com/argusyk/ci-causal-defence-agents D3_causal_rl
```

* `src/d1bridge.py` imports D1 from `../D1_digital_twin/src` (read-only; nothing is written there).
* `src/observation.py` reads `../D2_ot_detector/results/r3_t2.json` and `r4_t2.json`; both files are part of the D2
  repository.
* The library code works under any name of this repository's own folder. The schedulers (`scheduler.py`,
  `r12_scheduler.py`, `final_scheduler.py`, `final_resume_check.py`) and the commands below assume `D3_causal_rl`.

```bash
cd workspace
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu   # Linux/macOS: .venv/bin/python
.venv/Scripts/python -m pip install -r D3_causal_rl/requirements.txt
mkdir -p common && cp D3_causal_rl/infrastructure/cpu_guard.py common/
```

Versions used for the reported results: Python 3.14.6, numpy 2.4.6, scipy 1.18.1, torch 2.14.0 (CPU), tensorly
0.10.0, joblib 1.6.0, pandas 2.3.3, matplotlib 3.11.2, psutil 7.2.2, pandapower 3.5.6, python-dateutil 2.9.0.post0,
pytz 2026.5 and tzdata 2026.4. pandapower is used by D1 to load the IEEE 39-bus case. The versions from numpy to
matplotlib are also stored in the `env` record of every result file.

Hardware: Intel Core i5-9400F (6 cores), 16 GB RAM, Windows 10 Pro 19045. Every worker runs with single-threaded BLAS
and torch; `D3_NJOBS` (default 2) sets the worker processes per job.

**D1 line endings.** The 20 D1 files recorded in `FROZEN_CONFIG.json` (`sha256.d1`) are hashed over their exact
bytes, and 11 of them have CRLF line endings. Since commit `7223b70` the `ci-dynamic-tensor-twin` repository stores
its Python sources without line-ending conversion (`.gitattributes`), so a fresh clone reproduces the recorded bytes
on any platform and with any `core.autocrlf` setting, and D3's own integrity checks (`e1_verification.py`,
`d1_unchanged` in `final_aggregate.py`) pass. With a clone of an older commit, `tools/verify_hashes.py` reports the
affected files as `ok~` (identical after CRLF → LF); the code is the same.

## Reproduction

Run from the workspace folder. `PY=.venv/Scripts/python.exe` (`-E` as in the reported runs). Seeds:

* development environment draws and training seeds are 0–2; final ones are 3–7;
* the environment draw of seed s is `numpy.random.default_rng([20261212, s])`;
* episode RNGs are `default_rng([seed, stream, episode, k])`, with streams train 0, tune 1, eval 2, interv 3 and
  attr 4.

### 1. Verify the protocol hashes

```bash
$PY -E D3_causal_rl/tools/verify_hashes.py
```

### 2. Re-run the final aggregation from the distributed outputs (minutes)

```bash
mkdir -p .locks && touch .locks/history.jsonl        # CPU-guard history (not distributed); compute section stays empty
$PY -E D3_causal_rl/experiments/final_aggregate.py --out rerun_aggregate
```

This recomputes every statistic, figure and the manifest from `results/final/` into `rerun_aggregate/`. Without
`--out`, it would overwrite `results/final_*` and `results/final_manifest.json`. All 27 outputs reproduce the sha256 in
`results/final_manifest.json` → `outputs_sha256` byte for byte (checked on the versions above). Single tasks can be
re-run in the same way, for example `final_run.py e4eval 3`, which re-evaluates the six trained policies of seed 3.
Note that a re-run task overwrites its file in `results/final/`.

### 3. Final run (seeds 3–7)

The final run has 91 tasks:

* E3 on each final seed;
* E2 baselines;
* E4 training of the six variants (N = 1600 episodes) and their evaluation;
* E5 one-epoch and K-step attribution;
* E6 co-training (blue P-cm-M1, R = 2, N_RED = 768, N_BLUE = 320, exploiters N_EXPL = 1536);
* E7 retraining under four observation models and its evaluation;
* the held-out parts a and b;
* finally, the aggregation.

The reported run took **21.9 job-hours** (2 workers per job; `final_manifest.json` → `compute`). With at most 3 jobs at
once on the hardware above, it took 8.5 h of wall-clock time, including an import failure and a reboot. Neither
changed any result.

The distributed `results/final/` makes the scheduler skip every task, because a task is skipped when its output
exists. To repeat the run, move it aside first. The scheduler ends with the aggregation, which overwrites the
distributed `results/final_*` and `final_manifest.json`, so keep a clean clone to compare against.

```bash
mv D3_causal_rl/results/final D3_causal_rl/results/final_distributed
$PY -E D3_causal_rl/experiments/final_scheduler.py --log D3_causal_rl/results/final_scheduler_log_rerun.txt
```

**Interruption safety.** The scheduler runs every task with `D3_RESUME=1`, which installs `final_resume.py`:

* Every 240 s (`D3_CKPT_EVERY_S`), the full trainer state is checkpointed under `results/final/_resume/<task>/`: the
  networks, optimisers, RNG states and history.
* Every finished evaluation or roll-out job is cached on disk under a hash of its function and arguments.

A task that was interrupted by a reboot, power loss or killed process continues from its last checkpoint when it is
launched again. The result is the same as an uninterrupted run, and every restore is logged in
`results/final/resume_events.jsonl`. A task that ends without its output is relaunched (resuming) up to two times. A
second scheduler instance exits at once (lock file `results/final/scheduler.lock`).

`final_resume_check.py` verifies exactness on the smoke pipeline with hard kills:

```bash
$PY -E common/cpu_guard.py --mode shared --tag d3_fsmoke_resume -- $PY -E D3_causal_rl/experiments/final_resume_check.py SCRATCH_DIR
```

**Windows-specific launch helpers.**

* `start_final_detached.ps1` (or a double-click on `start_final_detached.cmd`) starts the scheduler detached from any
  terminal through WMI. After a reboot, start it again.
* `final_env.py` handles a packaging quirk of the environment used. The jobs were launched from a desktop application
  packaged as MSIX, for which Windows redirects the user site-packages. `final_env.py` makes that folder visible to
  processes started outside the application, and does nothing when the user site is visible. `final_run.py` imports
  it, so it is kept.
* The schedulers call the interpreter as `.venv/Scripts/python.exe` (the Windows layout). On Linux or macOS, link
  `.venv/Scripts/python.exe` to `.venv/bin/python`, or run the tasks directly in dependency order:

```bash
$PY -E D3_causal_rl/experiments/final_run.py setup
$PY -E D3_causal_rl/experiments/final_run.py e3 3                     # seeds 3..7
$PY -E D3_causal_rl/experiments/final_run.py e4 P-cm-M1 3             # each of the six variants, seeds 3..7 (after e3)
$PY -E D3_causal_rl/experiments/final_run.py e2 3                     # seeds 3..7
$PY -E D3_causal_rl/experiments/final_run.py e6 3                     # seeds 3..7 (after e4 P-cm-M1)
$PY -E D3_causal_rl/experiments/final_run.py e7 none 3                # none, d2_original, perfect, d2_refined_drift; seeds 3..7
$PY -E D3_causal_rl/experiments/final_run.py e4eval 3                 # then hoa 3, e7eval 3, hob 3; seeds 3..7
$PY -E D3_causal_rl/experiments/final_run.py e5 P-scalar P-dec        # also P-cm-M1 P-cm-learned, P-cm-oracle P-tucker
$PY -E D3_causal_rl/experiments/final_run.py kstep P-scalar P-dec     # the same three groups
$PY -E D3_causal_rl/experiments/final_aggregate.py                    # final_*.json / .csv, figures, manifest
```

### 4. Development phase (seeds 0–2)

These runs chose the frozen configuration; their outcome is recorded in `results/ROUNDS.md`, `results/PROGRESS.md`
and `results/FROZEN_CONFIG.json`. Every heavy job was started through the CPU guard (`--mode exclusive` only for the
E1 timing). Re-running a step overwrites its distributed development outputs.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
G="$PY common/cpu_guard.py"
# Phase 1
$G --mode shared    --tag d3_e1_verif      -- $PY D3_causal_rl/experiments/e1_verification.py        # E1 verification
$G --mode exclusive --tag d3_e1_throughput -- $PY D3_causal_rl/experiments/e1_throughput.py          # E1 timing (idle machine)
$G --mode shared    --tag d3_e2a           -- $PY D3_causal_rl/experiments/e2_action_calibration.py  # action economics
$G --mode shared    --tag d3_e2            -- $PY D3_causal_rl/experiments/e2_baselines.py           # E2 (B2 tuned on dev seeds)
$G --mode shared    --tag d3_e3_s0         -- $PY D3_causal_rl/experiments/e3_causal_discovery.py --seeds 0   # 1, 2
$PY D3_causal_rl/experiments/e3_causal_discovery.py --aggregate
# Phase 2
$G --mode shared --tag d3_e2_b1imp -- $PY D3_causal_rl/experiments/e2_b1_imputed.py
$G --mode shared --tag d3_b1_alarm -- $PY D3_causal_rl/experiments/e2_b1_alarm.py                    # B1-alarm / B1-managed
$G --mode shared --tag d3_e4_pilot3_P-scalar -- $PY D3_causal_rl/experiments/e4_learning.py --variant P-scalar --seed 0 \
   --episodes 3200 --root e4_pilot_hp3 --hp alt3 --ckpt 400 800 1200 1600 2000 2400 2800 3200        # same for P-dec
$PY D3_causal_rl/experiments/e4_learning.py --promote-run e4_pilot_hp3 P-scalar 0 1600               # same for P-dec
E4_EPISODES=1600 bash D3_causal_rl/experiments/run_queue.sh "P-cm-M1:0 P-cm-learned:0 ... P-tucker:2"  # other runs
$PY D3_causal_rl/experiments/scheduler.py        # post-E4 steps: E4 evaluation + aggregation, E5, E6, E7, B1 comparators, pilot evaluation
$PY D3_causal_rl/experiments/freeze.py           # proposed FROZEN_CONFIG.json (--freeze: status FROZEN)
# R12 refinement round (hash-committed block R12-PREREG in results/ROUNDS.md)
$PY D3_causal_rl/experiments/r12_scheduler.py    # BC data, warm-start training, evaluation, K-step attribution, aggregation
```

The individual commands of `scheduler.py` and `r12_scheduler.py` are listed in their task tables. Environment
variables `E2_NTUNE`, `E2_NEVAL`, `E3_NMAX`, `E3_NPERM`, `E3_NORACLE`, `E1_DELTAS` and `E1_NEP` set the sizes; the
defaults are the reported ones. Running `freeze.py` again overwrites `results/FROZEN_CONFIG.json`; keep the
distributed copy to compare.

## Protocol

* **Data split.**
  * Development: environment draws and training seeds 0–2. Every setting was chosen on development data only:
    PPO hyper-parameters, training length, B2 thresholds, mask thresholds and the E6 schedule.
  * Every variant tried, the failures included, is logged in `results/ROUNDS.md` (R1–R12). Deviations from the
    internal specification and their effects are in `results/DEVIATIONS.md`.
  * Final: seeds 3–7. They were not generated or inspected before the freeze and were evaluated once.
* **R12 block.** The rules of the refinement round R12 are in `results/ROUNDS.md`, between the markers
  `<!-- R12-PREREG-BEGIN -->` and `<!-- R12-PREREG-END -->`. These include the adoption rules of the warm start and
  the reading rule of the K-step attribution. They were written before any R12 run. The block's sha256
  `8321939fd159aa50b7e7022fa617cfed1b55d79ecdb0210c08e76a280578b83e` was logged in `results/PROGRESS.md` and checked
  unchanged at the freeze (`FROZEN_CONFIG.json` → `integrity`).
* **Freeze.** `results/FROZEN_CONFIG.json` has status FROZEN and was written 2026-12-12 12:33:26. It holds:
  * every setting and the final protocol;
  * the sha256 of the 39 frozen code files and of the CPU guard;
  * the sha256 of the 20 D1 files, the two D2 calibration files and the development E3 outputs.

  Its own sha256 `8a7d0d00ffb0be484860ce6f040bd9a6a2e63f100618dcc1dcb3a9d1608d6547` is recorded in
  `results/final_manifest.json`. The frozen files are distributed unchanged, comments included.
* **Final-run orchestration.** The scripts were written after the freeze and change no frozen file:
  * `final_run.py`, `final_scheduler.py`, `final_heldout.py`, `final_resume*.py`, `final_aggregate.py`,
    `final_figures.py`, `final_env.py` and `start_final_detached.*`;
  * they redirect output paths and seeds of the frozen functions (DEVIATIONS item 24);
  * their sha256 and the sha256 of all 27 aggregate outputs are recorded in `results/final_manifest.json`;
  * the manifest also records that no frozen code file changed and that D1 was unchanged.
* **Sealed held-out specification.** Before any D3 code was written, the protocol owner wrote held-out adversaries
  and a held-out observation condition. Only the specification's sha256
  `dad8802f951cd41b77da0a77ab07e4a4368cd1c2d41e6a4d55122ec072f976de` was committed, in the internal specification of
  the study. The content was disclosed only after the freeze. It was implemented in `experiments/final_heldout.py`
  and evaluated once on the final seeds, as an addendum, with no tuning or selection on it.
  * `protocol/D3_heldout_spec.md` is the sealed specification, byte-identical to the committed one.
  * In the project workspace it was stored outside the study folder, as `_coordinator/D3_heldout_spec.md`. The code,
    `FROZEN_CONFIG.json`, the result files and the logs refer to it under that path.
  * The hash also appears in the hash-registered `final_heldout.py` and `final_aggregate.py`, and in the hashed
    `results/final_heldout.json`.
* **Internal specification.** The working specification of the study (`SPEC.md`) is not distributed. It contains the
  scope, the claimed contributions, the experiment plan and the protocol above, but also coordination notes addressed
  to the experiment sessions. These include references to private notes and sources, role assignments and compute
  rules. `results/DEVIATIONS.md` ("deviations from SPEC.md"), the protocol references `SPEC 5.x` in the code and the
  held-out specification refer to it. Its protocol section (§5), which records the sha256 of the held-out
  specification before any D3 code existed, is reproduced verbatim in `protocol/SPEC_excerpt.md`, together with the
  sha256 of the full `SPEC.md` and the local file times of the specification, `SPEC.md` and the first source file.

**Verify:**

```bash
$PY -E D3_causal_rl/tools/verify_hashes.py
```

The script recomputes the sha256 of:

* the 39 frozen code files and the CPU guard, and of `FROZEN_CONFIG.json` itself;
* the 10 orchestration scripts and the 27 final outputs listed in the manifest;
* the 3 development E3 outputs listed in `FROZEN_CONFIG.json`;
* the sealed held-out specification;
* the R12 block of `ROUNDS.md`.

It also checks that each recorded hash appears where it was registered. If the sibling repositories are present, it
also checks D1 (20 files) and the two D2 calibration files.

Expected results:

* without the siblings: `89 checks passed, 0 failed`;
* with byte-identical siblings: `112 checks passed, 0 failed`;
* with a fresh clone of D1 at commit `7223b70` or later: `112 checks passed, 0 failed` (older clones: some files
  `ok~`, identical up to line endings; see "D1 line endings" above).

The held-out commitment alone can be checked with `sha256sum protocol/D3_heldout_spec.md`. The repository disables
line-ending conversion (`.gitattributes`), because the hashes are taken over the exact bytes.

**Terminology.**

* This repository calls the protocol *hash-committed (internally registered)*. Rules, grids, the frozen configuration
  and the held-out specification were written down inside the project before the results they govern were produced,
  and where stated their sha256 was recorded. No external registry was used.
* Some files cannot be edited without breaking their hashes or changing recorded outputs: the frozen and
  hash-registered scripts, `FROZEN_CONFIG.json` and the result JSON files. These, and the run logs `ROUNDS.md`,
  `PROGRESS.md`, `DEVIATIONS.md` and `parameters.md`, use "pre-registered", "pre-registration" and "PREREG" in this
  internal sense only.
* `FINAL_SUMMARY.md` is not hashed. In the distributed copy its five uses of "pre-registered" were reworded:
  * the K-step reading rule (three places) and the statistical protocol are described as "fixed in the frozen
    configuration before the final run";
  * the R12 block is described as "hash-committed".

**Other wording in the record.**

* The "coordinator" is the protocol owner. The protocol owner wrote the specification and the sealed held-out
  specification, and made the go/no-go decisions recorded in `ROUNDS.md` and `FROZEN_CONFIG.json`.
* "Phase 1" and "Phase 2" are the development phases (E1–E3, then E4–E7).
* Paths of the form `_coordinator/D3_heldout_spec.md` correspond to `protocol/D3_heldout_spec.md` here.
* `research/common/cpu_guard.py` and `../common/cpu_guard.py` correspond to `infrastructure/cpu_guard.py`.
* `research/` is the workspace folder.
* In the run logs (`results/final/logs/`, `final_scheduler_log.txt`, `r12_scheduler_log.txt`), the absolute workspace
  path was replaced by `<local path>`. Those logs are not hashed.

## Citation

If you use this code, please cite (full references to be added on publication):

* I. Dorohyi, "Causal Reward Masking for Cyber-Defence Agents in Critical Infrastructure", manuscript in preparation,
  2026.
* I. Nazarova, I. Dorohyi, "Robustness of learned cyber-defense agents to detector degradation", in: [Monograph
  title]: collective monograph, 2026.

The environment builds on the D1 twin (`ci-dynamic-tensor-twin`) and the D2 detector (`ot-topological-tensor-detector`);
please cite them as given in their READMEs.

## License

MIT (see `LICENSE`).

---

## Українською

Супровідний код до статті «Причинне маскування винагороди для агентів кіберзахисту критичної інфраструктури»
(Я. Дорогий, готується до друку) і розділу колективної монографії (І. Назарова, Я. Дорогий, готується до друку).

* Середовище — епізодична задача кіберзахисту з частковою спостережністю на жорсткому динамічному тензорному
  цифровому двійнику D1 (`ci-dynamic-tensor-twin`). Двійник містить рівняння коливань енергосистеми IEEE 39-bus,
  модель кіберкомпрометації активів і тензор резильєнтності S ∈ [0,1]^{3×4}. Кроки рішень мають тривалість 120 с;
  точне збереження й відновлення стану дає змогу виконувати контрфактичні перерахунки зі спільними випадковими числами.
* Захисник (blue) для кожної групи активів (LAA, GOV, PLC) обирає одну з дій: нічого не робити, посилити захист,
  ізолювати або відновити. Він спостерігає тривоги детектора, модель яких відкалібровано за характеристиками детектора
  D2 (`ot-topological-tensor-detector`), і телеметрію. Винагорода має 13 каналів: 12 каналів втрат резильєнтності
  (критерій × підсистема) і канал вартості.
* Агенти PPO з багатоголовим критиком: скалярна винагорода, розкладена винагорода, розкладена винагорода з причинною
  маскою (структурною, навченою з рандомізованих втручань або оракульною), варіант із розкладом Такера. Їх порівняно з
  базовими правилами. Окремо досліджено причинне виявлення, точність атрибуції за точними контрфактичними перерахунками,
  спільне навчання з навченим противником, п'ять моделей детектора та запечатане відкладене оцінювання.

Це дослідження кіберзахисту. Противник — лише абстрактний чинник навантаження всередині моделі ОДР: на кожному кроці він
обирає групу активів, на яку діє тиск вторгнення ϑ_a(t) у рівняннях компрометації D1, і рівень цього тиску. Коду атак
тут немає: ні експлойтів, ні сканування вразливостей, ні мережевого трафіку, ні взаємодії з реальними системами.

Встановлення: три репозиторії клонують поруч в одну робочу теку під іменами `D1_digital_twin`, `D2_ot_detector` і
`D3_causal_rl` (розділ «Installation»). Далі встановлюють torch 2.14.0 (CPU) і `pip install -r
D3_causal_rl/requirements.txt`.

Протокол: розробку вели лише на сідах 0–2; конфігурацію заморожено в `results/FROZEN_CONFIG.json` разом із sha256
коду, після чого її один раз оцінено на сідах 3–7. Запечатану специфікацію відкладених противників H1–H4 і умови
спостереження O-drift зафіксовано хешем до написання коду й розкрито лише після заморожування (`protocol/`).
Перевірка всіх хешів: `python tools/verify_hashes.py`. Повторне агрегування з поширених результатів:
`final_aggregate.py --out DIR`; усі 27 вихідних файлів збігаються побайтово. Журнали: `results/ROUNDS.md`,
`results/PROGRESS.md`; відхилення: `results/DEVIATIONS.md`; зведення результатів: `results/FINAL_SUMMARY.md`.
Ліцензія MIT.
