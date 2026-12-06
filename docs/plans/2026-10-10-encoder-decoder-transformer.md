# Encoder decoder Transformer implementation and evaluation schedule

Status: **complete 2026-11-04; encoder–decoder rejected, no model promoted.**
Training finished with 80/80 validated bundles. Full evaluation ran 920/920 cells
per arm (Oct 28 08:59Z to Nov 4 02:56Z, PAR=24) with 0 infrastructure errors. The
[paired report](../accuracy/2026-10-10-encoder-decoder-transformer.md) owns the
results. A recursive chmod on Oct 23 failed the last 4 finished training jobs
on the clean-source check only; their mode bits were restored and the records
re-marked complete with a note.
Reviews every 4 h are logged in the run directory's `progress.md`.
Implementation commands are in the [isolated checkout README](../../results/encoder_decoder_20261010/source/README.md).
The isolated worktree is `results/encoder_decoder_20261010/source`, branch
`experiment/encoder-decoder-transformer`; live artifacts use that worktree's
`results/campaign/`. Revised scope includes
all four scales requested by the user: small, medium, large, and XL. Target window:
October 10–31, 2026, America/Los_Angeles. Dates are estimates; dependent stages
advance only after their completion checks pass. GPU availability and measured
training and evaluation times determine the updated forecast.

The user requires each scale to match the existing decoder-only Transformer's
**total trainable parameter count**, including the encoder and cross-attention
in the new model. Matching width/depth alone is insufficient.

Build a genuine encoder–decoder Transformer compact model in
`external_compact_models/neural_network`, train isolated checkpoint bundles,
and evaluate canonical circuit templates against NGSPICE on the identical
LEVEL=72 BSIM-CMG OSDI model. The existing Transformer is functionally
decoder-only: it uses causally masked `TransformerEncoderLayer` blocks and has
no separate input encoder or cross-attention. It is the four-scale comparison
baseline. The new architecture must preserve the shared six-surface physical
contract.

## Scope and assumptions

These defaults are declared before implementation. They can be revised with
an explicit update to the campaign inventory before the affected stage starts.

| Decision | Planned choice | Effect |
|---|---|---|
| Runtime interface | Add an architecture selector within LEVEL=76, persisted in the configuration sidecar; preserve existing encoder-only bundles | Reuses the full-terminal runtime and circuit harness |
| Architecture | Bidirectional encoder over voltage, geometry/temperature, and technology tokens; causal autoregressive decoder with cross-attention to encoded inputs | Implements an actual encoder–decoder rather than renaming the current encoder |
| Outputs | Preserve the ordered six-surface contract, source-relative inference, analytic source-current/charge closure, and full physical Jacobians | Preserves solver stamping semantics |
| Pilot | TSMC5, NMOS and PMOS, small size, seed 42 | Establishes a running train/load/circuit path and measures costs |
| Main comparison | TSMC5/6/7/12/16, NMOS and PMOS, small/medium/large/XL, seed 42 | Forty candidate bundles; all four scales are required by the user; TSMC6 remains a controlled repeat of TSMC7 |
| Controls | Fresh decoder-only controls using the existing causal Transformer on the identical datasets, splits, normalization, loss, schedule, seed, and averaging settings | Baseline scale definitions come from the existing Transformer implementation |
| Scale matching | Match total trainable parameters to the corresponding decoder-only preset, as selected by the user; use at most 1% relative difference as the implementation tolerance | Counts include all trainable encoder, decoder, cross-attention, tokenization, embedding, normalization, and output-head parameters; record actual counts and differences before training |
| Data | Reuse preserved canonical full-terminal datasets after validating provenance, geometry coverage, and support; retain grouped splits | Avoids changing both architecture and data in one comparison |
| Training | Full datasets and existing per-size Transformer epoch and patience presets; teacher forcing, deployed autoregressive validation, EMA | No truncated schedule or data subsampling to meet a date |
| Evaluation | Complete clean/canary pools and nominal simple-v2 pool at every scale; freeze the current job inventory before dispatch | Keeps qualification and topology diagnostics separate |
| Evidence | CPU, one OMP/MKL/Torch thread for primary evaluation; retain required 1/2/4-thread qualification probes separately | Preserves the scoring contract and exposes thread-dependent verdicts |
| Artifact location | Isolated `results/encoder_decoder_20261010/`; detailed findings under `docs/accuracy/` | Preserves current checkpoints and unrelated campaigns |

The main comparison is 4 scales × 5 technologies × 2 polarities:
**40 candidate bundles plus 40 matched decoder-only controls, or 80 planned
training jobs**. The four TSMC5 small pilot jobs are part of this matrix and
are reused when their recipe and source remain identical. Any pilot retraining
after implementation changes is recorded separately. Additional training seeds
remain follow-up work. A single seed does not establish a statistically robust
architecture advantage.

## Four model scales

Use small/medium/large/XL names, with each capacity defined by the existing
decoder-only Transformer preset in
[`SIZE_PRESETS`](../../external_compact_models/neural_network/cli/train.py).
The following counts were measured by instantiating that implementation with
the TSMC5 local vocabulary and the six-target autoregressive contract. Other
technologies must use their own local vocabulary for both candidate and control
when checking the matched budget.

| Scale | Baseline width | Heads | Baseline layers | Baseline feedforward width | TSMC5 trainable parameter target | Epoch budget | Patience |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small | 128 | 4 | 3 | 512 | 666,118 | 60 | 20 |
| Medium | 192 | 6 | 4 | 768 | 1,935,558 | 150 | 40 |
| Large | 256 | 8 | 6 | 1024 | 5,012,230 | 300 | 80 |
| XL | 384 | 8 | 8 | 1536 | 14,802,822 | 300 | 80 |

Select encoder/decoder depths and feedforward widths to fit these total
budgets. Prefer retaining the baseline hidden width and head count when a
budget-compatible configuration exists. Select the configuration by parameter
count before examining accuracy results; it is not a per-technology accuracy
tuning exercise. Persist both depths and all widths in each configuration
sidecar, and report the relative difference
`abs(candidate_parameters - control_parameters) / control_parameters`.
Do not add unused trainable parameters to satisfy a count.

The earlier proposed encoder/decoder depth splits are superseded: splitting
the existing block count does not by itself account for cross-attention and
additional encoder parameters. Require the budget check, forward/rollout,
checkpoint reload, and physical input derivatives at every scale before
launching the full training queue. Match data, splits, optimizer, learning-rate
schedule, batch size, epoch budget, stopping rule, loss, seed, and averaging
between paired arms. Report measured training, inference, and Jacobian costs
separately, since matching parameters does not match compute cost.

## Schedule and completion checks

| Date | Work | Completion check and deliverable |
|---|---|---|
| Oct 10, Day 1 | Read models, normalization, data loading, losses, trainer, runtime loader, parser, and template harness. Validate data/reference tools and record available resources. | Architecture/interface specification, assumptions, base commit, source inventory, per-scale decoder-only parameter targets, and frozen candidate/control/evaluation matrix recorded. |
| Oct 11, Day 2 | Implement encoder–decoder module and connect training, CLI selection, checkpoint configuration, and LEVEL=76 loading. | Real train/save/load/infer spine runs. All four scales match baseline total trainable parameters within 1% for each local vocabulary. Focused tests cover causality, rollout, input gradients, current/charge closure, sidecar validation, and old-checkpoint loading. |
| Oct 12, Day 3 | Train both TSMC5 small candidates and matched decoder-only controls. Run device and short circuit-template checks. | Four complete bundles; NMOS/PMOS device checks, inverter DC/transient, and derivative-sensitive AC produce explicit results. Record epoch time, inference/Jacobian cost, and updated finish forecast. |
| Oct 13–17, Days 4–8 | Run the five-technology small/medium candidate/control queue, retaining the valid pilot bundles. Record deployed-rollout device test metrics from each training job. | Forty complete small/medium bundles, autoregressive test metrics, sidecar validation, and per-job provenance. Training failures stop further dispatch and block full circuit evaluation pending diagnosis. |
| Oct 18–24, Days 9–15 | Complete large/XL training across all technologies and both polarities. | Forty additional large/XL bundles; all 80 training jobs complete. Full circuit pools start only after the complete matrix is validated. Record per-scale training, inference, and Jacobian costs. |
| Oct 25–29, Days 16–20 | Finish clean/canary and nominal simple-v2 evaluations at all four scales for candidates and controls. | Complete frozen inventory against NGSPICE, topology parity, raw traces, convergence flags, qualification verdicts, and diagnostic metrics. Include at least one L4 transient without `uic` per technology/scale/arm. |
| Oct 30, Day 21 | Analyze matched results and reproduce material failures. Separate model error, support rejection, convergence failure, missing physical events, and infrastructure errors. | Per-technology and per-scale MRE, R², NRMSE, maximum voltage error, convergence counts, and runtime comparison. Corrections receive new evidence rather than being mixed into the original pass. |
| Oct 31, Day 22 | Review implementation assumptions, run final regression checks, complete documentation, and retain reproducible commands and evidence. | All four scales and their reports are reviewable; skipped/unavailable checks and remaining limitations are explicit. Defaults change only after the required gates support promotion. |

Allow an additional 3–5 days if GPU access is delayed, long circuit cells exceed
the forecast, or a reproduced implementation defect requires retraining. Keep
the declared model and gate matrix intact when dates move.

## Resource use and supervision

At inspection, physical GPUs 0/2/3/4 were running other PyCircuitSim training
jobs and GPU 1 was heavily occupied by other workloads. Do not interrupt those
jobs. Select GPUs by UUID and dispatch one independent training job per idle
GPU. Start with four CPU evaluation workers and adjust to measured memory and
host contention while preserving each worker's one-thread inference contract.

During active execution, inspect jobs every four hours and at each stage
transition. Record process liveness, completed/failed jobs, epochs, elapsed
time, resource use, blockers, and the updated forecast in the run directory.
Resume by validating existing complete bundles and job records; never infer
completion from a bare checkpoint or combine partial evaluation logs.

The campaign supervisor is `scripts/encoder_decoder_campaign.py`; the
[root README](../../README.md#configure-each-stage-with-arguments) owns its
start/resume/status commands. A persistent session runs the supervisor after
source freeze and preflight. It polls idle hardware every 30 seconds, keeps
durable job records, and dispatches pilot and full circuit gates only after
their checkpoint dependencies are verified. Four-hour human/agent reviews
and final paired analysis remain part of the work schedule.

The four pilot jobs must succeed before the pilot device/inverter/AC gates run.
Scientific pilot failures are retained as evidence and do not shrink the main
matrix. The remaining 76 jobs then finish before full pool dispatch. Any
training or infrastructure failure stops new dispatch; already running workers
finish and preserve their records. Resume requires diagnosis of failed jobs.
This global barrier preserves a complete campaign rather than promising
evaluations of each independently completed pair.

## Source isolation and verification

Inspection base commit: `4f687f891b88bbcb8414763339ab40f45f9f5212`.
The current working tree already contains unrelated edits and untracked
research work. Use an isolated checkout/branch for implementation, record its
source explicitly, and preserve that existing work. Use the existing
`pycircuitsim` conda environment. Freeze a committed implementation before
canonical training/evaluation and retain the original dataset provenance.

Read each changed symbol, its immediate callers, and shared test helpers.
Verify meaningful changes with the relevant full-terminal, training/workflow,
checkpoint, and solver-boundary contracts. Complete a final collected test run
and a fresh assumption review; the skill's same-family review is provisional.

The [root README](../../README.md) owns commands and environment setup;
the [NN guide](../../external_compact_models/neural_network/README.md) owns
package boundaries. Follow the [test guide](../../tests/README.md),
[template guide](../../circuit_templates/README.md), and
[accuracy methodology](../accuracy/methodology.md) for gates and reporting.
Do not copy topology into evaluation scripts or alter gate thresholds to
accommodate the new architecture. Preserve every requested ERROR row and
report convergence separately from numeric accuracy.

## Final deliverables

- Small/medium/large/XL encoder–decoder models with training and LEVEL=76
  loading integration.
- Forty isolated candidate and forty matched control bundles with reproducible
  run records and verified per-scale total parameter matching.
- Complete device and circuit-template evaluation evidence against NGSPICE
  at every scale.
- Accuracy and runtime report by scale with limitations and a supported promotion or
  retention decision.
- Focused and final verification results plus a compact changelog entry if
  versioned behavior changes; the current release identity remains separate
  from this experiment.
