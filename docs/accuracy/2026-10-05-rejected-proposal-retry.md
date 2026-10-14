# Rejected-proposal retry — 2026-10-05

Status: **closed 2026-10-13; every arm rejected, no model promoted**. Every
in-scope proposal ran on both DirectNet-Full (LEVEL=75) and BSIM-AR-Full
(LEVEL=76), with separate controls and verdicts. The 2026-10-08 continuation
added BSIM-AR full-budget O/C, W_bounded and E1–E7 ports; final verdicts for
every arm are in the plan's retry ledger. Only W_bounded's code is kept on
`main` (opt-in); the rest is archived at tag `archive/accuracy-retry-20261005`. The
[parent plan](../plans/2026-10-01-nn-accuracy-improvement.md) owns scope and
acceptance. Artifacts are in `results/nn_accuracy_retry_20261005/`.

## Completed DirectNet re-evaluation

Completed bundles were re-evaluated using clean runtime `4388793`, new
NGSPICE 45.2 references on the identical BSIM-CMG OSDI, explicit checkpoint
pins and CPU inference with one OMP/MKL/Torch thread. The origin reference
contains 648 points. Each circuit pilot contains **84 jobs/358 rows**, obtained
by excluding OMP 2/4 repeat probes from the historical 92-job inventory. This
is a separately declared single-thread pilot, not the original strict-thread
campaign or five-technology qualification.

Every pilot below is one complete fresh pass. ERROR rows retain their slots
and never contribute numerical error metrics. The preserved shipped control
and retrained C produce the same row verdicts in this pass.

| DirectNet arm | Qualification rows passed | ERROR rows | Lost solver convergence vs C | Gained solver convergence vs C | Decision at this seed |
|---|---:|---:|---:|---:|---|
| C |120/122|19|—|—|Matched reference candidate|
| Preserved |120/122|19|0|0|Unchanged default|
| O |121/122|22|15|13|Rejected: convergence loss|
| B |120/122|21|9|6|Rejected: convergence loss|
| SB |121/122|9|4|12|Rejected: convergence loss|
| Historical K2 |122/122|3|0|13|Promising pilot; attribution confounded|
| Corrected K2 |122/122|5|2|13|Rejected: fails strict no-loss rule (4/4 seeds lose 2–4 rows)|

Characterizability and solver convergence are separate. Relative to C,
O recovers 12 and loses 15 characterizable rows; B recovers 8 and loses 10;
SB recovers 15 and loses 5; historical K2 recovers 16 and loses none.
All characterizability counts include metric/reference validity, which is
why they do not equal candidate solver-convergence counts.

The complete paired rows, including MRE, R², NRMSE and maximum-error fields
with their original per-case units, are in
`comparisons/pilot_C_vs_{preserved,O,B,SB,K2}.json`. Do not combine `max_err`
across AC gain, current and voltage cases as if all were voltage errors.

Fresh Miller AC gain errors, TSMC5 / TSMC12:

| Arm | Gain error (dB) | Gate result |
|---|---|---|
| C |11.8636 /4.6437|FAIL /FAIL|
| O |5.2020 /0.1117|FAIL /PASS|
| B |17.1827 /8.9928|FAIL /FAIL|
| SB |0.3803 /12.2900|PASS /FAIL|
| Historical K2 |0.0121 /2.1535|PASS /PASS|
| R (large) |0.2701 /11.4989|PASS /FAIL|

Every listed Miller candidate OP converged. R's matched large truncated-
schedule control had 15.8813 / 18.7093 dB errors. S's selected tensors are
identical to R in all four bundles and its fresh Miller results match R.

Fresh origin checks reject N, W, R and K with respectively **1, 1, 4, 42** new
negative resolved on-state gds points. O, B, SB and historical K2 pass this
origin sign screen. These results do not replace their other guards.
Representative failures remain well above the numerical floor: N predicts
−5.362mS against+2.664mS at TSMC12 NMOS,125°C,L18nm,NFIN3,Vds 1 mV;
W predicts−2.999mS against+2.637mS at the same geometry and Vds 5 mV.
The point inventories, references, predictions and provenance are under
`source/results/origin_reference.*` and `source/results/origin_retry/`.

## K2 random-state confound

The source MLP was initialized with `torch.manual_seed` inside
`torch.random.fork_rng(devices=[])`. That fork restores only CPU state,
while `manual_seed` also resets CUDA. A100 checks reproduced altered CUDA
state in both the historical DirectNet implementation and the initial
BSIM-AR port. Therefore historical K2 also changes GPU shuffles/dropout;
the claim that all subsequent random draws match C is withdrawn.

Its measured circuit gains above remain observations. They are insufficient
to attribute the gain cleanly to source-task isolation. The experimental
branch changes initialization to CPU-generator-only seeding. Actual CUDA
canaries pass for both architectures; fresh matched controls and K2 trials
ran from clean commit `db0ac13`. The corrected DirectNet pilot is now
complete: 122/122 qualification rows pass, with 16 recovered characterizable
rows and two lost solver convergences. The two losses are TSMC5 beta-multiplier
supply sweeps at 0.005 V (ramp) and 0.025 V (down-sweep). Its Miller gain errors
are 1.0637 dB (TSMC5) and 0.2955 dB (TSMC12), both PASS. The fresh origin sign
screen passes; tight raw value/Jacobian screens remain REJECTED. This does
not satisfy the strict no-convergence-loss rule and is not a promoted result.
Seed replication (all 4 seeds lose 2–4 rows) and BSIM-AR (all 4 seeds fail
origin) both reject K2.

## Calibration and both-family work

C seeds 7/17/123 use the original frozen C data, original per-bundle A100
UUIDs, commit `4388793` and the 200-epoch DirectNet recipe. All four seed 7
controls breach the original screen despite no added mechanism. All 12 retrains and the complete three-seed descriptive envelope are now
complete. Every clean retrain is rejected under the old vetoes, with
392–684 newly negative resolved gds rows relative to C42. Historical K2
exceeds the observed spread in 137/121/77/122 of 630 metric coordinates
for TSMC5 NMOS/PMOS and TSMC12 NMOS/PMOS respectively. Counts include
rounding-scale excesses; this does not establish a calibrated screen pass.
Details are in `calibrated_readout.json`. Its coordinatewise signed error deltas
are descriptive seed spread, not confidence bounds or revised qualification
thresholds. Negative-slope locations and magnitudes remain separate.

The BSIM-AR port now handles canonical versus charge-first ordering,
source/KCL bases, isolated source MLP, physical-J and worst-group losses,
and frozen normalization/update counts. The J auxiliary pass uses math SDPA:
the installed Flash Attention backend fails second derivatives. Split
Transformer gradients are clipped separately so source gradients cannot
rescale main-network updates. These are experimental implementations;
contract and smoke tests are not accuracy evidence.

The first both-family queue has 28 jobs: corrected Direct C/K2 seed 42, BSIM-AR
C/K2 seed 42, and BSIM-AR C seeds 7/17/123. Direct uses 200 epochs. BSIM-AR uses a
registered 50-epoch/cosine50 exploratory budget with matched controls; its
seed spread cannot calibrate other budgets or DirectNet. Full-budget
confirmation is required before promotion. Remaining rejected arms and new
proposals still require both-family execution. J_small is registered but
has not launched; its waiting supervisor was stopped before any child to
prioritize the corrected K2 and BSIM-AR work.

## Verification and limits

The reviewed training code is frozen in `dual_train_source/` at `db0ac13`.
Focused runs passed 91 contracts, then 61 trainer/entrypoint checks, then 17 tests
including real A100 RNG canaries; these counts overlap and must not be summed.
PyTorch pin-memory deprecation warnings were present; those runs skipped no
tests. A tiny A100 J double-backward check passed with finite gradients.

Initial 4096-row real-data smokes stopped before training because the dataset
has 8132 sampling strata. Corrected 16384-row, one-epoch CPU smokes completed
and reloaded both family bundles. They validate infrastructure only.

No new BSIM-AR accuracy result, multi-seed model
qualification or five-technology promotion is claimed yet. Follow
`EXPERIMENT_TRACKER.md`, `queue_state.json`, `dual/queue_state.json` and the
review files within the run directory for ongoing execution.

## Forced-reference-bias diagnostic (DirectNet)

This diagnostic uses fresh NGSPICE OP/AC on the saved, parity-checked Miller
decks and the unchanged CPU one-thread runtime. It does not count as a gate:
the NN response at forced reference voltages is not its own fixed point.

| Model | Technology | Natural gain error (dB) | Forced-reference-bias error (dB) | Own augmented-MNA residual infinity norm |
|---|---|---:|---:|---:|
| Matched C42 | TSMC5 | 11.8636 | 3.9068 | 3.04e-12 |
| Matched C42 | TSMC12 | 4.6437 | 3.1616 | 1.10e-12 |
| Corrected K2 | TSMC5 | 1.0637 | 0.7286 | 1.34e-12 |
| Corrected K2 | TSMC12 | 0.2955 | 0.0552 | 2.13e-12 |

The residual maximum includes KCL rows in amperes and ideal-source constraint
rows in volts, with source currents fitted; it is not a dimensionless error.
The control's small own residual and improved forced-bias gain satisfy the
DirectNet prerequisite for exploring resolved secants. BSIM-AR needs its own
diagnostic before that proposal can launch. K2's two beta-multiplier losses
still prevent acceptance. Evidence: `results/nn_accuracy_retry_20261005/forced_miller/`.

The untrained PDK-bin proposal's reference audit covers all 1,160 unique
geometry/variant combinations across the four bundles. Seventeen missing
historical card copies were recovered by changing only generation-time and
source-checkout comments until their exact previously recorded SHA matched;
no model parameters were changed. The fresh generated cards match the frozen
cards after excluding only those two comment lines. Audit artifacts and the
failed first lookup remain under `results/nn_accuracy_retry_20261005/`.

## Conditional current/charge separation: not triggered

All eight training-only diagnostics completed. None met the preregistered
trigger (median cosine below -0.1 and at least 24/32 negative batches).

| Family | Bundle | Negative batches / 32 | Median gradient cosine |
|---|---|---:|---:|
| direct | tsmc12_nmos | 13 | 0.014084 |
| direct | tsmc12_pmos | 16 | 0.000453 |
| direct | tsmc5_nmos | 17 | -0.002347 |
| direct | tsmc5_pmos | 13 | 0.020530 |
| transformer | tsmc12_nmos | 0 | 0.129164 |
| transformer | tsmc12_pmos | 0 | 0.172053 |
| transformer | tsmc5_nmos | 0 | 0.228337 |
| transformer | tsmc5_pmos | 0 | 0.108553 |

This measures unweighted normalized-MAE gradients on shared parameters with
stochastic regularizers disabled; it is not the exact BNI/LDS-weighted
production objective. It does not establish that conflicts never occur.
The registered conditional split-network proposal is rejected for this cycle
because its trigger is absent; no split-network implementation was added.
Evidence: `results/nn_accuracy_retry_20261005/gradient_conflict/summary.json`.
The separate zero-drain-plus-secant conditional proposal was never
triggered: no arm produced its leakage–slope prerequisite.

## BSIM-AR matched-bias diagnostic

Both C42 operating points converged. These are the same forced-reference-bias
diagnostics described above, not additional circuit passes.

| Technology | Natural gain error (dB) | Forced-bias gain error (dB) | Own augmented-MNA residual infinity norm |
|---|---:|---:|---:|
| TSMC5 | 38.676951 | 8.531194 | 1.42e-11 |
| TSMC12 | 0.023717 | 0.758769 | 1.09e-11 |

TSMC5 supports the resolved-secant prerequisite: a small own residual and
improved gain at reference bias. TSMC12 is a counterexample, with worse
forced-bias error, showing that natural-bias agreement can include error
cancellation. Proposal 6 will cover both technologies and polarities in both
families; this diagnostic does not justify choosing only the favorable case.
The trial is registered in `results/nn_accuracy_retry_20261005/SECANT_SPEC.md`.

## BSIM-AR corrected K2: preserved-control origin check

The seed-42, 50-epoch candidate fails the complete 648-point origin guard
against the preserved BSIM-AR model: **48 new negative resolved on-state gds
points** (TSMC5 PMOS 10; TSMC12 NMOS 14; TSMC12 PMOS 24). It is not eligible
for promotion at this budget. The complete same-budget C42 comparison also
finds the same 48 new negative points, with the identical per-bundle counts.
Candidate current, conductance and capacitance arrays are bit-identical across
the two comparisons. Thus the guard failure also holds within the matched
50-epoch recipe; it is not explained solely by comparing training budgets.
The registered seed replication confirms it: all 4 seeds fail origin (30–48
new negative gds).

The first attempt was an infrastructure ERROR: the preserved V7.7.1 markers
carry dataset provenance but predate `training.tech_scope`. The repaired
evaluator validates the original dataset and completion checksums, source
commit, technology and polarity through explicit `--control-data-dir`; it
does not edit checkpoints or infer missing training metadata. All eight
preserved bundle checks and 17 tests passed. A new reference was prepared
under evaluator commit `b4e1edc`; physical inventory and thresholds are unchanged.

Evidence: `results/nn_accuracy_retry_20261005/origin_eval_source/results/dual/transformer_K2_rng_s42_preserved_v2.json`.
The original failure log and `.failure.json` are retained under the older
`dual_eval_source` outputs.

Matched origin evidence: `results/nn_accuracy_retry_20261005/origin_eval_source/results/dual/transformer_K2_rng_s42_matched_v2.json`.

## Signed drain warp (proposal 4), DirectNet seed 42

Paired against its matched N control (O data, `s_id`=1e-7 A, same source
`c9fa5c7`) on the 84-job/358-row single-thread pilot. **Rejected: lost
convergence.**

| Check | Result |
|---|---|
| Raw matched screen | REJECTED 4/4 (old vetoes; noise-level per calibration) |
| Origin, vs matched N / vs preserved | SCREEN_PASS / SCREEN_PASS |
| Qualification rows, N control → Warp | 122/122 → 122/122 |
| ERROR rows, N control → Warp | 6 → 16 |
| Converged rows vs N control | 15 lost, 5 gained |
| Converged rows vs preserved | 7 lost, 10 recovered; both Miller rows gained PASS |

Losses vs N concentrate in TSMC5 (LDO 4, unity-gain buffer 2, diff-pair 2,
SRAM write margin 2, NOR2, 12-T buffer) and TSMC12 (SRAM write margin 2,
NAND2). Evidence: `proposal_source/results/proposal_evaluation_v2/state.json`
and `comparisons/pilot_proposal_direct_{N_control_s42,preserved}_vs_proposal_direct_Warp_s42.json`
under the run directory. BSIM-AR Warp is also rejected: 4 new negative
origin gds.

## PDK-bin identity (proposal 5), DirectNet seed 42

Paired against its matched C control (unchanged C data, source `c9fa5c7`) on
the same pilot. The matched control reproduces the preserved model's row
verdicts exactly. **Rejected: lost convergence.**

| Check | Result |
|---|---|
| Raw matched screen | REJECTED 4/4 (old vetoes; noise-level per calibration) |
| Origin, vs matched C / vs preserved | SCREEN_PASS / SCREEN_PASS |
| Qualification rows, C → PDK | 120/122 → 121/122 (TSMC12 Miller gains PASS) |
| ERROR rows, C → PDK | 19 → 23 |
| Converged rows vs C | 14 lost, 8 gained |

Losses: TSMC5 LDO (4 rows), beta multiplier (3), cascode stack (3), NAND2;
TSMC12 12-T buffer (2), diode load. Evidence: `proposal_evaluation_v2/state.json`
and `comparisons/pilot_proposal_direct_C_control_s42_vs_proposal_direct_PDK_s42.json`.
BSIM-AR PDK is also rejected: 7 new negative origin gds.

## Physical Jacobian (J_small), DirectNet seed 42

The repaired J objective now trains to completion on all four bundles (no
overflow). Paired against its matched O_J control (O data, same source
`afeda63`). **Rejected: lost convergence.**

| Check | Result |
|---|---|
| Raw matched screen | REJECTED 4/4 (old vetoes; noise-level per calibration) |
| Origin vs matched control | SCREEN_PASS |
| Qualification rows, O_J control → J_small | 121/122 → 122/122 (TSMC5 Miller gains PASS) |
| ERROR rows | 22 → 29 |
| Solver convergence vs control | 16 lost, 6 gained |

Losses: ideal diff pair (all 4 rows in each technology), TSMC12 LDO (4),
TSMC12 active-load diff pair NMOS (2), TSMC5 SRAM write margin (2).
Evidence: `dual_eval_source/results/remaining_evaluation_v2/` and
`comparisons/pilot_remaining_v2_direct_O_J_control_vs_remaining_v2_direct_J_small.json`.

BSIM-AR J_small (2026-10-11) is also **rejected**: origin SCREEN_PASS, but vs
its O_J control 32 rows lost, 2 gained, and 3 new qualification failures
(opamp_ac open loop in both technologies, TSMC12 opamp transfer).

## BSIM-AR seed calibration (proposal 1)

C seeds 7/17/123 (50-epoch/cosine50, medium, commit `db0ac13`) screened
against C42. Like DirectNet, **every retrain fails the old raw screen**, so
those vetoes measure retraining noise for this recipe.

| Bundle | New negative resolved gds, seeds 7 / 17 / 123 | Corrected K2 coordinates beyond C spread (of 630) |
|---|---|---|
| TSMC5 NMOS | 419 / 371 / 288 | 77 |
| TSMC5 PMOS | 529 / 801 / 490 | 89 |
| TSMC12 NMOS | 1,063 / 397 / 565 | 119 |
| TSMC12 PMOS | 316 / 358 / 517 | 103 |

The envelope is descriptive (coordinatewise max of seed deltas), not a
confidence bound; qualification thresholds are unchanged. K2's separate
origin rejection (48 new negative on-state gds, re-confirmed under evaluator
`afeda63`) stands. BSIM-AR SB, K and B fail origin (6, 19 and 9 new negative
gds); W stopped on a non-finite gradient and was replaced by W_bounded.
Evidence: `dual/transformer_calibrated_readout.json`.

## Corrected K2 replication, DirectNet

Each seed is paired with a C retrained at the same seed and source (`c9fa5c7`).

| Seed | Origin (matched / preserved) | Qualification, C → K2 | Lost vs matched C | Gained vs matched C |
|---|---|---|---|---|
| 42 | PASS / PASS | 120 → 122 | 2 (TSMC5 beta multiplier supply ramp, supply down) | 13 |
| 7 | PASS / PASS | 121 → 122 | 4 (same two beta sweeps; TSMC5 12-T buffer settling, closed-loop AC) | 9 |
| 17 | PASS / PASS | 121 → 121 | 3 (TSMC5 beta supply down; NAND2 input B in both technologies) | 8 |
| 123 | PASS / PASS | 121 → 122 | 4 (TSMC12 beta supply ramp and down; TSMC12 active-load diff pair PMOS 2) | 34 |

Every seed loses convergence, and a beta-multiplier supply sweep is lost at
every seed, so this is a K2 effect, not seed noise. **Corrected K2 is rejected
for DirectNet** under the strict no-loss rule, despite consistent qualification
and Miller gains and more recovered than lost rows at each seed. Evidence: `proposal_evaluation_v2/state.json`.

## BSIM-AR W: training ERROR

The calibrated worst-group objective (coefficient fixed by the BSIM-AR W
calibration, source `afeda63`) raises the trainer's own guard
`non-finite experimental objective gradient before optimizer update` in
epoch 1 of the TSMC5 PMOS sanity run. A second run on the same A100 reproduced
it exactly, so it is a stability failure of the objective, not
infrastructure. The bundle has no checkpoint, the W group cannot be screened,
and W is not evaluable for BSIM-AR in this registration. Logs:
`remaining/logs/transformer_W_tsmc5_pmos_sanity{,_repro_20261007}.log`.

## BSIM-AR warp and PDK-bin (proposals 4–5), seed 42

Both fail the origin guard against their matched controls and the preserved
model; no circuit pilot runs. Signed drain warp: **4** new negative resolved
on-state gds points. PDK-bin identity: **7**. Raw matched screens are
REJECTED 4/4 for both (noise-level per calibration). Evidence:
`origin_eval_source/results/proposals/transformer_{Warp,PDK}_s42_{matched,preserved}.json`.

## BSIM-AR rejected-arm retries: origin stage (seed 42, 50 epochs)

Each arm is paired with its matched C (or O) retrained at source `afeda63`.
The matched C's 84-job pilot is complete.

| Arm | Origin (new negative on-state gds) | Raw screen | Coordinates beyond C seed spread (of 630, per bundle T5n/T5p/T12n/T12p) | Status |
|---|---|---|---|---|
| O | PASS (0) | not applicable (dataset lineage differs) | — | Circuit pilot running |
| SB | REJECTED (6) | REJECTED 4/4 | 292 / 155 / 197 / 117 | **Rejected** |
| K | REJECTED (19) | REJECTED 4/4 | 127 / 199 / 167 / 58 | **Rejected** |
| W | — | — | — | **Training ERROR** (above) |
| Corrected K2, seed 7 | REJECTED (30, vs matched C7 and preserved) | REJECTED 4/4 | — | **Rejected** |
| Corrected K2, seed 17 | REJECTED (42, vs matched C17 and preserved) | REJECTED 4/4 | — | **Rejected** |
| Corrected K2, seed 123 | REJECTED (43, vs matched C123 and preserved) | REJECTED 4/4 | — | **Rejected** |
| B | REJECTED (9) | REJECTED 4/4 | 128 / 146 / 184 / 75 | **Rejected** |

Evidence: `dual_eval_source/results/remaining_evaluation_v2/`,
`dual/transformer_calibrated_readout.json`, `origin_eval_source/results/proposals/`.

## BSIM-AR O: circuit pilot

| Comparison (84 jobs/358 rows) | Qualification | ERROR rows | Converged rows lost / gained | New qualification failures |
|---|---|---|---|---|
| Matched 50-epoch C → O | 118 → 121 | 43 → 10 | 0 / 31 | none |
| Preserved V7.7.1 → O | 120 → 121 | 17 → 10 | 5 / 11 | TSMC5 NMOS +125 °C parametric DC |

Gained passes include TSMC5 Miller AC open loop in both comparisons. Against
the preserved model O loses TSMC5 12-T buffer settling, TSMC12 SRAM write
margin (2) and TSMC12 beta-multiplier supply ramp/down. **Rejected** under the
acceptance rule (loss against the preserved baseline). The matched 50-epoch
C is itself far weaker than the preserved model (43 vs 17 ERROR rows), so the
large matched gain partly reflects the short pilot budget; a full-budget
O/C pair would be needed to attribute it. Evidence:
`comparisons/pilot_remaining_v2_transformer_C_vs_remaining_v2_transformer_O.json`
and `comparisons/pilot_transformer_preserved_vs_remaining_v2_transformer_O.json`.

Corrected K2 is therefore rejected for **both** families: DirectNet loses
convergence at all four seeds; BSIM-AR fails the origin guard at all four.
The BSIM-AR seed-spread readout is complete (`COMPLETE_WITH_UNAVAILABLE_CANDIDATES`;
W unavailable because its training failed).

## Resolved secants (proposal 6), DirectNet seed 42

Paired against its matched O control (same source `562713a`, 200 epochs); circuit
runtime `c9fa5c7`. **Rejected under the strict no-loss rule**, but it is the
best DirectNet circuit result in this retry.

| Comparison | Qualification | ERROR rows | Lost / gained convergence | Lost rows |
|---|---|---|---|---|
| Matched O → Secants | 121 → 122 | 22 → 8 | 4 / 15 | TSMC5 NOR2, unity-gain buffer (2); TSMC12 beta supply ramp |
| Preserved → Secants | 120 → 122 | 19 → 8 | 3 / 12 | TSMC5 beta supply ramp/down; TSMC12 NAND2 |

Origin passes against both controls; raw screens REJECTED 4/4 (noise-level).
Both Miller AC rows PASS against the preserved baseline. Evidence:
`secant_source/results/secant_evaluation_v2/state.json`.

## BSIM-AR N: circuit pilot

Origin passes. **Rejected**: N loses convergence against both its matched O
and the preserved model.

| Comparison (84 jobs/358 rows) | Qualification | ERROR rows | Converged rows lost / gained | New qualification failures |
|---|---|---|---|---|
| Matched O → N | 121 → 121 | 10 → 22 | 14 / 2 | none |
| Preserved V7.7.1 → N | 120 → 121 | 17 → 22 | 19 / 11 | TSMC5 NMOS +125 °C parametric DC |

Losses vs O: TSMC5 NOR2, 5-T OTA buffer (3), LDO (4); TSMC12 ideal diff pair
(4), NAND2, NOR2. Vs preserved it also loses TSMC5 12-T buffer settling, TSMC12
SRAM write margin (2) and beta-multiplier supply ramp/down.
Evidence: `comparisons/pilot_remaining_v2_transformer_O_vs_remaining_v2_transformer_N.json`
and `comparisons/pilot_transformer_preserved_vs_remaining_v2_transformer_N.json`.
