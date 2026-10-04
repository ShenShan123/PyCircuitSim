# Next-cycle model experiments

**W and B are rejected in all four registered bundles each.** All C/W/B
training jobs completed 200 epochs. Their eight held-out screens completed
with scientific rejections and zero infrastructure ERRORs. The separate
648-point origin screen rejects W and passes B. J is incomplete after three
training errors and one canceled candidate. Follow-up diagnosis identifies
derivative-factor overflow in two reproduced failures; training stability
remains unproven.
No circuit qualification, convergence improvement, seed expansion or checkpoint
promotion is claimed. Preserved models remain unchanged.

The [plan](../plans/2026-10-01-nn-accuracy-improvement.md) owns the experiment
sequence and acceptance rules. This report records the bounded J/W/B cycle
following the [V7.7.7 experiments](2026-10-03-v777-model-experiments.md).

## Matched experiment and provenance

- DirectNet-Full LEVEL=75, medium: six hidden layers of width 256; TSMC5/12,
  NMOS/PMOS, seed 42. Both arms use unchanged C data and frozen partitions.
- Each pair shares source, A100 UUID, normalization, sampling, optimizer and
  update count. Batch size 2048, LR 0.001, EMA 0.999, AMP off; 200-epoch cosine
  horizon and patience 201. Selection remains normalized validation loss.
- W adds the registered physical six-surface group objective: train-only p90
  scales, minimum group count 64 and amplification cap 4. Groups distinguish
  temperature, terminal, bias regime and actual PDK bin.
- Coefficients were frozen from 32 × 2048 training rows using
  `min(0.01, 0.1 × median(base-gradient norm / W-gradient norm))` at scratch
  seed 42. Calibration made no optimizer updates and consulted no held-out
  score. Its conservative objective floors are policy scales, not universal
  numerical-uncertainty measurements.

Training used `6fb108f`; W rejection screens used `d62d036`; the fresh origin
reference and comparison used `589edda`. Evaluation ran on CPU with one Torch,
OMP, MKL and OpenBLAS thread. The screening change canonicalizes relocated PDK
paths while requiring identical card hashes; training source was unchanged.

All four new C bundles reproduce the preserved C weights bit-for-bit and have
identical normalization files. The [evidence artifact](../../results/nn_accuracy_next_cycle/W_evidence_metrics.json)
records both checkpoint identities and hashes. This is a same-seed reproduction
check, not a multi-seed variability estimate.

| Bundle | Frozen W coefficient | Updates per arm | Selected epoch C → W | Job minutes C → W |
|---|---:|---:|---:|---:|
| TSMC5 NMOS | 4.1972001216680483e-6 | 466,800 | 186 → 173 | 41.12 → 35.41 |
| TSMC5 PMOS | 8.2612131888103873e-7 | 466,600 | 191 → 190 | 41.15 → 35.08 |
| TSMC12 NMOS | 8.079836186167211e-7 | 505,400 | 189 → 182 | 42.99 → 41.18 |
| TSMC12 PMOS | 4.0248794897164358e-7 | 502,600 | 184 → 190 | 43.13 → 63.89 |

Observed cost was **5.732 summed job wall-hours**: C 2.807, W 2.926. Elapsed
first start to last finish was 1.784 hours. These eight job durations do not
measure exclusive GPU utilization or establish a throughput advantage.

## Value guards and leakage

Each bundle uses exactly **50,000 validation rows**, selected once by
technology/geometry strata with seed 20261003. References are original float64
C labels and stable row IDs, never inverse-transformed float32 targets.
These are dataset-fit diagnostics; independent NGSPICE evidence comes from the
validated derivative labels and the origin comparison below.

The inherited screen uses `q = 2^-42 A`: relative-current metrics require
`|I_ref| ≥ 200q` (45.47 pA), and log errors require `|I_ref| ≥ 20q` (4.547 pA).
This declared screen quantum does not establish resolution outside the audited
scope; the [methodology](methodology.md#low-current-diagnostic-resolution) owns
that distinction. Zero predictions above the log floor reject explicitly;
none occurred in these four W off-current subsets.

Every temperature must retain all eight terminal current/charge p95 and p99
absolute-error tails within `1.02 × C + floor`, with floors `200q A` and
`1e-20 C`. Source current and charge use analytic closure. Resolved current-sign
counts cannot increase. Off-current groups use `|Vgs| < 20 mV` and
polarity-normalized `Vds > 0.3 V`; their median must be below 0.5 decades and
p95 no worse than C.

| Bundle | Value-tail failures, °C | Current-sign failures, °C | Off median ≥0.5, °C | Off p95 worsens, °C |
|---|---|---|---|---|
| TSMC5 NMOS | −25, 27, 125 | −25, 27 | −25, 27 | −25 |
| TSMC5 PMOS | −25, 27, 125 | 125 | −25, 27 | −25, 27, 125 |
| TSMC12 NMOS | −25, 125 | 125 | −25, 27 | −25 |
| TSMC12 PMOS | −25, 27, 125 | −25, 27, 125 | −25 | −25, 125 |

All twelve temperature/polarity leakage comparisons follow. Errors are absolute
log10 decades; lower is better.

| Technology | Device | °C | Off median C → W | Off p95 C → W |
|---|---|---:|---:|---:|
| TSMC5 | NMOS | −25 | 1.11889 → 1.11647 | 2.76942 → 2.77783 |
| TSMC5 | NMOS | 27 | 0.97505 → 0.90452 | 2.83580 → 2.75190 |
| TSMC5 | NMOS | 125 | 0.00121 → 0.00132 | 1.40080 → 1.19302 |
| TSMC5 | PMOS | −25 | 1.05539 → 1.13124 | 2.66579 → 2.70874 |
| TSMC5 | PMOS | 27 | 1.09286 → 1.04929 | 2.54618 → 2.62035 |
| TSMC5 | PMOS | 125 | 0.00157 → 0.00161 | 0.09319 → 0.11545 |
| TSMC12 | NMOS | −25 | 1.19770 → 1.24314 | 2.80893 → 2.99983 |
| TSMC12 | NMOS | 27 | 0.61774 → 0.69380 | 2.83609 → 2.78232 |
| TSMC12 | NMOS | 125 | 0.22824 → 0.20638 | 2.39609 → 1.98452 |
| TSMC12 | PMOS | −25 | 1.16049 → 1.07951 | 2.53516 → 2.57839 |
| TSMC12 | PMOS | 27 | 0.52674 → 0.45255 | 2.55128 → 2.40464 |
| TSMC12 | PMOS | 125 | 0.02092 → 0.00371 | 1.11694 → 1.20748 |

## Drain-current validation metrics

The following are pointwise metrics on those fixed validation subsets, **not
aggregates of device-gate configurations**. MRE includes only resolved drain
currents above `200q`. R² and range NRMSE include all 50,000 drain-current
values: `NRMSE = 100 × RMSE / (max(reference) − min(reference))`. Their
population differs from the resolved-only MRE population. Large relative
errors in weak currents can coexist with small range NRMSE.

| Bundle | Resolved MRE rows | MRE (%) C → W | R² C → W | Range NRMSE (%) C → W | Max voltage error |
|---|---:|---:|---:|---:|---|
| TSMC5 NMOS | 47,485 | 642.234 → 467.800 | 0.997628 → 0.996831 | 0.105004 → 0.121380 | N/A |
| TSMC5 PMOS | 45,885 | 219.927 → 172.280 | 0.998877 → 0.999790 | 0.053481 → 0.023101 | N/A |
| TSMC12 NMOS | 46,720 | 735.643 → 311.587 | 0.998456 → 0.999689 | 0.057578 → 0.025839 | N/A |
| TSMC12 PMOS | 46,247 | 189.924 → 156.881 | 0.995683 → 0.997912 | 0.076016 → 0.052869 | N/A |

Maximum voltage error is N/A because these evaluations prescribe device
voltages; they do not solve circuit node voltages. Unrounded metrics for all
four currents, reference ranges, row counts and maximum current errors are in
the [evidence artifact](../../results/nn_accuracy_next_cycle/W_evidence_metrics.json).
Lower drain-current MRE in every bundle does not override the local vetoes.

## Derivative safeguards

The full physical 4 × 4 terminal-current matrices are checked separately on
validation and test groups. O preserves C's original inputs, geometry, raw
labels, row identities, global device codes, partitions and ranks; the screen
verifies these arrays rather than trusting a common parent hash alone. No
held-out labels entered W training or coefficient selection.

W requires no derivative improvement. Every matrix entry's group p95 must
remain within `1.02 × C + 1e-12 S`; a reference-positive `gds > 1e-12 S` must
not become negative where C was nonnegative. **All 36 temperature/regime/
partition groups per bundle fail a derivative p95 guard.**

| Bundle | Held-out rows validation / test | Newly negative gds validation / test |
|---|---:|---:|
| TSMC5 NMOS | 3,999 / 3,977 | 230 / 249 |
| TSMC5 PMOS | 4,031 / 4,014 | 239 / 249 |
| TSMC12 NMOS | 4,315 / 4,301 | 356 / 291 |
| TSMC12 PMOS | 4,276 / 4,314 | 286 / 297 |

The separate **648-point** NGSPICE origin guard retains its existing,
more restrictive inventory and **1e-9 S on-state sign threshold**. It rejects
W at one additional point; its count must not be combined with the broad
`1e-12 S` counts above:

| Technology/device | Geometry and bias | NGSPICE gds | C gds | W gds |
|---|---|---:|---:|---:|
| TSMC12 NMOS, SVT | L=18 nm, NFIN=3, 125 °C, Vgs=0.8 V, Vds=5 mV | +2.63671 mS | +2.45810 mS | **−2.99904 mS** |

This interpolated geometry is the independent origin veto. The
[648-point report](../../results/nn_accuracy_next_cycle/source_screen/results/W_origin.json)
retains every compared point and the reference/model provenance.

## J numerical failure: initial diagnosis

All four derivative sidecars passed independent AC/two-step DC checks and
fresh loader validation. All four matched O controls completed on source
`e4285e3`. J used the registered coefficient 0.01, 128 derivative rows per
update and bounded loss cap 10, with the same 200-epoch recipe.

TSMC5 NMOS/PMOS and TSMC12 NMOS raised non-finite physical-Jacobian losses.
The remaining TSMC12 PMOS candidate was stopped pending diagnosis. These are
**three training ERRORs and one incomplete cancellation**, not accuracy
rejections or circuit convergence failures. No J bundle has a completion
marker; partial best snapshots cannot be qualified.

For TSMC5 PMOS, all 40,190 sidecar rows give finite values, derivatives and
parameter gradients at both archived best checkpoints. A synthetic example
proves that the capped loss can remain finite while float32 parameter
gradients overflow; it does not establish the original failure's cause.
The original live parameters and optimizer state were not persisted.

A bounded diagnostic replay completed 47,056 optimizer updates without
capturing a failure. Its loss trajectory differed from epoch 1, so this
does not reproduce or clear the original error. The
[diagnosis record](../../results/nn_accuracy_next_cycle/J_failure_diagnosis/diagnosis_status.json)
preserves the evidence and limitations. A read-only entrypoint audit matched
CLI defaults, thread counts, initial weights and RNG fingerprints. The fresh
TSMC5 PMOS O-control also reproduced the preserved O tensor bytes exactly;
these checks do not explain J's divergence or attribute it to GPU nondeterminism.
Subsequent training code rejects
non-finite experimental gradients before AdamW changes weights; the synthetic
regression test verifies that behavior. This guard is not a demonstrated
stability remedy and was not retroactively applied to the frozen runs.

The four O controls consumed 1.857 summed job wall-hours; the failed/stopped
J attempts consumed 0.779. The diagnostic replay added 0.307 hours. These
shared-GPU wall times are not exclusive utilization; the
[cost ledger](../../results/nn_accuracy_next_cycle/J_training_cost.json)
binds the original training records and exit codes.

## Evidence and remaining scope

- [W execution ledger](../../results/nn_accuracy_next_cycle/W_screen_runs.json):
  commands, immutable source commits, loader verification, start/end times and
  exit codes. Each scientific rejection exits 1; none is an infrastructure ERROR.
- [Complete bundle screens](../../results/nn_accuracy_next_cycle/source_screen_w/results/W_screen/):
  every rejection reason, per-terminal tail and associated raw predictions.
- [Derived metrics and artifact hashes](../../results/nn_accuracy_next_cycle/W_evidence_metrics.json)
  and [reproducible summarizer](../../results/nn_accuracy_next_cycle/summarize_W_evidence.py):
  all unrounded values, eight training records and control-reproduction checks.

The registered W recipe stops here. Its local improvements do not satisfy the
frozen tail and slope guards. J's follow-up below addresses its captured crash;
the completed B evidence follows that.
No 92-job/366-row circuit campaign was run for these arms, so this report
has no circuit convergence denominator or qualification score.

## J capture follow-up (2026-10-04)

Two fresh diagnostic runs retained the frozen source, recipe and original
GPU, stopping at the first failure or 20 epochs of updates. Every available
logged epoch matched the original at printed precision. Both stopped on the
original forward error before reaching the budget and saved the live model,
optimizer, RNG states and exact batches. Neither produced a completion marker.

| Bundle | Completed updates | Failure epoch | Largest finite predicted current |
|---|---:|---:|---:|
| TSMC5 PMOS | 38,379 | 14 | 7.25e194 A |
| TSMC12 NMOS | 33,551 | 12 | 4.56e161 A |

Each failure reduces to one derivative row. Weights, optimizer state and
inverse-transformed currents are finite; evaluating
`sqrt(scale² + current²)` overflows at the intermediate square. The opt-in J
loss now uses the equivalent `hypot(scale, current)` factor. The original
full batches have finite matrices, losses and gradients on CPU and their
original GPUs in both float32 and float64 network arithmetic. Restoring each
captured value batch and RNG state also allows its failed optimizer step to
finish with finite weights and moments. No EMA or checkpoint was updated by
those single-step diagnostics.

Three analytic large-current cases failed before the fix and pass afterward;
an additional test confirms genuinely nonfinite currents still reject.
All 1,380 collected tests pass, none skipped. The
earlier synthetic float32-gradient overflow remains guarded, but was not the
cause of these two captured failures. TSMC5 NMOS was not replayed, so its cause
is not independently established.

The two captures cost 0.339 summed job wall-hours on shared GPUs. Their
[evidence ledger](../../results/nn_accuracy_next_cycle/J_capture_v2/summary.json)
binds captures, minimized rows, source hashes and replays. These astronomical
predictions remain evidence of unstable training. The repair establishes no
accuracy improvement, stable full training, or qualified checkpoint; a bounded
stability screen must precede any new accuracy campaign.

## B geometry coverage: final rejection

**B is rejected in all four bundles.** Four matched training jobs completed
200 epochs, followed by four complete value/derivative screens. All four
screens returned scientific rejections; the separate 648-point origin guard
passed. There were **zero infrastructure ERRORs** in these five evaluations.
The [execution ledger](../../results/nn_accuracy_next_cycle/B_screen_runs.json)
records the final stop decision, exact commands, source pins and exit codes.

B adds 64 donor voltage queries per eligible NFIN=5/10 training group, with
actual PDK-bin checks at each length. Exact recovered parent-card hashes and
full parameter equality bind new labels to C's reference. Original rows,
global labels, partitions and ranks remain unchanged; NFIN=8/16 confirmation
and temperature additions were not opened.

| Bundle | New groups | Requested rows | Kept rows | Safety exclusions |
|---|---:|---:|---:|---:|
| TSMC5 NMOS | 295 | 18,880 | 18,880 | 0 |
| TSMC5 PMOS | 300 | 19,200 | 19,179 | 21 |
| TSMC12 NMOS | 319 | 20,416 | 20,416 | 0 |
| TSMC12 PMOS | 317 | 20,288 | 20,288 | 0 |
| Total | 1,231 | 78,784 | 78,763 | 21 |

All 21 exclusions are over-1 A terminal-current labels in 14 TSMC5 PMOS
groups. The initial strict attempt remains preserved; the successful retry
uses the parent's existing canonical safety policy and retains every requested
point in rejection accounting. No original row or entire new group was dropped.
The [preparation summary](../../results/nn_accuracy_next_cycle/coverage_preparation_summary.json)
and per-coordinate files under `source/results/bin_data_v2/tsmc5_pmos/rejections/`
record the exclusions.

B reuses the completed C controls above. It trains from scratch with the same
medium architecture, GPU UUID per pair, seed, optimizer, 200-epoch schedule,
EMA and selection rule. C's normalization is retained byte-for-byte, and B
uses C's full-pass update count despite the larger dataset. There is no
auxiliary loss. Generation and training used `6fb108f`; rejection and origin
screens used `589edda`, on CPU with one Torch/OMP/MKL/OpenBLAS thread.

| Bundle | Updates per arm | Selected epoch C → B | B job minutes |
|---|---:|---:|---:|
| TSMC5 NMOS | 466,800 | 186 → 178 | 22.70 |
| TSMC5 PMOS | 466,600 | 191 → 186 | 24.36 |
| TSMC12 NMOS | 505,400 | 189 → 186 | 24.12 |
| TSMC12 PMOS | 502,600 | 184 → 183 | 21.72 |

The four additional B jobs cost **1.548 summed job wall-hours**; first start
to last finish was 0.887 hours. C's 2.807 job wall-hours were already incurred
and reported above. These durations do not measure exclusive GPU utilization
or establish a speed advantage.

### B validation values and derivative guards

Each screen uses the same 50,000 C validation rows and identical C predictions
as the W comparison. The metric definitions and resolved-current populations
above therefore apply unchanged. This table measures dataset fit, not the
registered device-DC primary target.

| Bundle | MRE (%) C → B | R² C → B | Range NRMSE (%) C → B | Max voltage error |
|---|---:|---:|---:|---|
| TSMC5 NMOS | 642.234 → 999.209 | 0.997628 → 0.997513 | 0.105004 → 0.107516 | N/A |
| TSMC5 PMOS | 219.927 → 233.460 | 0.998877 → 0.999728 | 0.053481 → 0.026330 | N/A |
| TSMC12 NMOS | 735.643 → 357.733 | 0.998456 → 0.999750 | 0.057578 → 0.023190 | N/A |
| TSMC12 PMOS | 189.924 → 190.986 | 0.995683 → 0.938533 | 0.076016 → 0.286846 | N/A |

B preserves the same four-current/four-charge value-tail and resolved current-sign
guards. Its off-current median and p95 must be no worse than C at each
temperature; it does **not** inherit W's absolute 0.5-decade target. Every
bundle fails at least one value-tail and leakage regression guard. For
example, TSMC5 PMOS hot off-current p95 rises from 0.09319 to 0.15837 decades;
TSMC12 NMOS improves aggregate current error but its nominal off-current
median rises from 0.61774 to 0.69802 decades.

The held-out full-terminal derivative population is identical to W's. No
derivative improvement is required, but entrywise group p95 must remain within
`1.02 × C + 1e-12 S`, without newly negative resolved-positive gds.

| Bundle | Held-out rows validation / test | Derivative p95 groups failing / 36 | Newly negative gds validation / test |
|---|---:|---:|---:|
| TSMC5 NMOS | 3,999 / 3,977 | 36 / 36 | 257 / 222 |
| TSMC5 PMOS | 4,031 / 4,014 | 32 / 36 | 259 / 203 |
| TSMC12 NMOS | 4,315 / 4,301 | 36 / 36 | 268 / 258 |
| TSMC12 PMOS | 4,276 / 4,314 | 35 / 36 | 224 / 300 |

The separate [648-point origin comparison](../../results/nn_accuracy_next_cycle/source_screen/results/B_origin.json)
found **zero new negative on-state gds points** at its `1e-9 S` reference
threshold and passed. That narrower result cannot clear the broader held-out
derivative and value regressions above; the inventories and sign thresholds
are different.

The [complete B evidence](../../results/nn_accuracy_next_cycle/B_evidence_metrics.json)
retains unrounded metrics for all four currents, all twelve leakage groups,
guard counts, training costs and artifact hashes. Its
[summarizer](../../results/nn_accuracy_next_cycle/summarize_B_evidence.py)
checks completed ledgers, checkpoint identities, normalization and saved
prediction hashes before producing those numbers.

The registered B recipe stops here. The required early guards failed, so the
**56-row device-DC primary and 92-job/366-row circuit pilot were not run**.
The proposed 5% worst-device-error reduction was therefore not measured.
There is no circuit convergence result, confirmation result, seed expansion
or checkpoint promotion for B.
