# KCL-projected four-current screen (2026-10-04)

**Rejected in all four bundles.** Arm K learns all four terminal currents and
removes their KCL residual by magnitude-weighted least squares,
`w_k = σ_k²(s_k² + I_k²)`. It meets the registered hot source-current target
in every bundle but fails the existing value, sign and derivative vetoes.
No circuit screen, seed expansion or promotion follows. The
[plan](../plans/2026-10-01-nn-accuracy-improvement.md) owns the registration;
the preceding source-basis arm is in the
[S report](2026-10-04-source-basis-screen.md).

## Matched run

Same protocol as S: DirectNet medium, TSMC5/12 × NMOS/PMOS, frozen C data,
seed 42, 200 epochs, clean commit `cd68101`, each C retrain and candidate on
the preserved C's A100. All eight jobs exited 0, and the four C retrains
reproduce the preserved C bit-for-bit. The screen is
`scripts/screen_current_basis_candidate.py --basis kcl`, run on CPU with one
thread. Before training, a Codex review (`gpt-6-sol`) found no functional
defect and required screen/runtime parity tests, which were added. Artifacts
are in `results/nn_accuracy_kcl_closure/`.

## Results

Ratios are K/C on validation rows. gds p99 pools all held-out validation
derivative rows.

| Bundle | 398 K `i_s` p95 / p99 | 398 K `i_d` p95 | Off median 248 K, C → K | Off median 300 K, C → K | gds p99, C / K | New negative gds |
|---|---:|---:|---:|---:|---:|---:|
| TSMC5 NMOS | 0.16 / 0.12 | 1.57 | 1.12 → 0.56 | 0.98 → 0.41 | 3.6 / 554 mS | 978 |
| TSMC5 PMOS | 0.014 / 0.006 | 0.90 | 1.06 → 0.56 | 1.09 → 0.35 | 11.9 / 625 mS | 730 |
| TSMC12 NMOS | 0.17 / 0.090 | 0.65 | 1.20 → 0.78 | 0.62 → 0.52 | 8.2 / 73 mS | 907 |
| TSMC12 PMOS | 0.062 / 0.026 | 1.46 | 1.16 → 0.64 | 0.53 → 0.18 | 17.1 / 434 mS | 789 |

- **Against S.** K keeps most of S's hot-source gain. Hot drain p95 improves
  on TSMC5 (S: 2.77 / 1.24 of C), and every cold/nominal off-current median
  still falls. New negative gds rise in every bundle (S: 382–668).
- **Attribution (diagnostic).** On TSMC5,
  [`gds_attribution.py`](../../results/nn_accuracy_kcl_closure/gds_attribution.py)
  compares C, K's raw drain head and K's projected drain on the same rows.
  The raw head carries the regression: pooled gds p95 is 31–62 mS against
  C's 0.6–1.9 mS, and the projection slightly reduces it. All 345 TSMC5
  NMOS rows with error above 50 mS lie at 398 K, |Vds| ≤ 5 mV and
  Vg 0.36–1.3 V, spread over NFIN 2/3/4/6/12 (12/67/44/99/123 rows). There
  hot gate tunneling dominates (Id = −Ig up to 93 mA). At the worst rows the
  reference gds is +0.34 S, C gives +0.37 S and K about −4.4 S.

## Interpretation

Neither changed closure fixes the drain slope. In K the regression sits in
the independently trained drain head itself, at hot Vds ≈ 0, where the
inverse asinh multiplies any normalized slope error by up to ~0.1 A. The
cause is unproven. The extra source task, selection on seven-head validation
loss, and the different initial trunk weights of a seven-output network are
all live explanations. A Codex results review (`gpt-6-sol`,
`results/research_pipeline_kcl_20261004/review3.md`) confirmed the
rejection and the aggregate attribution.

Allowed claim: in these matched, single-seed fixed-bias screens, S and K
substantially improve hot-source error but both fail drain-related vetoes;
neither establishes a cause, circuit accuracy or a promotable checkpoint.

## Follow-up diagnostic: source-task interference (2026-10-04)

The diagnostic ran four TSMC5 NMOS jobs on commit `4699ebc`, all exit 0:
seven-head K with the source-current loss active (K7a) or masked (K7m)
from training and selection, at seeds 42 and 7. Each seed pair shares a
GPU, initialization and batches. It reads back raw drain-head gds error
on the K screen's held-out rows; the region is 398 K, |Vds| ≤ 5 mV
(1,368 of 7,976 rows). Artifacts are in `results/nn_accuracy_kcl_diagnostic/`
(`readback_s42.json`, `readback_s7.json`, `baseline_readback.json`).
Decision thresholds were frozen in the plan before training.

| Run | Hot-region gds p99 (selected) | Best every-10th-epoch snapshot | All-row gds p99 | Negative where ref > 0, hot / all |
|---|---:|---:|---:|---:|
| C (preserved) | 12.1 mS | — | 3.7 mS | 16 / 794 |
| K7a, seed 42 (= K, bit-for-bit) | 2,154 mS | 133 mS (epoch 10) | 635 mS | 528 / 1,334 |
| K7m, seed 42 | 8.3 mS | 8.3 mS | 3.5 mS | 18 / 842 |
| K7a, seed 7 | 515 mS | 216 mS (epoch 10) | 128 mS | 237 / 1,058 |
| K7m, seed 7 | 12.0 mS | 11.9 mS | 4.0 mS | 22 / 902 |

- **Source-task interference is confirmed at both seeds** (K7a/K7m = 260×
  and 43×). With the source loss masked, the same seven-head network
  matches C.
- Seven-head initialization or trajectory alone does not explain the
  failure: K7m stays ≤ 12 mS.
- Checkpoint selection does not explain it either: no K7a snapshot falls
  below 133 mS. The error is smallest at epoch 10 and grows as the source
  head learns.
- The seed changes the magnitude about 4× but not the effect.

Learning the source current with the shared DirectNet trunk corrupts the
drain slope at hot Vds ≈ 0, where the source label is the small remainder
of two ~0.1 A gate-tunneling currents. This is a diagnostic on one bundle,
not a gate; no checkpoint is qualified.

## K2: separate source network (2026-10-05)

**Rejected in all four bundles** under the unchanged vetoes. K2 keeps K's
closure but predicts `i_s` with an independent 128-wide MLP fed a detached
tech embedding. Its main network is the default DirectNet, with C's
initialization and random stream. It ran on clean commit `4388793`; all eight
jobs exited 0, and the four C retrains reproduce bit-for-bit. Artifacts are in
`results/nn_accuracy_kcl_split/` (`summary.json`, `screen/`,
`hot_readback_tsmc5_nmos.json`). Under decision 3 the registered primary was
a ≥ 20% fall in the cold and nominal off-current median, not a hot target.

| Bundle | Off median 248 K, C → K2 | Off median 300 K, C → K2 | Drain gds p95 / p99, C → K2 | Derivative groups breached | New negative gds |
|---|---:|---:|---:|---:|---:|
| TSMC5 NMOS | 1.12 → 0.30 | 0.98 → 0.18 | 0.61 / 3.6 → 2.27 / 5.5 mS | 36/36 | 330 |
| TSMC5 PMOS | 1.06 → 0.13 | 1.09 → 0.12 | 1.94 / 11.9 → 2.33 / 11.9 mS | 36/36 | 452 |
| TSMC12 NMOS | 1.20 → 0.70 | 0.62 → 0.32 | 1.99 / 8.2 → 2.17 / 7.6 mS | 35/36 | 435 |
| TSMC12 PMOS | 1.16 → 0.31 | 0.53 → 0.11 | 2.79 / 17.1 → 3.33 / 23.5 mS | 33/36 | 329 |

- **Primary met in every bundle.** This is the largest cold/nominal
  leakage gain of any arm (to 0.11–0.70 decades).
- **The drain-slope collapse is fixed.** Pooled drain gds is near C. In K's
  failing TSMC5 NMOS region (398 K, |Vds| ≤ 5 mV) the projected drain gds
  p99 is 9.8 mS against C's 12.1 mS (K: 2,154 mS), and negative gds where
  the reference is positive fall from C's 794 to 550 rows.
- **Value-tail vetoes fail at every temperature in every bundle.** The worst
  terminals are often charges (qg/qd p95/p99 up to 2.1×), whose heads train
  with essentially C's objective. Together with the earlier-family re-try's
  near-null E5 arm, this suggests the single-seed 1.02× guards sit at
  retraining-noise level. Plan proposal 7 calibrates them from seed spread
  and can re-score these stored arrays without retraining.
- **Cost:** +26% parameters, about 2× single-row CPU Jacobian evaluation.
