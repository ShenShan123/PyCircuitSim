# Source-current basis screen (2026-10-04)

**Rejected in all four bundles.** The arm learns `i_s, i_g, i_b` and derives
`i_d` by KCL, instead of learning `i_d` and deriving `i_s`. It met its
registered primary target in every bundle but fails the existing value-tail,
sign and derivative vetoes. No circuit screen, seed expansion or promotion
follows. The [plan](../plans/2026-10-01-nn-accuracy-improvement.md) owns the
registration.

## Matched run

- DirectNet medium, TSMC5/12 × NMOS/PMOS, frozen C data and partitions,
  seed 42, 200 epochs, cosine 200, EMA 0.999, batch 2048, LR 1e-3, AMP off.
- Clean commit `dd34387`. Per bundle, a C retrain and the candidate ran
  concurrently on the preserved C's A100 UUID. All eight jobs exited 0.
- All four C retrains reproduce the preserved C weights and normalization
  bit-for-bit, so the default drain basis is unchanged by the new option.
- Screen: `scripts/screen_current_basis_candidate.py`, CPU, one thread;
  50,000 stratified validation rows per bundle, and held-out validation/test
  full-Jacobian rows from the checked derivative sidecars. Artifacts:
  `results/nn_accuracy_source_basis/` (`summary.json`, `screen/*.json`).

## Results

Ratios are candidate/control. The primary target was a ≥ 5% fall in both
398 K source-current p95 and p99 absolute validation errors in every bundle.
Off-current medians are |log10| decades on resolved off-state rows.

| Bundle | 398 K `i_s` p95 / p99 | Off median 248 K, C → S | Off median 300 K, C → S | 398 K `i_d` p95 | gds p95, group median | New negative gds |
|---|---:|---:|---:|---:|---:|---:|
| TSMC5 NMOS | 0.073 / 0.067 | 1.12 → 0.53 | 0.98 → 0.38 | 2.77 | 2.42 | 440 |
| TSMC5 PMOS | 0.0095 / 0.0033 | 1.06 → 0.60 | 1.09 → 0.40 | 1.24 | 1.49 | 382 |
| TSMC12 NMOS | 0.17 / 0.097 | 1.20 → 1.02 | 0.62 → 0.45 | 1.65 | 1.21 | 627 |
| TSMC12 PMOS | 0.050 / 0.016 | 1.16 → 0.74 | 0.53 → 0.20 | 1.50 | 1.21 | 668 |

- **Gains.** Hot source current improves 6–300× at p99. Every cold/nominal
  off-current median falls, and resolved drain sign errors drop by roughly
  25–45% in TSMC5. The Jacobian's source row improves (group-median p95
  0.2–0.9× control).
- **Losses.** The KCL-derived drain row now carries the summed error of
  three heads. Hot drain p95 is 1.2–2.8× control, gds p95 is 1.2–2.4×, and
  every bundle fails derivative p95 guards in most groups. There are
  382–668 new negative gds rows per bundle, counted at the broad
  `1e-12 S` threshold.

## Interpretation

Changing which terminal is derived moves the closure error rather than
removing it. The drain row matters most for circuit gain and Newton
convergence, so a basis that degrades it cannot advance even with
large leakage gains. The result motivates a closure that is not tied to one
fixed terminal; see the plan's proposals.
