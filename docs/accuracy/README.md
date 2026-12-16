# Accuracy reports

Ground truth is NGSPICE using the identical BSIM-CMG LEVEL=72 OSDI model.
See [`methodology.md`](methodology.md) for gate and evidence rules.

The [root README](../../README.md) owns package release metadata. A maintenance
release does not requalify these measurements; each report names its evidence
pass. The [campaign plans](../plans/) distinguish frozen training and corrected
runtime evaluation.

## Current NN policy

DirectNet-Full LEVEL=75 is the default NN path. BSIM-AR-Full LEVEL=76 is the
autoregressive alternative. Both are the 80 V7.7.2-trained bundles, scored by
the V7.7.6 runtime. Reports of earlier versions, including retired LEVEL=73/74,
are available in Git history; [the changelog](../CHANGELOG.md#2026-10-01--v776-report-promotion-and-evidence-purge)
records the last revision that holds them.

## Current reports

| file | scope |
|---|---|
| [`DirectNet-L75-clean.md`](DirectNet-L75-clean.md) | LEVEL=75 clean qualification: simple-v1 gates, device and AC suites |
| [`BSIM-AR-L76-clean.md`](BSIM-AR-L76-clean.md) | LEVEL=76 clean qualification: simple-v1 gates, device and AC suites |
| [`v776-evaluation.md`](v776-evaluation.md) | the full V7.7.6 campaign behind both clean reports, with the NN limiter off (scored) and on: L0–L4 levels, per-technology error, limiter re-gate, KCL audit |
| [`v776-case-matrix-off.md`](v776-case-matrix-off.md), [`v776-case-matrix-on.md`](v776-case-matrix-on.md) | technology × test case × model tables for each V7.7.6 arm |
| [`v780-evaluation.md`](v780-evaluation.md) | **interim**: the V7.8.0 campaign's completed units, regenerated as evaluation progresses (user, 2026-12-14). An exception to the one-complete-pass rule below until the scored report replaces it |

## Experimental screens

The raw `results/` artifacts of these screens are still on disk; the V7.7.9
purge is pending
([changelog](../CHANGELOG.md#v779--faster-nn-inference-and-stale-artifact-purge)).

- [Band gds loss calibration](2026-12-05-band-gds-calibration.md): G
  rejected; it fixes band gds about 10× but degrades band Id and gm at every λ.
- [Amplifier AC attribution](2026-12-04-amplifier-ac-attribution.md): no
  simulator or interface defect found;
  open-loop AC error is NN saturation-gds error at sub-µA bias, inside a
  large retrain-noise envelope.
- [Encoder–decoder Transformer](2026-10-10-encoder-decoder-transformer.md):
  40 parameter-matched encoder–decoder candidates against 40 decoder-only
  BSIM-AR controls, 920 cells per arm; the candidate loses 71% of paired
  rows and is rejected at every scale, no model promoted.
- [Rejected-proposal retry](2026-10-05-rejected-proposal-retry.md): closed
  both-family exploration, seed calibration, the K2 CUDA random-state
  confound and the BSIM-AR continuation; every arm rejected, no model promoted.
- [V7.7.7 model experiments](2026-10-03-v777-model-experiments.md): complete
  pilot comparisons; all changed candidates rejected.
- [Next-cycle experiments](2026-10-03-next-cycle-model-experiments.md):
  physical-Jacobian supervision, worst-group loss and within-bin coverage.
  These isolated screens do not replace the clean qualification reports.
- [Source-current basis screen](2026-10-04-source-basis-screen.md): learn
  `i_s` and derive `i_d`; rejected in all four bundles despite large leakage
  gains.
- [KCL-closure screen](2026-10-04-kcl-closure-screen.md): four learned
  currents with weighted KCL projection; rejected in all four bundles on
  drain-slope vetoes.
- [Earlier-family re-try](2026-10-04-earlier-family-retry.md): id-Sobolev,
  subthreshold, µA-band, charge-Sobolev, anchoring, Hermite/J and LDS on the
  full-terminal stack; no survivor, derivative arms mostly diverge.

## Clean scoreboard

| LEVEL | family | role | current evidence | CPU cost |
|---|---|---|---|---|
| 75 | **DirectNet-Full** | **default** | V7.7.6 `medium` **20/20** | see report |
| 76 | **BSIM-AR-Full** | autoregressive alternative | V7.7.6 `large` **20/20** | see report |

Strict = passes at OMP ∈ {1, 2, 4}. Totals are **/20** — 4 circuits × 5 techs, TSMC6 included (`methodology.md` §2). Earlier reports scored /16 over four techs, so a /20 total here and a /16 total there can be the same measurement.

Default status does not rewrite measured limitations. Reports require one
complete provenance-bound campaign; partial passes are never backfilled.
The builder emits clean reports only; named recipe summaries remain in their
isolated run directories. Reproduction commands live in the repository
[README](../../README.md#run-the-complete-clean-checkpoint-matrix).
