# Accuracy reports

Ground truth is NGSPICE using the identical BSIM-CMG LEVEL=72 OSDI model.
See [`methodology.md`](methodology.md) for gate and evidence rules.

The [root README](../../README.md) owns package release metadata. A maintenance
release does not requalify these measurements; each report names its evidence
pass. The [campaign plans](../plans/) distinguish frozen training and corrected
runtime evaluation.

## Current NN policy

DirectNet LEVEL=75 is the default NN path. BSIM-AR LEVEL=76 is the
autoregressive alternative. Both are the 80 V7.7.2-trained bundles, scored by
the V7.8.0 runtime (`c617d9c`) in the [V7.8.0 evaluation](v780-evaluation.md),
which replaced V7.7.6 as the score of record on 2026-12-19 (user). The
encoder–decoder BSIM-AR stays opt-in; no checkpoint was promoted. Reports of
earlier versions, including retired LEVEL=73/74,
are available in Git history; [the changelog](../CHANGELOG.md#2026-10-01--v776-report-promotion-and-evidence-purge)
records the last revision that holds them.

## Finding a testcase

[Results by testcase tier](../../README.md#results-by-testcase-tier) maps
the template directories to the logs, traces and summaries. The family
reports cover qualification. The [V7.8.0 tables](v780-evaluation.md#results-by-testcase-tier)
include diagnostics through L4 and report convergence separately.

## Current reports

| file | scope |
|---|---|
| [`DirectNet-L75.md`](DirectNet-L75.md) | LEVEL=75 qualification across L0–L3, including the four circuit gates |
| [`BSIM-AR-L76.md`](BSIM-AR-L76.md) | LEVEL=76 qualification across L0–L3, including the four circuit gates |
| [`v776-evaluation.md`](v776-evaluation.md) | the full V7.7.6 campaign, the score of record until 2026-12-19, with the NN limiter off (scored) and on: L0–L4 levels, per-technology error, limiter re-gate, KCL audit |
| [`v776-case-matrix-off.md`](v776-case-matrix-off.md), [`v776-case-matrix-on.md`](v776-case-matrix-on.md) | technology × test case × model tables for each V7.7.6 arm |
| [`v780-evaluation.md`](v780-evaluation.md) | the full V7.8.0 campaign behind both qualification reports (C4, one complete pass, 2026-12-19): the V7.7.2 DirectNet and decoder-only bundles on runtime `c617d9c` and the opt-in encoder–decoder, `off` (scored) and `fast` arms: gates, levels, encoder–decoder against decoder-only, per-technology error, knob attribution of every convergence flip, runtime |

## Experimental screens

- [Amplifier AC attribution](2026-12-04-amplifier-ac-attribution.md): no
  simulator or interface defect found;
  open-loop AC error is NN saturation-gds error at sub-µA bias, inside a
  large retrain-noise envelope.
- [Encoder–decoder Transformer](2026-10-10-encoder-decoder-transformer.md):
  40 parameter-matched encoder–decoder candidates against 40 decoder-only
  BSIM-AR controls, 920 cells per arm; the candidate loses 71% of paired
  rows and is rejected, no model promoted.
- Earlier screens of the V7.7.7 accuracy cycle (2026-10-01 to 12-05): every
  arm was rejected. The
  [changelog](../CHANGELOG.md#v777-accuracy-cycle-2026-10-01-to-2026-12-05--no-promotion)
  keeps their outcomes; the reports are in Git at `47b8240`.

## Qualification scoreboard

| LEVEL | family | role | current evidence | CPU cost |
|---|---|---|---|---|
| 75 | **DirectNet** | **default** | V7.8.0 `medium` **20/20** | see report |
| 76 | **BSIM-AR** | autoregressive alternative | V7.8.0 `large` **20/20** | see report |

Strict = passes at OMP ∈ {1, 2, 4}. Totals are **/20** — 4 circuits × 5 techs, TSMC6 included (`methodology.md` §2). Earlier reports scored /16 over four techs, so a /20 total here and a /16 total there can be the same measurement.

Default status does not rewrite measured limitations. Reports require one
complete provenance-bound campaign; partial passes are never backfilled.
The builder emits qualification reports only; named recipe summaries remain in their
isolated run directories. Reproduction commands live in the repository
[README](../../README.md#run-the-complete-checkpoint-matrix).
