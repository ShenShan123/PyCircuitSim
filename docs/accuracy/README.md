# Accuracy reports

Ground truth is NGSPICE using the identical BSIM-CMG LEVEL=72 OSDI model.
See [`methodology.md`](methodology.md) for gate and evidence rules.

The [root README](../../README.md) identifies the package release. The
[campaign record](../plans/2026-12-08-v780-encoder-decoder-regate.md)
identifies the training and evaluation commits behind the scores.

## Current NN policy

DirectNet (LEVEL=75) is the default. BSIM-AR (LEVEL=76) uses a decoder-only
Transformer by default and offers an opt-in encoder–decoder. Both qualification
reports use the 80 V7.7.2-trained bundles evaluated on runtime `c617d9c`.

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
| [`v780-evaluation.md`](v780-evaluation.md) | Both arms of the full campaign, encoder–decoder comparison, convergence and runtime |

## Comparison evidence

The [V7.7.6 evaluation](v776-evaluation.md) supplies the baseline for the
[V7.8.0 cross-checks](v780-evaluation.md#cross-checks-off). The
[changelog](../CHANGELOG.md) records retired experiments and where to find
their reports in Git.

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
