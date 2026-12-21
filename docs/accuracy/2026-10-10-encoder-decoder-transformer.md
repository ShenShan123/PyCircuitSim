# Encoder–decoder vs decoder-only Transformer — 2026-10-10

Status: **complete 2026-11-04; encoder–decoder rejected, no model promoted.**
At matched trainable parameters the decoder-only BSIM-AR (LEVEL=76)
control beats the encoder–decoder candidate in 2,267 of 3,203 rows that converge
in both arms (71%), at median NRMSE 0.48% against 0.90%. Its plan is in Git at `47b8240`; the
[changelog](../CHANGELOG.md#v777-accuracy-cycle-2026-10-01-to-2026-12-05--no-promotion)
keeps its outcome. `results/encoder_decoder_20261010/` (not in Git) retains
the tools, status and verdicts. Under
`source/results/campaign/<architecture>/evaluation/{pilot,full}/`, the
tier summaries sit alongside `evidence/`, which preserves the twelve
original collections. The worktree, bundles and logs were deleted on 2026-12-09.

## Evidence pass

| item | value |
|---|---|
| bundles | 40 candidates + 40 controls: small/medium/large/XL × TSMC5/6/7/12/16 × NMOS/PMOS, seed 42, EMA |
| parameter match | total trainable parameters, max mismatch 0.038% |
| training / evaluation source | `18e44d1` (`experiment/encoder-decoder-transformer`), one frozen worktree |
| data | `results/v771_r2_data`, dataset source `6be8334`, OSDI `f089f17d…` |
| inventory | 920 cells per arm: gates 300, source frame 20, diagnostics 600; job lists identical across arms |
| reference | NGSPICE 45.2 on the identical BSIM-CMG OSDI |
| runtime | CPU, one OMP/MKL/Torch thread per cell, 24 cells in parallel |
| completion | 920/920 cells per arm, 0 infrastructure errors; both arms `verdict 1` (complete, with scientific failures) |

The two arms' campaign manifests differ only in checkpoint hashes, so both
engines solved the same problems. TSMC6 is a controlled repeat of TSMC7:
both arms reproduce the TSMC7 losses and verdicts exactly. Four
technologies are therefore independent.

The four XL training jobs recorded as `failed` failed only on the
clean-source check, after a recursive `chmod` changed mode bits in the
worktree. They exited with code 0, their bundles validated, and their records
were re-marked complete with a note.

## Rules

These follow [`methodology.md`](methodology.md) and the V7.7.6
`campaign_aggregates.py` conventions:

- Numeric aggregates use OMP=1 rows that converged in both engines with
  status pass, fail or diagnostic. ERROR rows keep their denominator slot.
- Row voltage error is the largest `v_*_max_err` of catalog dc/op/tran rows.
- Polarity comes from the analysis name; `both` marks every circuit row that
  uses both polarities.
- Pairs match on cell, case, analysis, corner and occurrence.
- An "ED better" pair has lower NRMSE in the encoder–decoder arm. The ratio
  column is the median of the per-row ED NRMSE divided by DO NRMSE.

## Result

| arm | rows | converged | ERROR (support / nonconv / metric) | median NRMSE % | NRMSE > 10% | median MRE % | median R² | median row V err (mV) | max V err (mV) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| encoder–decoder | 3536 | 3369 | 167 (75 / 75 / 17) | 0.90 | 397 | 2.04 | 0.9989 | 21 | 878 (`ring_osc_supply`) |
| decoder-only | 3536 | 3341 | 195 (74 / 103 / 18) | 0.48 | 275 | 1.16 | 0.9997 | 12 | 872 (`ring_osc_supply`) |

| collection | paired rows | both converged | ED only | DO only | neither | NRMSE pairs: ED better / DO better / tie | median ratio ED/DO |
|---|---:|---:|---:|---:|---:|---|---:|
| gates | 1836 | 1803 | 11 | 10 | 12 | 512 / 1291 / 0 | 1.58 |
| source frame | 120 | 120 | 0 | 0 | 0 | 26 / 94 / 0 | 2.67 |
| diagnostics | 1580 | 1337 | 98 | 71 | 74 | 378 / 882 / 20 | 1.38 |

Convergence is the encoder–decoder's only advantage, and only at the small
scale. It converges 109 rows the control loses and loses 81 the control
converges; 98 and 71 of these are diagnostic circuits. By scale it gains
51 / 23 / 13 / 22 rows and loses 8 / 17 / 29 / 27 (small / medium / large /
XL), so at large and XL the control converges more. The candidate has 28
fewer nonconvergence ERROR rows; support rejections are equal (75 / 74).

The ring-oscillator-with-supply rows set the maximum voltage error in both
arms. That error comes from waveform phase drift and does not separate the
arms; the median row voltage error does.

### Clean qualification

| scale | ED rows pass / fail / ERROR | DO rows pass / fail / ERROR | ED cells rc=0 | DO cells rc=0 |
|---|---|---|---:|---:|
| small | 256 / 8 / 0 | 258 / 5 / 1 | 63/75 | 62/75 |
| medium | 245 / 17 / 2 | 262 / 1 / 1 | 48/75 | 66/75 |
| large | 258 / 4 / 2 | 262 / 1 / 1 | 61/75 | 72/75 |
| xl | 262 / 0 / 2 | 263 / 0 / 1 | 71/75 | 73/75 |

Candidate failures: op-amp AC 14, device AC 6, parametric DC 5, switched-cap
3, ring oscillator 1; ERROR rows are op-amp 5 and op-amp AC 1. Control
failures: op-amp AC 6, parametric DC 1; ERROR rows are op-amp 2, op-amp AC 1 and
parametric inverter 1.

### Scale × technology

| scale | technology | ERROR ED / DO | median NRMSE % ED / DO | median MRE % ED / DO | median R² ED / DO | median row V err mV ED / DO | max V err mV ED / DO | NRMSE pairs ED better / DO better | median ratio ED/DO | converged in one arm only: ED / DO |
|---|---|---|---|---|---|---|---|---|---:|---|
| small | TSMC5 | 6 / 13 | 1.41 / 1.11 | 4.07 / 3.84 | 0.9970 / 0.9984 | 29 / 16 | 687 / 687 | 65 / 92 | 1.17 | 10 / 3 |
| small | TSMC6 | 5 / 17 | 1.63 / 1.10 | 3.92 / 3.05 | 0.9960 / 0.9979 | 29 / 30 | 782 / 788 | 54 / 102 | 1.13 | 12 / 0 |
| small | TSMC7 | 5 / 17 | 1.66 / 1.13 | 3.89 / 3.05 | 0.9955 / 0.9979 | 29 / 30 | 782 / 788 | 52 / 99 | 1.11 | 12 / 0 |
| small | TSMC12 | 20 / 22 | 1.64 / 0.83 | 5.47 / 2.32 | 0.9966 / 0.9993 | 37 / 27 | 875 / 829 | 43 / 113 | 2.05 | 2 / 0 |
| small | TSMC16 | 11 / 21 | 1.72 / 1.10 | 4.87 / 3.47 | 0.9960 / 0.9984 | 50 / 32 | 869 / 872 | 47 / 100 | 1.29 | 15 / 5 |
| medium | TSMC5 | 12 / 10 | 1.78 / 0.66 | 4.48 / 1.32 | 0.9951 / 0.9994 | 26 / 13 | 690 / 666 | 42 / 115 | 1.95 | 4 / 6 |
| medium | TSMC6 | 1 / 4 | 1.46 / 0.44 | 3.16 / 1.39 | 0.9968 / 0.9997 | 43 / 12 | 788 / 765 | 32 / 137 | 2.52 | 3 / 0 |
| medium | TSMC7 | 1 / 4 | 1.49 / 0.44 | 3.04 / 1.39 | 0.9962 / 0.9997 | 43 / 12 | 788 / 765 | 31 / 133 | 2.52 | 3 / 0 |
| medium | TSMC12 | 7 / 4 | 1.25 / 0.56 | 3.08 / 1.40 | 0.9979 / 0.9995 | 23 / 16 | 877 / 829 | 57 / 110 | 1.63 | 3 / 6 |
| medium | TSMC16 | 10 / 15 | 1.51 / 0.51 | 3.90 / 1.32 | 0.9960 / 0.9996 | 37 / 9 | 878 / 211 | 36 / 117 | 1.93 | 10 / 5 |
| large | TSMC5 | 5 / 5 | 0.54 / 0.24 | 1.32 / 0.53 | 0.9996 / 0.9999 | 9 / 6 | 668 / 523 | 39 / 128 | 2.02 | 1 / 1 |
| large | TSMC6 | 3 / 4 | 0.61 / 0.36 | 1.55 / 0.96 | 0.9995 / 0.9998 | 14 / 10 | 763 / 767 | 49 / 117 | 1.36 | 4 / 3 |
| large | TSMC7 | 3 / 4 | 0.61 / 0.36 | 1.49 / 0.96 | 0.9994 / 0.9998 | 14 / 10 | 763 / 767 | 46 / 115 | 1.37 | 4 / 3 |
| large | TSMC12 | 21 / 6 | 0.69 / 0.35 | 1.62 / 0.69 | 0.9994 / 0.9998 | 20 / 9 | 869 / 221 | 26 / 131 | 2.03 | 0 / 15 |
| large | TSMC16 | 8 / 5 | 0.50 / 0.55 | 1.22 / 1.31 | 0.9996 / 0.9995 | 21 / 21 | 854 / 865 | 90 / 71 | 0.94 | 4 / 7 |
| xl | TSMC5 | 17 / 15 | 0.24 / 0.14 | 0.75 / 0.29 | 0.9999 / 1.0000 | 7 / 4 | 646 / 322 | 29 / 118 | 1.86 | 9 / 11 |
| xl | TSMC6 | 8 / 10 | 0.32 / 0.16 | 1.03 / 0.52 | 0.9998 / 1.0000 | 11 / 3 | 780 / 671 | 41 / 119 | 1.48 | 5 / 3 |
| xl | TSMC7 | 8 / 10 | 0.32 / 0.17 | 0.93 / 0.53 | 0.9998 / 1.0000 | 11 / 3 | 780 / 671 | 41 / 114 | 1.46 | 5 / 3 |
| xl | TSMC12 | 14 / 4 | 0.21 / 0.18 | 0.63 / 0.44 | 0.9999 / 0.9999 | 6 / 7 | 816 / 560 | 47 / 117 | 1.31 | 0 / 10 |
| xl | TSMC16 | 2 / 5 | 0.40 / 0.24 | 1.08 / 0.61 | 0.9998 / 0.9999 | 16 / 15 | 837 / 211 | 49 / 119 | 1.51 | 3 / 0 |

The control wins every cell except large TSMC16, where the candidate wins
90 of 161 pairs at ratio 0.94.

### Scale × polarity

| scale | polarity | ERROR ED / DO | median NRMSE % ED / DO | median MRE % ED / DO | median R² ED / DO | median row V err mV ED / DO | max V err mV ED / DO | NRMSE pairs ED better / DO better | median ratio ED/DO | converged in one arm only: ED / DO |
|---|---|---|---|---|---|---|---|---|---:|---|
| small | NMOS | 6 / 12 | 1.38 / 0.71 | 3.90 / 3.03 | 0.9976 / 0.9993 | 6 / 3 | 18 / 8 | 45 / 168 | 1.98 | 6 / 0 |
| small | PMOS | 2 / 10 | 1.96 / 1.10 | 7.32 / 3.66 | 0.9942 / 0.9976 | 7 / 6 | 34 / 24 | 54 / 159 | 1.43 | 9 / 1 |
| small | both | 39 / 68 | 1.64 / 1.23 | 3.07 / 2.89 | 0.9957 / 0.9975 | 40 / 43 | 875 / 872 | 162 / 179 | 1.01 | 36 / 7 |
| medium | NMOS | 6 / 5 | 0.97 / 0.40 | 3.21 / 1.60 | 0.9983 / 0.9998 | 3 / 2 | 9 / 6 | 63 / 154 | 1.60 | 2 / 3 |
| medium | PMOS | 4 / 3 | 1.81 / 0.39 | 4.81 / 1.15 | 0.9952 / 0.9998 | 3 / 2 | 44 / 5 | 17 / 202 | 5.26 | 1 / 2 |
| medium | both | 21 / 29 | 1.78 / 0.96 | 3.16 / 1.58 | 0.9935 / 0.9988 | 43 / 26 | 878 / 829 | 118 / 256 | 1.43 | 20 / 12 |
| large | NMOS | 3 / 0 | 0.43 / 0.30 | 1.42 / 0.88 | 0.9997 / 0.9999 | 2 / 1 | 5 / 9 | 100 / 122 | 1.27 | 0 / 3 |
| large | PMOS | 2 / 1 | 0.47 / 0.20 | 1.34 / 0.74 | 0.9994 / 0.9999 | 2 / 1 | 10 / 3 | 52 / 170 | 1.62 | 0 / 1 |
| large | both | 35 / 23 | 0.94 / 0.61 | 1.54 / 0.94 | 0.9990 / 0.9996 | 27 / 16 | 869 / 865 | 98 / 270 | 1.34 | 13 / 25 |
| xl | NMOS | 5 / 3 | 0.17 / 0.12 | 0.61 / 0.41 | 1.0000 / 1.0000 | 1 / 1 | 3 / 3 | 88 / 129 | 1.47 | 3 / 5 |
| xl | PMOS | 7 / 1 | 0.25 / 0.12 | 1.12 / 0.45 | 0.9999 / 1.0000 | 1 / 1 | 3 / 1 | 27 / 189 | 2.59 | 1 / 7 |
| xl | both | 37 / 40 | 0.73 / 0.42 | 1.09 / 0.61 | 0.9995 / 0.9996 | 15 / 11 | 837 / 671 | 92 / 269 | 1.19 | 18 / 15 |

PMOS separates the arms most (median ratio 5.26 at medium, 2.59 at XL). On
small both-polarity circuits the arms tie on NRMSE (ratio 1.01), and the
candidate converges 36 rows the control does not.

## Training and cost

| scale | best-val ED/DO, median | ED better | range | median s/epoch ED / DO | early stops ED / DO |
|---|---:|---:|---|---|---|
| small | 0.91 | 6/10 | 0.58–1.37 | 171.5 / 131.1 | 4 / 9 |
| medium | 2.80 | 0/10 | 1.66–4.22 | 191.9 / 167.0 | 10 / 4 |
| large | 2.71 | 0/10 | 1.02–2.97 | 211.7 / 227.7 | 9 / 2 |
| xl | 1.88 | 0/10 | 1.49–2.57 | 283.9 / 439.1 | 3 / 4 |

The candidate's validation loss peaks early and is noisy at medium and large,
and most of those runs stop early. Its small-scale validation advantage does
not carry into circuits. GPU-hours (ED 425, DO 580) and evaluation
cell-hours were measured on shared hardware and are not controlled
comparisons:

| arm | gates | source frame | diagnostics | total cell-h | wall |
|---|---:|---:|---:|---:|---:|
| encoder–decoder | 463.0 | 0.6 | 657.8 | 1121 | 74.4 h |
| decoder-only | 436.1 | 1.2 | 1001.8 | 1439 | 87.5 h |

The decoder-only arm ran under heavier host load from other users. Isolated
outliers: the candidate's large TSMC6/7 ring oscillator ran about 3× its V7.7.6
time in the gate collection and about 4.4× in `ring_osc_supply`, and one control
medium TSMC7 `beta_multiplier` ran about 14×. Every outlier converged.

## Decision and limits

The encoder–decoder is rejected at every scale. Parameter matching does not
match compute, and the extra encoder capacity does not improve device or
circuit fidelity. BSIM-AR stays decoder-only. This is one seed per
bundle, so the small-scale validation and convergence differences are not
resolved; the medium–XL accuracy gap is consistent across technologies and
polarities.

Reproduction: `results/encoder_decoder_20261010/tools/paired_analysis.py`
(fails closed on a missing or infrastructure cell) writes
`paired_aggregates.json`; `render_tables.py` renders these tables from it.
