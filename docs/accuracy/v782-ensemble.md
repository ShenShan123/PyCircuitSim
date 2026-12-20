# V7.8.2 DirectNet ensemble

The opt-in LEVEL=75 ensemble combines the released medium, large and XL
DirectNet models. On the seven-circuit selection screen, mean NRMSE fell
from **0.7165% to 0.5377%** on the 109 analyses that also converged with
large alone. The ensemble converged on all 110. The single-model default
and the [V7.8.0 qualification scores](v780-evaluation.md) remain unchanged.

## Model and comparison

Each polarity uses three MLPs trained on the same per-technology dataset.
For each of the six normalized outputs, the runtime computes
`(medium + 2 × large + XL) / 4`. It then applies the shared inverse transform,
reconstructs source current and charge, and stamps the full terminal
Jacobians. Differentiating through all three members keeps the stamp
consistent with the values Newton sees. This costs three forwards and
their derivatives per uncached evaluation. There was no training or
per-technology weight fitting.

All runs used the same NGSPICE BSIM-CMG OSDI binary, CPU inference, one
OpenMP, MKL and Torch thread, and no experimental solver flags. The
[methodology](methodology.md) defines the gates. TSMC6 and TSMC7 share
electrical data and count as two campaign columns. These measurements
cover one set of saved weights. The one-thread circuit checks omit the
OMP=2/4 repeats required for a strict qualification score.

## Selection screen

The 35 jobs per model covered five technology columns and seven nominal
circuits. Each model contributed 5 OP, 80 DC and 25 AC analyses. Each
analysis counts once. NRMSE uses the NGSPICE signal range, or VDD for a
single OP point. The harness favors voltage when available and uses
magnitude for complex AC responses. The phase and circuit-specific metrics
are separate.

The initial pair and trio led to two follow-up blends. The screen ranked
candidates with no new errors by the geometric mean of their per-analysis
NRMSE ratios to large. A ratio below 1 favors the ensemble. The floor of
0.000001 percentage points did not bind. Errors retain their denominator
slots and contribute no numbers. Each row uses its own common valid pairs.

| Members and weights | Converged /110 | New errors | Lower NRMSE / paired | Geometric ratio | Mean NRMSE, large → blend |
|---|---:|---:|---:|---:|---:|
| Medium + large, equal | 107 | 3 | 46/106 | 1.1561 | 0.7190% → 0.8055% |
| Medium + large + XL, equal | 109 | 1 | 64/108 | 0.8750 | 0.7214% → 0.5714% |
| Large + XL, equal | 110 | 0 | 69/109 | 0.8095 | 0.7165% → 0.5356% |
| **Medium + large + XL, 1:2:1** | **110** | **0** | **72/109** | **0.8476** | **0.7165% → 0.5377%** |

Large failed the TSMC7 high-load diode sweep. Medium + large lost all three
TSMC12 cascode analyses at a PMOS trial bias outside support. The equal
trio lost the TSMC16 high-load diode sweep. The two remaining candidates
went through additional checks. Large + XL ranked first on this screen,
but its TSMC12 inverter VTC failed to converge at 0.63 V on a 0.70 V
supply. It also lost two common-source AC passes, though it passed three
of five Miller AC gates. Overall it recorded 287 passes, six failures and
one error in 294 qualification rows. To preserve convergence on the
additional checks, we selected 1:2:1. Those checks therefore inform
selection and cannot establish out-of-sample performance.

### Where the weighted ensemble helped

| Circuit | Lower NRMSE / paired | Mean NRMSE with large | Mean NRMSE with ensemble |
|---|---:|---:|---:|
| Common source | 11/20 | 1.0527% | 0.8916% |
| Common gate | 7/10 | 0.0793% | 0.0808% |
| Source follower | 5/10 | 0.0521% | 0.0429% |
| Diode load | 18/24 | 0.1577% | 0.1183% |
| Current mirror | 12/20 | 0.2683% | 0.2091% |
| Transmission gate | 8/10 | 0.1301% | 0.1131% |
| Cascode stack | 11/15 | 3.0183% | 2.0925% |

The largest absolute reduction came from the cascode stack. The mean of
the maximum phase errors across 25 AC analyses rose from **3.20° to 3.97°**.
Mean source-follower gain error fell from 0.318% to 0.274%. TSMC12 regressed
on mean NRMSE (0.2140% to 0.2476%, six improvements in 22 comparisons).

### Comparison to each member on the release runtime

One 140-job pass on `ea9d16d` repeated the seven circuits with all four
models. The large and weighted rows reproduced their original status and
metric dictionaries exactly. The following means and medians use only
the 105 analyses that converged with **all four** models. This accounts
for the different mean in the 109-pair comparison above.

| Model | Converged /110 | Mean NRMSE | Median NRMSE | Weighted ensemble wins /105 |
|---|---:|---:|---:|---:|
| Medium | 107 | 1.3076% | 0.2005% | 82 |
| Large | 109 | 0.7250% | 0.1501% | 70 |
| XL | 109 | 0.8534% | 0.1396% | 63 |
| Weighted ensemble | 110 | 0.5405% | 0.1286% | — |

Medium left support in the TSMC12 cascode. Large and XL failed the
high-load diode sweep on TSMC7 and TSMC12 respectively.

## Circuit and device checks

The large and weighted runs each completed 55 jobs with 294 qualification
rows and 100 diagnostic rows. Both had zero execution errors. Large
passed 289 of 294 qualification rows and the ensemble passed 288. All
converged failures remain in the numerical means. The table gives equal
weight to each configuration within a suite.

| Suite | Mean metric | Large → weighted | Passes, large → weighted |
|---|---|---:|---:|
| Ring oscillator | Period error | 0.224% → 0.174% | 5/5 → 5/5 |
| Miller op-amp DC | Gain error | 0.812% → 1.206% | 5/5 → 5/5 |
| 6T SRAM | Worst lobe NRMSE | 1.148% → 1.025% | 5/5 → 5/5 |
| Switched capacitor | Transfer error relative to VDD | 0.0327% → 0.0386% | 5/5 → 5/5 |
| Common-source AC | Magnitude NRMSE | 1.839% → 1.947% | 10/10 → 10/10 |
| Miller op-amp AC | Absolute DC gain error | 9.38 → 7.66 dB | 2/5 → 1/5 |
| Lifted-source DC | NRMSE | 0.0946% → 0.0685% | 30/30 → 30/30 |
| Parametric device DC | NRMSE | 0.707% → 0.552% | 127/129 → 127/129 |
| Parametric inverter VTC and transient | NRMSE | 0.824% → 0.755% | 100/100 → 100/100 |

Both models failed the NFIN=10 NMOS sweeps on TSMC12 and TSMC16.
The ensemble passed Miller AC only on TSMC16. The TSMC7 gain error rose
from 2.73 to 6.92 dB, losing a pass. TSMC12 missed the 3 dB gate at
3.018 dB. A smaller average error can still cost a gate pass.

On the separate inverter-energy diagnostic, mean switching-waveform NRMSE
fell from 0.1124% to 0.0950%, while mean supply-energy error rose from
1.025% to 1.054%. The 90 terminal-integrity diagnostics completed for
both models.

### Parametric inverter voltage by technology

Each row includes 20 VTC and transient configurations, large → weighted.
NRMSE fell in 80 of the 100 individual comparisons. TSMC16 had the largest
drop in maximum voltage error.

| Technology | Mean NRMSE (%) | Mean MRE (%) | Minimum R² | Maximum error (mV) |
|---|---:|---:|---:|---:|
| TSMC5 | 0.841 → 0.811 | 3.230 → 3.249 | 0.99113 → 0.99109 | 184.8 → 184.9 |
| TSMC6 | 0.826 → 0.776 | 3.438 → 3.243 | 0.99094 → 0.99081 | 245.6 → 247.3 |
| TSMC7 | 0.818 → 0.777 | 3.262 → 3.172 | 0.99086 → 0.99077 | 246.7 → 247.8 |
| TSMC12 | 0.735 → 0.697 | 3.727 → 3.610 | 0.99189 → 0.99182 | 219.7 → 219.7 |
| TSMC16 | 0.897 → 0.716 | 3.921 → 3.395 | 0.98534 → 0.99246 | 303.7 → 210.0 |

## Additional circuits after selection

A separate run on `ea9d16d` compared large and the weighted model on
three cases outside the selection set. Each completed 32 of 35 physical
analyses and 9 of 10 derived rows. The Miller rejection sweeps left
certified support on TSMC6 for large and TSMC7 for the ensemble, losing
three AC traces and one derived row each. Derived rows do not enter the
trace averages.

Mean NRMSE fell from 8.298% to 6.546% across the 29 shared successful
analyses. Only 14 of 29 individual errors decreased. The result indicates
a reduction in some larger errors, with no majority of individual wins.

| Additional circuit | Paired analyses | Lower NRMSE | Mean NRMSE, large → weighted |
|---|---:|---:|---:|
| Differential pair with active tail | 15 | 8 | 10.301% → 8.335% |
| 17-device bias tree | 5 | 3 | 0.0750% → 0.0606% |
| Miller common-mode and supply rejection | 9 | 3 | 9.529% → 7.166% |

## Evidence

[Reproduction commands](../../README.md#directnet-ensemble) build the
bundles from `released_checkpoints/v772_r2` (dataset source `6be8334`).
The local archive is under `results/v782_ensemble/evidence/`. Each collection
has its own job list, manifest, collection provenance, data and traces.
The identifiers below are prefixes of the Git commit and SHA-256 digests.
Experimental commits are archived locally with their results. Only the
weighted model ships. The `weighted` and `winner` ensemble bundle files
were identical byte for byte. The earlier `release/screen` pass replicated
the large + XL candidate before the inverter result ruled it out.

| Collection | Commit | Manifest | Collected data |
|---|---|---|---|
| `control/screen` | `7e085659c0` | `76bfa7de1364f67c` | `c7c058471e042d61` |
| `pair/screen` | `de26e5e0d0` | `36c4489744e8f980` | `7af57a87b95a3b66` |
| `trio/screen` | `46da94419b` | `40cd9e607bbfb8a2` | `d159d40e70fe9a84` |
| `upper/screen` | `240adff75c` | `e903603c2d93688f` | `44a11175177cca51` |
| `weighted/screen` | `43f8405136` | `da9fba45ad862a67` | `466ca0b8bca40798` |
| `control/validation` | `7e085659c0` | `3e8d290f937c5681` | `8c7c69924ebafbd8` |
| `upper/validation` | `240adff75c` | `073b13cc0923290e` | `be882bb0a7c3170b` |
| `weighted/validation` | `43f8405136` | `d76319addbad0044` | `e6a370d50da368b0` |
| `release/screen` | `cf8b3d4f45` | `913c19fa9d3f9639` | `276a5c088b7cae97` |
| `winner/screen` | `ea9d16d8ec` | `9a2c7d4de2e558b9` | `e9afce6835a804b1` |
| `winner/probe` | `ea9d16d8ec` | `3abb99e69b5aee39` | `9f16ce625bc39620` |
