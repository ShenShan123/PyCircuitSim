# Improving NN compact model accuracy

Status: **revision 26 (2026-10-13), closed.** The retry gave every arm a
verdict and none was accepted, so the release stays **V7.7.7** and the
shipped V7.7.6-scored models are unchanged.

- Targets: DirectNet-Full (LEVEL=75) and BSIM-AR-Full (LEVEL=76).
- Measurements: the [retry report](../accuracy/2026-10-05-rejected-proposal-retry.md).
- Artifacts and registrations: `results/nn_accuracy_retry_20261005/` and its `EXPERIMENT_TRACKER.md`.
- Rejected-arm code was purged after K2 (`4388793` is the last commit on
  `main` that contains it); the retry's arm code is archived at tag
  `archive/accuracy-retry-20261005` (`1707e0f`). Only W_bounded is kept on
  `main`, opt-in and BSIM-AR only.
- History: revision 10 procedures are in
  `git show 28e62a3:docs/plans/2026-10-01-nn-accuracy-improvement.md`;
  later detail is in `git log -p` on this file.

## Scope

- **2026-10-05:** re-try O, N, R, S, W, B, J, SB, K and K2, then the
  proposals, on **both families** with family-specific matched controls and
  verdicts. DirectNet uses medium models at 200 epochs. BSIM-AR uses a medium
  50-epoch/cosine-50 pilot (full data, matched update budget); promising arms
  get full-budget confirmation. R keeps its declared large model.
- **2026-10-08 (BSIM-AR only):** finish R, S, J, resolved secants and W; add
  a full-budget O/C pair; port E1–E7 (DirectNet keeps its 2026-10-04
  verdicts); give W a pre-registered stability fix (W_bounded).

## Retry ledger

Final, seed 42 unless noted. Any lost convergence, new qualification failure
or new negative origin gds rejects an arm. "Lost" counts converged pilot rows
(of 358) lost against the matched control; "preserved" is the shipped model.

| Arm / proposal | DirectNet-Full (L75) | BSIM-AR-Full (L76) |
|---|---|---|
| C seeds 7/17/123 (proposal 1) | All 12 fail the old raw screen (392–684 new negative gds): retrain noise, so the envelope is descriptive only | All 12 fail (288–1,063); same conclusion |
| O drain-origin data | 15 lost | 50 epochs: 0 lost / 31 gained vs C, but 5 lost and a TSMC5 NMOS +125 °C qualification failure vs preserved. 150 epochs: 14 lost vs C_full, 12 vs preserved. C_full matches preserved (0 lost / 3 gained), so the 50-epoch gain was a weak short-budget control |
| N `s_id`=1e-7 A | 1 new negative origin gds | 14 lost vs O; 19 lost and a qualification failure vs preserved |
| R large model | 4 new negative origin gds | 12 lost / 6 gained vs R_control (TSMC5 ideal diff pair ×4 and LDO ×4, TSMC12 cascode stack ×3 and NAND2) |
| S snapshot selection | Selects R's tensors | Selects different tensors, but convergence is identical to R, so R's 12 losses remain |
| W worst-group loss | 1 new negative origin gds | ERROR: non-finite gradient; replaced by W_bounded |
| W_bounded | — | Closest arm: 2 lost / 25 gained vs C, no new failures; 10 lost / 7 gained vs preserved |
| B NFIN coverage | 9 lost | 9 new negative origin gds |
| SB source basis | 4 lost | 6 new negative origin gds |
| K KCL four-current | 42 new negative origin gds | 19 new negative origin gds |
| K2 corrected (proposal 2) | 4/4 seeds lose 2–4 rows (a beta-multiplier sweep every seed) despite 121–122/122 qualification | 4/4 seeds fail origin (30–48 new negative gds) |
| J physical Jacobian (J_small) | 16 lost / 6 gained vs O_J control despite 122/122 qualification | 32 lost and 3 new qualification failures vs O_J control |
| 4 Signed drain warp | 15 lost vs N | 4 new negative origin gds |
| 5 PDK-bin identity | 14 lost vs C | 7 new negative origin gds |
| 6 Resolved secants | 4 lost / 15 gained vs O despite 122/122 and both Miller PASS | 11 lost and a new TSMC5 opamp AC failure vs O; 12 lost / 7 gained vs preserved |
| 7 Current/charge split | Trigger absent | Trigger absent |
| E1, E1b, E4 | [2026-10-04 re-try](#earlier-families-priors-not-qualification-evidence) | **Withdrawn** (user, 2026-10-10) for cost: E1 ~1.9 h/epoch, ~96 GPU-hours per bundle. No verdict |
| E2, E3 | Same | 34 and 32 new negative origin gds, although the cold/nominal off-current median improves (1.1–2.0 → 0.25–0.96 decades) |
| E5 | Same | 8 lost and 2 new failures (opamp AC open loop) vs O_E; 8 lost / 8 gained vs preserved |
| E6 | Same | 30 lost and 6 new failures vs O_E; 32 lost / 9 gained vs preserved |
| E7 | Same | 38 lost and 15 new failures (inverter VTCs) vs C_E; 49 lost vs preserved |

Every arm that passed origin lost at least 8 rows against the preserved model.
Losses recur in the beta multiplier, diff pairs, LDO, SRAM write margin and
opamp open-loop AC. Zero-drain + secant stays conditional on a surviving
leakage–slope conflict, which no arm produced.

### Execution notes

- Supervisors `resume_20261006.py <train|remaining|secants|fullbudget|earlier>`
  ran under `setsid` in tmux `bsimar_retry`; all exited by 2026-10-13. Two
  interruptions (2026-10-08, 2026-10-09) forced reruns from scratch and
  affected no result.
- Training used the A100s 0, 2, 3, 4 only; same-seed A100 retraining is
  bit-identical and Blackwell (GPU1) diverges. C_E/O_E reproduced the
  `afeda63` C/O bit-for-bit.
- Code-snapshot worktrees were removed on 2026-10-13; their `results/` trees
  stay in place, and the tracker maps each directory to its commit.
- Circuit pilots ran single-thread on CPU; the TSMC5 beta multiplier made
  large-model pilots last more than a day.
- W diagnosis: after one Adam step the TSMC5 PMOS gate-current output leaves
  its label range (inner ~111 vs ±22.7) and W's `s·sinh(inner)` gradient
  (~1e36) overflows. W_bounded (`d8ea94d`, `8793241`) evaluates W only inside
  the training-label range.
- E1–E7 ports: `27cf3bd` (reviewed), rollout finite-difference parity
  `4112807`, family-aware screens `1707e0f`.
- S has no preserved pairing: its large-model pilot job list differs from the
  medium preserved pilot, and the comparison refuses it.

## Baseline

The [V7.7.6 campaign](../accuracy/v776-evaluation.md) (limiter off) scores
the V7.7.2 bundles; the [accuracy index](../accuracy/README.md) is authoritative.

- [DirectNet medium](../accuracy/DirectNet-L75-clean.md): **Miller AC 0/5**;
  other device and inverter gates pass.
- [BSIM-AR large](../accuracy/BSIM-AR-L76-clean.md): Miller AC 4/5; TSMC5 is
  a converged FAIL.
- TSMC5 is weakest in both families: SRAM SNM 6–7%, hot NMOS surface error
  19–22%.
- `ERROR` rows: 76/360 come from the beta multiplier and 52 from SRAM modes.
- Cold/nominal off-current exceeds the reference by a median of 0.53–1.20
  decades.

## What has been tried

### Earlier families (priors, not qualification evidence)

These families originally ran on the retired LEVEL=73/74 stack: V6.4.7
S10/S11/S17c, V6.5.1–V6.5.3 and the
[V7.6.4 closure loop](2026-08-29-v764-complex-circuit-closure-loop.md).
They were re-run on DirectNet on 2026-10-04 as arms E1–E7
([report](../accuracy/2026-10-04-earlier-family-retry.md),
[registrations](2026-10-04-earlier-family-retry.md)), with controls
reproducing the preserved models bit-for-bit. **No arm survived**; the
BSIM-AR ports are in the ledger.

| Arm | Change | DirectNet re-try verdict |
|---|---|---|
| E1/E1b | id-Sobolev (S10) | ERROR 3/4, REJECTED 1/4: the label is mapped through the predicted current, so inflating it lowers the loss |
| E2 | Subthreshold asinh scale (S11) | REJECTED 4/4: off-current target met (0.09–0.42 decades), but 651–1,354 new negative gds |
| E3 | Subthreshold µA band | REJECTED 4/4 |
| E4 | Charge-Sobolev on FD-checked OSDI charge Jacobians | REJECTED 4/4: cuts held-out ∂q/∂V p95 2.9–4.7×, but fails the derivative and sign vetoes |
| E5 | Anchoring | REJECTED 4/4 |
| E6 | Hermite current-J (`hypot`) | ERROR 3/4 (forward overflow), REJECTED 1/4 |
| E7 | Density-normalized LDS | REJECTED 4/4 |

### Diagnostics (V7.7.7 rounds, Phase 1)

- **Leakage floor:** a single `s_id` trades sub-µA leakage against on-state
  origin slope. The 0–8 mV region is also a sampling gap.
- **References:** labels and NGSPICE are quantized near 0.11 pA, so sub-pA
  values are not usable targets.
- **Repaired harness defects:** NFIN bin selection and inverter-energy
  integration ([Phase 1](../accuracy/2026-10-03-v777-phase1-attribution.md)).
- **Miller:** forcing the NGSPICE operating point cuts the TSMC5 gain error
  from 11.86 to 3.91 dB, so both the operating point and the slope matter.
- **Review census:** deriving the drain current, rather than the source
  current, avoids KCL cancellation amplification κ > 1e6
  ([review](../../results/research_review_20261004/RESEARCH_REVIEW.md)).

### Pre-retry screens (DirectNet medium, seed 42)

O, N, R, S, W, B, J, SB, K, K-diag and K2 were all rejected or incomplete
before this retry: [V7.7.7 comparison](../accuracy/2026-10-03-v777-model-experiments.md),
[next-cycle report](../accuracy/2026-10-03-next-cycle-model-experiments.md),
[source-basis screen](../accuracy/2026-10-04-source-basis-screen.md),
[KCL-closure screen](../accuracy/2026-10-04-kcl-closure-screen.md).

### Kept infrastructure and open prerequisites

- Kept: derivative-label sidecars, the matched and origin screens, epoch
  snapshots and frozen splits, the trained-temperature restriction.
- Guards, in order: matched screen → 648-point origin → matched-bias Miller →
  84-job/358-row circuit pilot. The pilot does not replace the
  92-job/366-row qualification pass.
- Open: LEVEL=72 control failures in LDO and SRAM-mode rows, and the remaining
  Phase 1 attribution (high-NFIN DC, polarity swaps).

## Acceptance

A screen arm is rejected for any of the following against its control or the
preserved baseline:
- lost convergence or a new qualification failure;
- broken closure or a new resolved wrong-sign slope;
- a per-temperature/terminal p95/p99 tail beyond 1.02× the control plus the
  frozen floor.

Before promotion, a single-seed survivor needs four-seed replication,
untouched confirmation geometries and temperatures, BSIM-AR transfer and
five-technology qualification. Exploratory reports also give paired
per-group deltas and gained/lost convergence.

## Decisions (2026-10-04)

1. BSIM-AR replication uses `medium` and names the size in every report. R's
   registered large-model test is the only exception.
2. LEVEL=75/76 raise at any temperature other than the three trained ones
   (`TRAINED_TEMPERATURES_K`).
3. Hot (+125 °C) scope is deferred; hot rows stay in the existing gates and
   denominators.
