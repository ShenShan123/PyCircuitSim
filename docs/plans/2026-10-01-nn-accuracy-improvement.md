# Improving NN compact model accuracy

Status: **revision 11 (2026-10-04)**. Every arm screened so far is rejected or
incomplete, including the source-current basis; the shipped V7.7.6 models are
unchanged and no checkpoint is promoted. Next: a magnitude-weighted KCL
closure (proposal 1).

Targets: DirectNet-Full LEVEL=75 and BSIM-AR-Full LEVEL=76. Measurements live
in the linked `docs/accuracy/` reports and artifacts in `results/`. Phase
procedures, launch registrations and review findings through revision 10 are
in git history (`git show 28e62a3:docs/plans/2026-10-01-nn-accuracy-improvement.md`).

## Baseline

The [V7.7.6 campaign](../accuracy/v776-evaluation.md) (limiter off) scores
the V7.7.2 bundles; the [accuracy index](../accuracy/README.md) is authoritative.

- [DirectNet medium](../accuracy/DirectNet-L75-clean.md): simple-v1 20/20,
  device DC 129/129, device AC 10/10, inverter 100/100, **Miller AC 0/5**
  (Miller DC gain 5/5).
- [BSIM-AR large](../accuracy/BSIM-AR-L76-clean.md): Miller AC 4/5; TSMC5 is a
  converged FAIL.
- TSMC5 is weakest in both families: Miller AC, SRAM SNM 6–7%, hot NMOS
  surface error 19–22%.
- 76/360 `ERROR` rows are beta multiplier and 52 SRAM modes; the limiter
  changes none of them.
- Cold/nominal off-current exceeds the reference by 0.53–1.20 decades median
  on the raw-reference screen ([next cycle](../accuracy/2026-10-03-next-cycle-model-experiments.md#value-guards-and-leakage)).

## What has been tried

### Earlier families (priors, not qualification evidence)

| Change | Outcome | Verdict |
|---|---|---|
| id-Sobolev derivative heads | gds error 55.8% → 1.7%, opamp collapsed on 4/4 seeds | Rejected; heads removed in V7.7.0 |
| Subthreshold loss (V6.4.7) | Fixed weak band, collapsed SRAM bistability in 6/7 cells | Rejected |
| Charge-Sobolev, µA-band retune (V6.5) | Autograd capacitances already matched OSDI to 0.3–2.5% | Killed |
| Hermite supervision, normalization anchoring, exact OSDI Jacobian fine-tune, reference-seeded loss, distillation, local adapters (V7.6.4) | Tails regressed beyond 1.02× | Rejected |
| LDS weighting | Every bin saturates the clip; training is plain MAE | Inert |

### Diagnostics and harness repairs (V7.7.7 review rounds and Phase 1)

- **Leakage floor.** With the asinh scale near 7 µA, sub-µA currents sit in
  the linear band; sign is random below ~1–10 nA. Lowering `s_id` to 1e-10 or
  1e-12 A fixed sampled leakage but gave ~zero on-state origin gds (−99%
  current at 1 mV, hot) and 1.6× on-state error. One scalar trades leakage
  against origin slope; the 0–8 mV region is also a sampling gap.
- **References.** Stored labels and NGSPICE are quantized near 0.11 pA, so
  sub-pA columns are not targets. Hot gate current is a whole-surface regime
  (TSMC5 NMOS: 89% of 398 K rows above 1 µA).
- **Repaired harness defects:** actual-NFIN bin selection in circuit and
  LEVEL=72 card builders (the NN had been scored against the wrong bin);
  inverter-energy integration (the LEVEL=72 control reproduced the apparent
  NN error). See the [Phase 1 report](../accuracy/2026-10-03-v777-phase1-attribution.md).
- **Reproducibility.** Same-seed A100 retraining is bit-identical; the
  Blackwell GPU caused divergence (one bundle pair: Miller 15.9 dB FAIL vs
  2.7 dB PASS). TSMC6 duplicates TSMC7. No seed spread exists.
- **Miller attribution.** No Miller device entry lies below 30 nA or within
  8 mV of Vds=0; at the forced NGSPICE operating point the TSMC5 gain error
  falls from 11.86 to 3.91 dB, so both operating point and slope matter.

### Screened model arms

Each arm changed one mechanism against a same-commit, same-GPU control
(DirectNet medium, TSMC5/12 × NMOS/PMOS, seed 42).

| Arm | Change | Outcome | Verdict |
|---|---|---|---|
| O | Signed drain-origin coverage grid | TSMC12 Miller AC → PASS; 15 converged rows lost | Rejected |
| N | Fixed `s_id = 1e-7 A` on O data | 130/130 qualification rows; 5 solves lost, hot TSMC5 leakage p95 worse, −5.4 mS gds at a hot interpolated point (+2.7 mS ref) | Rejected |
| R | Large model, annealed matched budget | TSMC5 Miller → PASS; TSMC12 NFIN=10 → FAIL, 10 solves lost, 4 new negative gds | Rejected |
| S | Guarded validation-only snapshot selection | Only R's ordinary epoch eligible | No gain |
| W | Capped worst-group loss | Drain MRE improved in all bundles, but all 36 derivative-p95 groups fail, 230–356 newly negative gds per bundle, −3.0 mS origin point | Rejected |
| B | Within-bin NFIN coverage | Held-out value/derivative vetoes fail in 4/4 (TSMC12 PMOS drain R² 0.9957 → 0.9385); origin screen passes | Rejected |
| J | Physical-unit Jacobian loss, from scratch | 3 training ERRORs + 1 stopped: predicted currents reached 7e194 A and overflowed `sqrt(s²+I²)`; `hypot` repair replays the captured steps | Incomplete; stability unproven |
| S | Source-current basis: learn `i_s`, derive `i_d` by KCL | Registered target met in 4/4: 398 K source p99 at 0.3–10% of control, and every cold/nominal off-current median falls (e.g. 0.98 → 0.38 decades). But the derived drain row carries the summed head error: hot drain p95 1.2–2.8×, gds p95 1.2–2.4×, 382–668 new negative gds per bundle | Rejected |

Evidence: [V7.7.7 comparison](../accuracy/2026-10-03-v777-model-experiments.md),
[next-cycle report](../accuracy/2026-10-03-next-cycle-model-experiments.md),
[source-basis screen](../accuracy/2026-10-04-source-basis-screen.md).
The S run's C retrains reproduced the preserved C bit-for-bit on `dd34387`.

### External review and census (2026-10-04)

A two-round Codex review (`gpt-6-sol`; [summary](../../results/research_review_20261004/RESEARCH_REVIEW.md))
found the W/B rejections justified. Its lesson: a value-only fit leaves voltage
derivatives underdetermined, so value metrics cannot select models for Newton
or AC use. It ranked four new mechanisms (below).

- **Opvar check** ([script](../../results/research_review_20261004/branch_basis_check.py)):
  648 PyCMG points, TSMC5/12, both polarities, three temperatures. BSIM-CMG
  opvars reconstruct terminal currents within 1.3e-13 A (`ig = −IGTOT`,
  `id ≈ −IDEFF`, `is ≈ −ISEFF`). At hot TSMC5 NMOS off-state the source
  current is the 0.635 nA channel current while drain and gate carry ~2.07 mA.
- **Closure-cancellation census** ([script](../../results/research_review_20261004/closure_cancellation_census.py),
  [counts](../../results/research_review_20261004/closure_cancellation_census.json)),
  all C rows. Deriving the source by KCL (today's basis) amplifies head error
  by κ > 1e6 in up to 83,037 hot rows per bundle. Deriving the drain instead
  gives κ > 1e6 in zero rows of any bundle, temperature or Vds sign
  (max 9.4e5; reverse-mode max 661).

## Proposals to try

In priority order. Each is one change on DirectNet medium, TSMC5/12 ×
NMOS/PMOS, seed 42, about 8 shared-A100 job-hours, stopping at the first
rejection: held-out value/sign/full-Jacobian → 648-point origin →
matched-bias Miller → 92-job/366-row circuit pilot.

1. **Magnitude-weighted KCL closure.** S showed that a fixed derived
   terminal only moves the closure error. Instead, predict all four terminal
   currents with their own asinh scales and remove the KCL residual
   `r = Σ I_k` as `I_k ← I_k − r·w_k/Σw`, with smooth weights
   `w_k = σ_k²(s_k² + I_k²)` (frozen before training; `σ_k`, `s_k` are the
   head's asinh-space std and scale). Small terminals (hot source, off-state drain) then
   keep their own head error, while large terminals absorb the residual. In
   on-state the drain takes about half the source/drain disagreement
   instead of all of it. KCL stays exact and autograd gives the full
   Jacobian, including the weight derivatives. Labels are the existing C
   float64 currents. Target: keep S's hot-source and off-current gains with
   drain-row tails and gds within the existing 1.02× guards. Reuse the S
   screen and matched-C protocol; the screen must also confirm smoothness
   (no new negative gds).
   - [x] Implemented as `--current-basis kcl` (seven heads;
     `neural_network/models/kcl_closure.py` shared by runtime and screen;
     screen `--basis kcl`). Tests cover: the screen's `predict()` equals
     the runtime values and stamp in all three bases (multiplier 2); the
     analytic projection Jacobian matches autograd of the projected values
     (and fails without the weight-derivative term); small-terminal
     protection; and the documented risk that the drain inherits about half
     of a source-head slope error in on-state.
   - [x] Pre-GPU Codex design/code review (`gpt-6-sol`,
     [response](../../results/research_pipeline_kcl_20261004/review1.md)):
     no functional defect; no-go until the screen-parity test, the weight
     formula and the AGENTS.md closure exception were fixed (all now done).
     It expects K is more likely to fail the derivative vetoes than pass;
     the run is a rejection experiment.
   - [ ] Matched C/K training and screen; registered primary as for S.
2. **Signed input warp** `asinh(Vds/1 mV)` with `s_id = 1e-7 A` on O data,
   against an identical N control. It amplifies any wiggle by 1000 /V at
   Vds=0; any new resolved negative origin gds kills it.
3. **PDK-bin identity feature** on unchanged C data and update budget, to test
   the piecewise-parameter discontinuity that B's added data could not fix.
4. **Pairwise resolved secants**, from scratch, only after a matched-bias
   Miller diagnostic shows a small MNA KCL residual and better forced-bias AC
   gain; nothing yet shows it avoids the id-Sobolev opamp collapse.
5. **J stability screen** with the `hypot` repair, before any J accuracy run.
6. **Conditional:** separate current/charge networks (only if gradient
   conflict is measured) and a zero-drain-plus-secant drain surface (only if
   the leakage–slope conflict survives 1–2).

The source-basis option (`--current-basis source`), its screen
(`scripts/screen_current_basis_candidate.py`) and tests remain available as
a rejected control arm for proposal 1.

Prerequisites still open: four-seed control spread; LEVEL=72 control failures
in LDO and SRAM-mode rows; remaining Phase 1 attribution (high-NFIN DC,
polarity swaps, hot-card audit).

## Acceptance

A screen arm is rejected for any lost convergence against its control or the
preserved baseline, new qualification failure, broken closure, new resolved
wrong-sign slope, or a per-temperature/terminal p95/p99 tail beyond 1.02×
control plus the frozen floor. Single-seed survivors need four-seed
replication, untouched confirmation geometries/temperatures, BSIM-AR
transfer and five-technology qualification before promotion. Exploratory
reports also give paired per-group deltas and gained/lost convergence.

## Open decisions

1. **BSIM-AR replication budget**: 320–704 GPU-h per arm at `large`, or
   replicate smaller and confirm one `large` seed (recommended).
2. **Temperature support**: restrict the runtime to the three trained
   temperatures now (recommended), or add an intermediate level.
3. **Hot TSMC5 scope**: keep the hot gate-current rows as reference, or train
   +125 °C TSMC5 separately; decide after a PDK card-fidelity audit.
