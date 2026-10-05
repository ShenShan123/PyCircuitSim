# Improving NN compact model accuracy

Status: **revision 14 (2026-10-04)**; the earlier families were re-tried on
the full-terminal stack and none survives. Every arm screened so far is rejected or
incomplete, including the source-current basis (SB) and KCL-projected
four-current basis (K); the shipped V7.7.6 models are unchanged and no
checkpoint is promoted. The K diagnostic confirmed source-task
interference in the shared trunk. K2 (proposal 1: K with a separate source
network) is implemented and registered for training.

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

Re-evaluated 2026-10-04 against the original records (`git show
4e46191:docs/CHANGELOG.md`, V6.4.7 S10/S11/S17c; `17ef3cf`, V6.5.1–V6.5.3;
the [V7.6.4 closure plan](2026-08-29-v764-complex-circuit-closure-loop.md)).
All ran on the retired LEVEL=73/74 stack and pre-V7.7.7 harness.

**Re-try (2026-10-04).** Each family was then re-run as arm E1–E7 under this
plan's protocol and vetoes ([report](../accuracy/2026-10-04-earlier-family-retry.md),
[registrations](2026-10-04-earlier-family-retry.md); merged from
`retry/earlier-families` at `cd4b4b8`). Artifacts are in the
`PyCircuitSim-retry` worktree's `results/retry/`. The 16 retrained C/O
controls reproduce the preserved controls bit-for-bit. No arm survives; the
Verdict column gives the re-try result.

| Change | Original outcome | Re-evaluation | Verdict |
|---|---|---|---|
| id-Sobolev loss (V6.4.7 S10): autograd gm/gds/gmb in asinh-normalized space | PMOS gds 55.8% → 1.7% (λ=0.3); DC-transfer opamp gain collapsed 0/4 seeds | The gate was the large-signal DC transfer slope, not Miller AC. Control was healthy on only 2/4 of the same seeds (Fisher p ≈ 0.43), and collapse persisted at λ=0.005 with val-MAE equal to control, so the term was not shown to cause it. Its "derivative fidelity anti-correlates with gain" conflicts with the newer forced-OP Miller attribution and the external review. Trained stably on 4 seeds × 5 λ, unlike J **Re-try E1/E1b: ERROR 3/4, REJECTED 1/4.** The S10 label is mapped through the *predicted* current, so a row lowers its loss by inflating it (captured inner 773, past float64 `sinh`). In the completed bundle the drain-gds p95 median ratio is 0.49 (0.68 without \|Vds\| ≤ 5 mV rows), but 34/36 derivative groups breach |
| Subthreshold loss (V6.4.7 S11): second asinh scale (1e-9 A) for sub-µA `i_d` plus OFF hinge | Weak-band \|id\| error 3.5–5× lower, other gates neutral-to-positive; SRAM `force_ic` collapsed in 6/7 cells | S17c found `force_ic` was a wordline-ON read-disturb harness bug (LEVEL=72 also failed 0/8) and retracted S11's premise. Never re-run on the retention test. It resolves leakage without moving the global `s_id`, the trade-off that rejected N. The CLI allows it only for BSIM-AR **Re-try E2 (λ=0.002): REJECTED 4/4.** Leakage target met: cold/nominal off-current median 0.53–1.20 → 0.09–0.42 decades. But 35–36/36 derivative groups breach and 651–1,354 gds turn negative |
| Charge-Sobolev, µA-band retune (V6.5.1–2) | Did not move the TSMC5 switch-cap over-charge | V6.5.3 traced that over-charge to a clock-rail render bug, so the kill reason is void. Autograd caps still matched OSDI (0.3–2.5%; ∂qd/∂Vd ~0.1%), device AC is 10/10, and Miller attribution points to OP and gds **Re-try E3 (µA band) and E4 (charge-Sobolev on FD-checked OSDI charge Jacobians): REJECTED 4/4 each.** E3 off-current → 0.14–0.55 decades. E4 cuts held-out ∂q/∂V p95 2.9–4.7×. Both fail derivative and sign vetoes |
| V7.6.4 closure loop: anchoring, Hermite, pass-current, LDO-curve loss, Newton cap, distillation, local adapters | AnalogGym/LDO basin entry never reached | Only the two adapter cycles failed on a 1.02× tail (1.0232×, 1.0229×). Hermite current-J supervision improved held-out J by 1.2% vs 25% required; the circuit arms solved LDO 0/28. The question was basin entry on the retired AnalogGym bench **Re-try E5 (anchoring): REJECTED 4/4. E6 (Hermite = J + `hypot`): ERROR 3/4 (forward overflow, epochs 50–60), REJECTED 1/4.** The LDO-, trace- and adapter-bound cycles need removed infrastructure; the 0.1 V cap is already default |
| LDS weighting | `clip(1/count, 0.01, 100)` saturates for every bin ≥ 100 rows | Confirmed in `compute_lds_weights_per_target`. A working LDS on asinh targets would pack sub-µA rows into the central bins and down-weight them (inferred, not measured) **Re-try E7 (density-normalized LDS): REJECTED 4/4** (34–36/36 derivative groups, 751–941 new negative gds) |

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
| SB | Source-current basis: learn `i_s`, derive `i_d` by KCL | Registered target met in 4/4: 398 K source p99 at 0.3–10% of control, and every cold/nominal off-current median falls (e.g. 0.98 → 0.38 decades). But the derived drain row carries the summed head error: hot drain p95 1.2–2.8×, gds p95 1.2–2.4×, 382–668 new negative gds per bundle | Rejected |
| K | Four learned currents, KCL residual removed by weights `σ_k²(s_k²+I_k²)` | Target met in 4/4 (398 K source p99 at 0.6–12% of C); every cold/nominal off-current median falls; hot drain p95 0.65–1.57× C. But K's *raw* drain head fails at hot \|Vds\| ≤ 5 mV (gds p99 73–625 mS vs C 4–17 mS; 730–978 new negative gds); 143/144 derivative groups breach | Rejected; cause unproven |
| K-diag | K with source loss active vs masked, seeds 42/7, TSMC5 NMOS | Masked matches C (hot-region gds p99 8.3/12.0 mS vs C 12); active 2,154/515 mS. No snapshot rescues it; K reproduced bit-for-bit | Source-task interference confirmed |

Evidence: [V7.7.7 comparison](../accuracy/2026-10-03-v777-model-experiments.md),
[next-cycle report](../accuracy/2026-10-03-next-cycle-model-experiments.md),
[source-basis screen](../accuracy/2026-10-04-source-basis-screen.md),
[KCL-closure screen](../accuracy/2026-10-04-kcl-closure-screen.md).
The SB and K runs' C retrains reproduced the preserved C bit-for-bit
(`dd34387`, `cd68101`).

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

1. **K2: separate source-current network (in progress).** K-diag shows that
   learning `i_s` through the shared trunk corrupts the drain slope. K2 keeps
   K's closure and screen but predicts `i_s` with its own MLP.
   - [x] `--current-basis kcl_split` builds `DirectNetSplit`. Its `main` is
     the default six-output DirectNet, with C's initialization and later
     random draws. `source` is a 128-wide MLP of the same depth, fed a
     *detached* tech embedding and initialized from a forked generator
     (seed 20261004). The runtime loader recognizes the split layout. Tests
     check identical main initialization, no source-loss gradient reaching
     `main`, and screen == runtime stamp; 1,462 tests pass, none skipped.
   - [x] CPU cost: 428,711 vs 340,902 parameters (+26%). One single-row
     eval with current Jacobians takes 2,761 vs 1,387 µs (2.0×, one thread).
     This is a promotion cost to weigh, not a veto.
   - [ ] **Registration.** Same protocol as SB/K: per bundle, a C retrain
     and a K2 candidate on the preserved C's A100; C must reproduce
     bit-for-bit. Screen with `--basis kcl_split`, all vetoes unchanged.
     Under decision 3 the primary is no longer hot: in every bundle, the
     resolved off-current median must fall by ≥ 20% against matched C at
     both 248 K and 300 K. Secondary (diagnostic, not a gate): the
     K-diag hot-region drain gds readback, where K2 separation succeeds if
     p99 ≤ 3× C at TSMC5 NMOS.
2. **Signed input warp** `asinh(Vds/1 mV)` with `s_id = 1e-7 A` on O data,
   against an identical N control. It amplifies any wiggle by 1000 /V at
   Vds=0; any new resolved negative origin gds kills it.
3. **PDK-bin identity feature** on unchanged C data and update budget, to test
   the piecewise-parameter discontinuity that B's added data could not fix.
4. **Pairwise resolved secants**, from scratch, only after a matched-bias
   Miller diagnostic shows a small MNA KCL residual and better forced-bias AC
   gain; nothing yet shows it avoids the id-Sobolev opamp collapse.
5. ~~**J stability screen** with the `hypot` repair~~ — answered by re-try
   E6: with `hypot` the run still overflows in 3/4 bundles (predicted current
   past float64 `sinh`), and the completed bundle is rejected. Any J or
   secant successor (item 4) must not map labels through the predicted
   current: E1 shows that factor lets a row inflate its current to shrink
   its label.
6. **Conditional:** separate current/charge networks (only if gradient
   conflict is measured) and a zero-drain-plus-secant drain surface (only if
   the leakage–slope conflict survives 1–2).
7. **Calibrate the derivative vetoes from seed spread (new; about
   9 A100 job-hours plus CPU screens).** Retrain C at seeds 7/17/123 for all four bundles,
   then re-screen each C seed against seed 42. A guard any C seed breaches
   measures retraining noise, not a mechanism. With the measured spread,
   re-score the stored SB, K, E2 and E3 screens without retraining. E2/E3
   met leakage targets and may fall within noise on derivatives. Promotion
   thresholds stay frozen; this sets what an exploratory breach means.
8. **Stop-gradient source head (new; if K2 separates but costs too much).**
   Predict `i_s` from *detached* main-trunk features with a small head. This
   keeps K2's gradient isolation at near-C inference cost; shared features
   may limit the source fit.
9. **Leakage arm plus separation (new; after 7).** If E2's subthreshold scale
   or E3's µA band survives calibrated vetoes, combine it with K2 isolation.
   Only individually passing mechanisms are combined.

The `--current-basis source|kcl|kcl_split` options, their screen
(`scripts/screen_current_basis_candidate.py`) and tests remain available as
rejected arms for diagnostics.

Prerequisites still open: four-seed control spread (now more pressing:
re-try E5 changes only the fitted normalization, yet breaches 34–36/36
derivative groups like the real mechanisms, so single-seed derivative
breaches may not exceed retraining noise); LEVEL=72 control failures
in LDO and SRAM-mode rows; remaining Phase 1 attribution (high-NFIN DC,
polarity swaps).

## Acceptance

A screen arm is rejected for any lost convergence against its control or the
preserved baseline, new qualification failure, broken closure, new resolved
wrong-sign slope, or a per-temperature/terminal p95/p99 tail beyond 1.02×
control plus the frozen floor. Single-seed survivors need four-seed
replication, untouched confirmation geometries/temperatures, BSIM-AR
transfer and five-technology qualification before promotion. Exploratory
reports also give paired per-group deltas and gained/lost convergence.

## Decisions (2026-10-04)

1. **BSIM-AR replication** uses `medium`, with the size named in every
   report; `large` is not funded for replication.
2. **Temperature support** is restricted to the three trained temperatures.
   LEVEL=75/76 now raise at any other temperature, even inside the
   normalization box (`TRAINED_TEMPERATURES_K`).
3. **Hot (+125 °C) scope** is deferred. No separate hot bundle, hot-card
   audit or hot-specific target for now. Hot rows stay in the existing gates
   and denominators. The running K diagnostic was registered before this
   decision and finishes as registered.
