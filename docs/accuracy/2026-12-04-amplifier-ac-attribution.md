# Amplifier AC attribution (2026-12-04)

**No simulator or interface defect was found that worsens converged NN
amplifier AC accuracy.** The open-loop AC errors come from the NN fit of
saturation output conductance
(gds) at sub-µA to µA bias. A separate finding concerns convergence, not
accuracy. The follow-up plan is in Git at `47b8240`; its outcome and open items
are in the [changelog](../CHANGELOG.md#v777-accuracy-cycle-2026-10-01-to-2026-12-05--no-promotion). These are diagnostics, not gate evidence; the published scores
remain the [V7.7.6 campaign](v776-evaluation.md).

Runtime: `main` at `423db93`, CPU, one thread, NGSPICE 45.2, the 80 V7.7.2
bundles (now tracked in `released_checkpoints/v772_r2`). The artifacts in
`results/ac_triage_20261204/` were deleted on 2026-12-09.

## Where the AC error is

From V7.7.6 (limiter off), as ranges over the converged techs. Closed-loop AC
is accurate: gain errors are ≤ 2% in the unity-gain, 5T-OTA and 12T buffers.

| Row | DN-medium | AR-large |
|---|---:|---:|
| Miller open-loop DC-gain error | 4.6–11.9 dB (0/5 pass) | 0.25–13.9 dB (4/5) |
| `opamp_rejection` differential gain error | 14–37% | 0.8–28% |
| `ldo_regulator` PSRR error | 5.1–24.6 dB | 3.7–6.9 dB |
| `ldo_regulator` output-impedance error | 2.7–125% | 3.6–19% |

## Checks that cleared the simulator and interface

| Check | Scope | Result |
|---|---|---|
| LEVEL=72 AC gate (`verify_ac.py`) | RC, CS amplifier, floating bulk | 3/3, bit-exact |
| PyCircuitSim LEVEL=72 control vs NGSPICE | 19 AC analyses × 5 techs: 94/95 rows (TSMC5 12T buffer uncovered) | ≤ 0.017% on every figure of merit |
| LEVEL=72 control, Miller open loop | 5 techs, refined reference bias | ≤ 2.2e-5 dB; Vout ≤ 3.6 µV |
| NN stamps vs float64 finite differences of the same NN | every NN device at every AC operating point, all 8 family/size sets | DirectNet (1,594 evaluations): conductance ≤ 6.1e-4, capacitance ≤ 3.7e-5. BSIM-AR (1,335): ≤ 1.6e-4 and ≤ 5.4e-7. BSIM-AR runs stopped at a 4 h cap inside the LDO/buffer transients |
| Generator labels vs runtime LEVEL=72 stamp | 6 non-diode Miller devices × 4 techs, at their bias | Id and gds identical (0.00%) |
| Stored training rows vs today's generator | Miller geometries that are trained bins (7 of 10 tech/polarity pairs), 300 rows each | identical (0.00); OSDI hash matches the dataset record |
| Geometry, temperature, multiplier, tech code, input vector | Miller devices | identical; codes match the local training vocabulary |
| Gate and bulk leakage stamps | 40 Miller cells | NN − reference ≤ 8e-13 A |
| Independent MNA assembly at the NGSPICE OP | 40 cells | LEVEL=72 residual ≤ 4e-13 A; reproduces the harness forced-OP gain |
| float32 vs float64 NN inference | Miller: 3 cells converged in both; DN-medium topology: 10 cases × 5 techs (BSIM-AR not compared) | Miller gate moves ≤ 0.024 dB; no AC figure of merit moves > 5% |

Two notes:
- TSMC5/6/7 NMOS at the bench's L = 16 nm is not a trained L. Its PDK card
  equals the nearest trained L (15.72 / 14.83 nm), but the next trained
  point, 20 nm, lies in another PDK L-bin. The NN's gds error there (e.g.
  TSMC7 +36%) is the same size as at the on-grid TSMC12, so this is not the
  driver. The support box is checked per dataset, not per variant, so such
  interpolation passes silently.
- The `diffpair_ideal` common-mode gain error (NN 27–87%, LEVEL=72 control
  22.7%) is a metric artifact: the reference gain is ~1e-8 V/V. That row is
  diagnostic-only.

## Mechanism: output conductance in moderate inversion

The Miller first stage runs at 0.2 µA (TSMC5) to 4 µA (TSMC7) per side,
NFIN=2, in saturation. A device replay at the NGSPICE operating point
attributes the NN residual through the circuit adjoint.

- **DN medium/large:** Id is off by 0.1–5% and gm by ≤ 5%. gds is off by
  10–100% (medium) and up to ±190–290% (large/XL).
- **AR medium:** Id is off by up to −28% and gm by −13 to −19%, yet it passes
  4/5. Its pair gds errors are small and matched; the exception is TSMC5
  (`ERROR` in V7.7.6).
- **AR large/XL:** gds mostly within ±15%.
- Matched pairs cancel common error. The uncancelled mn1−mn2 current is the
  gds error integrated over the pair's 23–50 mV Vds difference, which
  explains 46–140% of it.
- The result is 0.03–1 mV of input offset. At 56–67 dB of gain that moves
  Vout by 100–400 mV. For DN-medium TSMC5, −0.2 mV accounts for ~10 of its
  11.9 dB.
- The replay's predicted offset rank-predicts the gate on 37 unique converged
  cells: Spearman ρ = 0.70, p = 1e-6.
  - |offset| ≤ 100 µV: 10/10 pass; above it, 8/27 pass. The threshold was
    chosen on this same data.
  - First order is invalid where the predicted |ΔVout| exceeds the supply
    (5 cells).

## Retrain noise

C seeds 42/7/17/123 (DirectNet medium, identical recipe) give a Miller gate
of 11.86 / 6.05 / `ERROR` / 0.08 dB at TSMC5 and 4.64 / 0.11 / 0.98 / 2.61 dB
at TSMC12. gds errors change sign between seeds, so a single-seed Miller
verdict, including the earlier O and K2 readings, sits inside this envelope.

- The seed-mean offset is −52 ± 70 µV (TSMC5) and +108 ± 192 µV (TSMC12);
  neither differs from zero.
- Averaging the four seeds' stamps gives −51 and +106 µV.
- Bringing the mean's standard error to 50 µV would take ~8 seeds (TSMC5)
  and ~59 seeds (TSMC12).

## Convergence (separate from accuracy)

- float32 and float64 disagree on convergence in both directions.
  - LDO line regulation fails in float32 and converges in float64 on
    TSMC5/6/7/16.
  - TSMC12 LDO and the multistage buffer go the other way.
  - Float64 is not a fix.
- The PyCircuitSim LEVEL=72 control also fails LDO line regulation on those
  four techs while NGSPICE converges. This is the plan's open LDO control
  item.
- Of the Miller rows, AR-XL TSMC5 has a 0.25 dB error but fails on an
  unconverged OP; in float64 it converges at 0.24 dB. AR-medium TSMC5 leaves
  the support box in float32; in float64 it converges 34.8 dB off.

## Band screen calibration

`scripts/screen_amplifier_band.py` compares NN and label Id, gm and gds on
saturated points at the bench geometry: 0.05–10 µA per fin, two body biases,
5 mV Vds steps. It takes seconds per DirectNet bundle.

- Across DirectNet sizes (16 unique cells), p90 band gds error rank-predicts
  the Miller gate: ρ = 0.81, p = 1.5e-4.
- On held-out cells (BSIM-AR plus within-recipe seeds, n = 19) the
  correlation is ρ = 0.45, p = 0.055. Within one recipe the gate is
  placement luck.
- Across seeds the metric is quiet: TSMC12 median 9.2–11.9%.
- Robust-pass quality is BSIM-AR XL, all five techs within the accuracy
  gate: median 2.7–7.6% per tech × polarity, p90 6.9–26.2%.
  - The shipped DN-medium averages 11.4% median and 46.7% p90.
- No surviving retry checkpoint (DN-medium, TSMC5/12) reaches it:
  - J_small, a physical-unit Jacobian loss: 7.6–11.3% vs its control at
    4.8–13.4%.
  - Secants: mixed.
  - N_control is best at 4.2–12.2%.
- Pilot convergence noise: four same-recipe DN-medium seeds converge
  313–341 of 358 rows. Seed against seed loses 3–33 rows and gains up to 2
  qualification failures.
