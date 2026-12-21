# Faster NN compact-model inference

Status: **P1, P2, P4 and P5 implemented in V7.7.9 (2026-12-06); P5's
device bypass added 2026-12-08.** P1 ships enabled; P2–P5 are opt-in. The
V7.8.0 `fast` arm is the deferred re-gate. When step C4 of the
[V7.8.0 plan](2026-12-08-v780-encoder-decoder-regate.md) reports that arm,
its numbers supersede this page, and the page is deleted.

- Compressed on 2026-12-16 to its measured outcome, P3, P6 and "Not
  proposed". The removed sections are in Git at `47b8240`: Why, Where the
  time goes, Measured levers, the P1/P2/P4/P5 proposals, Verification,
  Suggested order and Reproduction.
- [AGENTS.md](../../AGENTS.md) owns the knob contracts. Under its
  performance rules, a lever that changes float32 summation order is
  perturbing, so it ships disabled until a full accuracy re-gate.

## Outcome (V7.7.9)

The evidence directory `results/v779_work/` was deleted on 2026-12-16. Its
uncommitted worktree states are on the local branches
`archive/v779_work-{bypass_src,p4snap,p5fix_src}`. Timings come from one
loaded host (load average about 290 on 152 cores), so ratios are more
reliable than absolute times.

| Lever | Knob | Default | Gate | Measured |
|---|---|---|---|---|
| P1 glue | — | on | 256/256 `_eval` arrays and 12 catalog traces byte-identical to V7.7.8 | DirectNet small DC eval about 1.15× |
| P2 batched VJP | `PYCIRCUITSIM_NN_BATCHED_VJP=1` | off | `verify_batched_vjp.py` 18/18; latch march | transient eval 1.7–2.1×, DC 1.1–1.5×, both families |
| P3 AR cache | `PYCIRCUITSIM_NN_AR_CACHE=1` | off | `verify_ar_cache.py` 10/10 | unchanged |
| P5 lagged Jacobian | `PYCIRCUITSIM_NN_LAGGED_JACOBIAN=1` | off | `verify_lagged_jacobian.py` 11/11; latch march | see below |
| P4 batched devices | `PYCIRCUITSIM_NN_BATCHED_DEVICES=1` | off | `verify_batched_devices.py` 22/22; latch march, alone and with P5 | see below |
| P5 device bypass | `PYCIRCUITSIM_NN_DEVICE_BYPASS=1` | off | `verify_device_bypass.py` 19/19; latch march, alone, with P5, with P4 and with both | see below |

- **P1.** The byte-identical evidence:
  - The `_eval` arrays cover both families, NMOS and PMOS, DC and transient
    modes, m = 2, a lifted source and both normalization modes.
  - The traces are `inverter_energy`, `opamp_rejection` and
    `unity_gain_buffer` (DirectNet only) on TSMC5 small: 7 DirectNet and 5
    BSIM-AR analyses, with identical metrics and ERROR rows.
  - The gain is below the 1.3× estimate. Most of the remaining glue is the
    autograd Python wrapper and the KCL closure. A bit-identical closure
    would have to match NumPy's reduction order.
- **P2.** Values stay byte-identical. The Jacobian moves by at most 2.9e-5
  of each matrix's largest entry; the shipped sequential float32 path
  itself departs from a float64 evaluation by up to 4e-5.
  - AC analysis reads the Jacobian directly, so P2 changes AC results at a
    fixed operating point, not only the Newton path.
  - On TSMC5 small, open-loop `opamp_rejection` AC traces moved by up to
    0.45% (BSIM-AR) and 0.025% (DirectNet). That is the same order as the
    AR cache alone (0.44%). The re-gate must score AC rows as numeric
    changes.
- **P5 lagged Jacobian.** Transient only, and never with the NN limiter.
  - **Acceptance tolerance.** `|G + coeff·C|·(VNTOL + RELTOL·|V|) + ABSTOL`,
    the current a voltage-test-sized perturbation drives. A fixed
    ABSTOL-only test failed 36% of checks in quiescent steps: on the
    DirectNet inverter it kept 16,788 backward passes, against 4,524 for
    the voltage-equivalent form.
  - **Drift bound.** `ln 2·kT/q` is 17.9 mV at 300 K. For an ideal
    subthreshold device it keeps the stamped conductance within 2× of the
    true one per drifting input, about 4× if Vgs and Vds drift together.
    That is a device-physics heuristic, not a guarantee for an NN surface.
    Every cell also run without the bound gave identical counts and traces:
    all DirectNet cells, and the BSIM-AR inverter, NAND, NOR, SRAM hold and
    the P2+P3 pair.

  Lagged off versus on, TSMC5 small, one process per cell:

  | Cells | Wall | Full evaluations | Max \|ΔV\| |
  |---|---:|---:|---:|
  | DirectNet: 10 transients (inverter, NAND/NOR, six SRAM modes, unity buffer) | 1.7–3.9× | 0.02–0.48× | 8.5 µV (NOR `v(pint)`); others ≤ 0.1 µV |
  | BSIM-AR: inverter | 2.8× | 0.21× | 27 nV |
  | BSIM-AR: NAND, NOR, SRAM write, unity buffer | 1.8×, 1.7×, 1.5×, 1.8× | 0.40–0.49× | 27 µV (NOR `v(pint)`); others ≤ 0.23 µV |
  | BSIM-AR: SRAM hold (state 0) | **0.87×, slower** | 0.86× | 53 nV |
  | BSIM-AR, P2+P3 in both arms: inverter, NAND | 2.0×, 1.6× | 0.26×, 0.40× | 0.15 µV |

  - Every pair ran on the same time grid. Three DirectNet cells
    (`ota_5t_buffer`, `multistage_buffer_12t`, `ldo_regulator`) end in the
    same ERROR in both arms.
  - **NOR `v(pint)`** is held only by two off PMOS devices. P2 alone, which
    changes nothing but Jacobian rounding, moves it by 6.8 µV (DirectNet)
    and 26 µV (BSIM-AR). Any change of Newton path moves it that much,
    inside the solver's 70 µV voltage tolerance there.
  - **BSIM-AR quiescent cells do not pay.** BSIM-AR outputs jitter by about
    2,000 float32 ulps between nearby biases, so in a hold the prediction
    test often fails on model noise. A noise-floor term would loosen the
    acceptance test to buy speed, and only a re-gate could validate it, so
    none was added.
  - **Combined.** P2+P3 take the BSIM-AR inverter cell from 473 to 144 s,
    and P5 then takes it to 72 s (unbounded runs), 6.6× in total against an
    estimate of about 3×.
- **P4 batched devices.** Ignored while the NN limiter is on.
  - **Left on the batch-1 path:** cache hits (including P5 lagged stamps),
    support failures, non-finite rows and single-member groups. A circuit
    with one device per checkpoint, such as the inverter, is unchanged.
  - **Flags off:** byte-identical on 256 `_eval` arrays, 17 DirectNet and 5
    BSIM-AR catalog traces and every gate metric.
  - **Values move, unlike P2.** Over 16 rows per bundle and mode, batch rows
    are up to 2.5× (RMS) further from a float64 evaluation than batch-1
    rows (DirectNet small currents: 1.3e-5 against 5.8e-6). The batch-1
    path itself departs by up to 4.5e-3 RMS on DirectNet XL currents.
  - **Gate** (DirectNet small, on versus off): SRAM hold within 58 nV, alone
    and with P5 on in both arms, so no spurious charge current; 17-device OP
    within 52 nV; open-loop opamp AC within 3.6e-4 of peak.

  Batched devices off versus on, TSMC5 small, one process per cell:

  | Cell (devices per checkpoint) | Forward calls | DirectNet wall | BSIM-AR wall | Max \|ΔV\| |
  |---|---:|---:|---:|---:|
  | `bias_tree_fanout_17t` OP (17) | 0.06× | 4.7× | 6.6× (35 → 5.3 s) | 52 nV |
  | SRAM write (4 + 2) | 0.33× | 2.2× | 2.4× | 0.10 µV |
  | NAND transient (2 + 2) | 0.50× | 1.7× | 1.7× | 0.16 µV |
  | Open-loop opamp AC (3–4) | 0.28–0.56× | 2.2× | 1.4× | — |
  | SRAM write, P2+P3+P5 in both arms | 0.42× | — | 1.9× (210 → 108 s) | 0.11 µV |

  - With P5 on, P4 leaves every lagged stamp in place (8,994 in both arms of
    the SRAM write).
  - DirectNet with P5 on gains little (SRAM hold 1.16×, write 0.98×, NAND
    1.3×): its forward pass is cheap, so batching overhead offsets most of
    the saving.
- **P5 device bypass (2026-12-08).** Transient only, and ignored while the
  NN limiter is on.
  - **Window.** The solver's own voltage tolerance, 15–70 µV here. The
    tangent-plane error stays inside P5's acceptance tolerance unless the
    conductance doubles within the window: the same heuristic as the drift
    bound, not a guarantee for an NN surface.
  - **Engagement, estimated first.** On the shipped path, 28% (ring) to 85%
    (SRAM hold) of DirectNet forwards fell inside the window.
  - **Outside a transient: byte-identical.** Raw `_eval`: 256 arrays, flag
    off and on. Flag off: 17 DirectNet catalog archives. Flag on: every DC,
    OP and AC archive is byte-identical; transients stay within 0.11 µV,
    and statuses and ERROR rows are unchanged.

  Bypass off versus on, TSMC5 small, one process per cell, same time grid
  in every pair:

  | Cell | DirectNet wall | BSIM-AR wall | Forward calls | Max \|ΔV\| |
  |---|---:|---:|---:|---:|
  | SRAM hold | 4.0× | **11×** (667 → 60 s) | 0.09–0.14× | 36 nV |
  | SRAM read, write (DirectNet: both states) | 3.8–4.4× | write 4.9× | 0.13–0.20× | 0.10 µV |
  | Inverter | 2.3× | 4.0× | 0.27–0.35× | 70 nV |
  | NAND, NOR, unity buffer | 1.8–2.0× | 2.2–2.4× | 0.41–0.48× | 0.15 µV; NOR `v(pint)` 5.0 / 19 µV |
  | 5-stage ring | 1.3× | 1.5× (2,093 → 1,395 s) | 0.72× | 1.35 / 2.5 µV |

  - The same three DirectNet cells end in the same ERROR in both arms.
  - **With P5 in both arms.** BSIM-AR SRAM hold 793 → 60 s (13×), where P5
    alone is slower than stock; BSIM-AR inverter 1.7×. DirectNet gains only
    1.0–1.3×: its P5 prediction test passes, and the acceptance read
    evaluates the model at every step's candidate, so a hold leaves bypass
    nothing to skip.
  - **With P4 in both arms.** SRAM write 3.3× (BSIM-AR, 309 → 94 s) and
    2.3× (DirectNet); DirectNet NAND 1.6×, hold 1.4×.
- **Cost context.** In the V7.7.6 campaign BSIM-AR used 2,067 cell-hours and
  DirectNet 31 (67×), and single BSIM-AR cells took up to 57 h. The families
  finish nearly the same number of cells without a FAIL or ERROR row (803
  against 799 of 920); that count measures completed characterization, not
  accuracy.

### P3 — promote the AR KV cache (perturbing)

The cache exists (V7.0.4), gives 1.45–1.73× per BSIM-AR evaluation, and is
covered by `tests/perf/verify_ar_cache.py`. It has never had the full re-gate
its opt-in status requires.

- **Recommendation:** run P2 and P3 together as one re-gate arm. Combined,
  they make a BSIM-AR evaluation about 2.5× cheaper in DC and 3.2–3.7× in
  transient, so the arm itself costs roughly a third of a default arm. The
  V7.8.0 `fast` arm runs them with every other knob; P3 is inert on the
  encoder–decoder.

### P6 — model-level changes (new checkpoints and a campaign)

- **Fewer AR steps.** A three-step charge chain with a parallel current tail
  (the former `ar3` recipe, removed in V7.8.1; the last tree with it is
  `efdda92`) halves the sequential encoder passes, so expect about 1.6–2×.
  Its accuracy at full scale was never measured.
- **Instance-constant prefix.** Order the tokens as geometry, technology,
  voltage, so the first two have K/V that is constant per instance and
  cacheable across all Newton iterations. This is exact in real arithmetic
  but needs retraining.
- **Use, or distill into, DirectNet where the V7.7.6 tables show no
  BSIM-AR advantage.** BSIM-AR costs 25–100× per evaluation, so the largest
  saving is not running it where DirectNet already matches it. Which gates
  those are is an accuracy question for the qualification reports, not settled
  here. A distilled non-autoregressive student is the research version of
  the same idea.

### Not proposed

- **Forward-mode AD at batch 1.** Measured 2–3× slower than reverse mode for
  both families.
- **TF32, bf16 and `torch.compile` for DirectNet.** V7.0 measured all three
  slower.
- **The replica-batch gradient trick.** V7.0 rejected it.
- **More than one thread.** Thread count is gate policy (V7.0 "I5"), not an
  infrastructure change.
- **TorchScript or ONNX Runtime for batch-1 inference.** Unmeasured. It could
  cut DirectNet dispatcher overhead, where the value-only forward is about
  90% overhead.
