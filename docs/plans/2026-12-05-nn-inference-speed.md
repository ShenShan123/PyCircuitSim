# Faster NN compact-model inference

Status: **P1, P2, P4 and P5 implemented in V7.7.9 (2026-12-06); P5's
device bypass added 2026-12-08.** P1 ships enabled; P2–P5 are opt-in. A
post-commit review added a P5 drift bound, fixed the manifest and completed
the BSIM-AR P5 measurements. The re-gate arm is deferred (user,
2026-12-06); P6 belongs to the next training cycle.
No accuracy claim. Under the AGENTS.md performance rules, any lever that changes float32 summation order
is **perturbing**: it ships disabled and is enabled only after a full
accuracy re-gate. A bit-identical lever may ship after its focused gates
pass.

## Outcome (V7.7.9)

Evidence is in `results/v779_work/` (not in Git). Timings come from the
same loaded host (load average about 290 on 152 cores), so ratios are more
reliable than absolute times.

| Lever | Knob | Default | Gate | Measured |
|---|---|---|---|---|
| P1 glue | — | on | 256/256 `_eval` arrays and 12 catalog traces byte-identical to V7.7.8 | DirectNet small DC eval about 1.15× |
| P2 batched VJP | `PYCIRCUITSIM_NN_BATCHED_VJP=1` | off | `verify_batched_vjp.py` 18/18; latch march | transient eval 1.7–2.1×, DC 1.1–1.5×, both families |
| P3 AR cache | `PYCIRCUITSIM_NN_AR_CACHE=1` | off | `verify_ar_cache.py` 10/10 | unchanged |
| P5 lagged Jacobian | `PYCIRCUITSIM_NN_LAGGED_JACOBIAN=1` | off | `verify_lagged_jacobian.py` 11/11; latch march | see below |
| P4 batched devices | `PYCIRCUITSIM_NN_BATCHED_DEVICES=1` | off | `verify_batched_devices.py` 22/22; latch march, alone and with P5 | see below |
| P5 device bypass | `PYCIRCUITSIM_NN_DEVICE_BYPASS=1` | off | `verify_device_bypass.py` 19/19; latch march, alone, with P5, with P4 and with both | see below |

- **P1.** Byte-identical evidence:
  - the `_eval` arrays cover both families, NMOS and PMOS, DC and transient
    modes, m = 2, a lifted source and both normalization modes;
  - the traces are `inverter_energy`, `opamp_rejection` and
    `unity_gain_buffer` (DirectNet only) on TSMC5 small: 7 DirectNet and
    5 BSIM-AR analyses, with identical metrics and ERROR rows.

  The gain is below the 1.3× estimated above. Most of the remaining glue
  is the autograd Python wrapper and the KCL closure. Rewriting the closure
  bit-identically would mean matching NumPy's reduction order, so it was
  left as it is.
- **P2.** Values stay byte-identical. The Jacobian moves by at most
  2.9e-5 of each matrix's largest entry; the shipped sequential float32
  path itself departs from a float64 evaluation by up to 4e-5.
  - **Correction to the risk statement above:** AC analysis reads the
    Jacobian directly, so P2 changes AC results at a fixed operating
    point, not only the Newton path.
  - On TSMC5 small, open-loop `opamp_rejection` AC traces moved by up to
    0.45% (BSIM-AR) and 0.025% (DirectNet). This is the same order as the
    AR cache alone (0.44%).
  - The re-gate must therefore score AC rows as numeric changes.
- **P5.** Only the transient uses it, and never together with the NN
  limiter.
  - **Mechanism.** The commit runs one grad-enabled forward, value-only, so
    its values are byte-identical to the stamp path. The next step's first
    iteration stamps those values with the device's last computed Jacobian.
  - **Why a new acceptance test.** The existing residual gate cannot see the
    Jacobian.
  - **The test.** A lagged iteration is accepted only when each device's
    stamped linearization predicts its terminal currents and charge
    companion at the candidate solution. The tolerance is
    `|G + coeff·C|·(VNTOL + RELTOL·|V|) + ABSTOL`, the current that a
    voltage-test-sized perturbation drives.
  - **Why that tolerance.** A fixed ABSTOL-only test failed 36% of checks
    in quiescent steps. On the DirectNet inverter it kept 16,788 backward
    passes; the voltage-equivalent form keeps 4,524.
  - **Drift bound (post-commit review).** As committed in 7231291, the last
    Jacobian carried no bias. A chain of accepted lagged steps could reuse
    it indefinitely, and the test above scales its tolerance by that same
    stale companion. A lagged Jacobian is now refused once any
    source-relative input has drifted more than `ln 2·kT/q` (17.9 mV at
    300 K) from the bias it was computed at. For an ideal subthreshold
    device this keeps the stamped conductance within 2× of the true one per
    drifting input, about 4× if Vgs and Vds drift together; that is a
    device-physics heuristic, not a guarantee for an NN surface. In every
    cell also run without the bound (all DirectNet cells; BSIM-AR inverter,
    NAND, NOR, SRAM hold and the P2+P3 pair), counts and traces are
    identical, so the bound did not engage there.

  Lagged off versus on, TSMC5 small, one process per cell
  (`results/v779_work/p5fix/`, with the bound; `lag/` holds the unbounded
  runs):

  | Cells | Wall | Full evaluations | Max \|ΔV\| |
  |---|---:|---:|---:|
  | DirectNet: 10 transients (inverter, NAND/NOR, six SRAM modes, unity buffer) | 1.7–3.9× | 0.02–0.48× | 8.5 µV (NOR `v(pint)`); others ≤ 0.1 µV |
  | BSIM-AR: inverter | 2.8× | 0.21× | 27 nV |
  | BSIM-AR: NAND, NOR, SRAM write, unity buffer | 1.8×, 1.7×, 1.5×, 1.8× | 0.40–0.49× | 27 µV (NOR `v(pint)`); others ≤ 0.23 µV |
  | BSIM-AR: SRAM hold (state 0) | **0.87×, slower** | 0.86× | 53 nV |
  | BSIM-AR, P2+P3 in both arms: inverter, NAND | 2.0×, 1.6× | 0.26×, 0.40× | 0.15 µV |

  - Every pair ran on the same time grid.
  - Three DirectNet cells (`ota_5t_buffer`, `multistage_buffer_12t`,
    `ldo_regulator`) end in the same ERROR in both arms.
  - **NOR `v(pint)`.** The node is held only by two off PMOS devices. The
    batched VJP (P2) alone, which changes nothing but Jacobian rounding,
    moves it by 6.8 µV (DirectNet) and 26 µV (BSIM-AR). Any change of
    Newton path moves this node by that much, inside the solver's 70 µV
    voltage tolerance there. The 27 µV exceeds the gate's 10 µV `VTOL`,
    which NOR does not use.
  - **BSIM-AR quiescent cells do not pay.** BSIM-AR outputs jitter by
    about 2,000 float32 ulps between nearby biases, so in a hold the
    prediction test often fails on model noise. Each failure then pays for
    a value forward and a full evaluation. A noise-floor term in the
    tolerance would loosen an acceptance test to buy speed, and only the
    deferred re-gate could validate it, so none was added.
  - **Combined.** P2+P3 take the BSIM-AR inverter cell from 473 to 144 s,
    and P5 then takes it to 72 s (unbounded runs, same host). That is 6.6×
    in total; the plan's P2+P3 estimate was about 3×.
- **P4.** Off by default, and ignored while the NN limiter is on.
  - **Mechanism.** Before each DC and transient stamping pass, at the
    transient commit and at the P5 acceptance check, the solver passes
    every NN device's bias to `prefetch_batched`. Devices that share a
    network run one forward pass and one set of backward passes. Each row
    fills its own device's evaluation cache, so the stamps are unchanged.
    The solver owns when to batch, the model owns the grouping, and
    neither assembles the other's part.
  - **Left on the batch-1 path:** cache hits (including P5 lagged stamps),
    support failures, non-finite rows and single-member groups. A circuit
    with one device per checkpoint, such as the inverter, is unchanged.
  - **Flags off:** byte-identical to HEAD on 256 `_eval` arrays, 17
    DirectNet and 5 BSIM-AR catalog traces and every gate metric
    (`results/v779_work/p4/`, `p4decks/`).
  - **Values move, unlike P2.** Over 16 rows per bundle and mode, batch rows
    are up to 2.5× (RMS) further from a float64 evaluation than batch-1 rows
    (DirectNet small currents: 1.3e-5 against 5.8e-6). The batch-1 path
    itself departs by up to 4.5e-3 RMS on DirectNet xl currents.
  - **Batch composition.** A batched value also depends on which devices
    share the batch. With P5, a device refreshed in a smaller batch at its
    committed bias would otherwise stamp charges that differ from the
    committed ones in float32. A device that already caches values at its
    bias therefore keeps them and takes only the Jacobian from the batch.
  - **Gate** (DirectNet small, on versus off): SRAM hold within 58 nV,
    alone and with P5 on in both arms, so no spurious charge current;
    17-device OP within 52 nV; open-loop opamp AC within 3.6e-4 of peak.

  Batched devices off versus on, TSMC5 small, one process per cell
  (`results/v779_work/p4meas/`):

  | Cell (devices per checkpoint) | Forward calls | DirectNet wall | BSIM-AR wall | Max \|ΔV\| |
  |---|---:|---:|---:|---:|
  | `bias_tree_fanout_17t` OP (17) | 0.06× | 4.7× | 6.6× (35 → 5.3 s) | 52 nV |
  | SRAM write (4 + 2) | 0.33× | 2.2× | 2.4× | 0.10 µV |
  | NAND transient (2 + 2) | 0.50× | 1.7× | 1.7× | 0.16 µV |
  | Open-loop opamp AC (3–4) | 0.28–0.56× | 2.2× | 1.4× | — |
  | SRAM write, P2+P3+P5 in both arms | 0.42× | — | 1.9× (210 → 108 s) | 0.11 µV |

  - With P5 on, P4 leaves every lagged stamp in place (8,994 in both
    arms of the SRAM write).
  - DirectNet with P5 on gains little (SRAM hold 1.16×, write 0.98×, NAND
    1.3×): its forward pass is cheap, so batching overhead offsets most of
    the saving.
- **P5 device bypass (2026-12-08).** P5's second technique, added when
  asked to continue the plan. Off by default, transient only, and ignored
  while the NN limiter is on.
  - **Mechanism.** SPICE device bypass. Take the device's last full forward
    evaluation as the anchor. If every source-relative input lies within
    `RELTOL·max(|x|,|x0|) + VNTOL` of the anchor's, and every predicted
    current change `G0·ΔV` within `RELTOL·max(|i|) + ABSTOL` (SPICE's
    current test), the device answers with the anchor's tangent plane
    `(i0 + G0·ΔV, G0, q0 + C0·ΔV, C0)` and runs no forward pass.
  - **No acceptance test.** Stamped at the new bias, that answer is the
    companion linearized about the anchor. The window is the solver's own
    voltage tolerance (15–70 µV here). The linearization error therefore
    stays inside P5's acceptance tolerance unless the conductance doubles
    within the window: the same device-physics heuristic as the drift
    bound, not a guarantee for an NN surface.
  - **Rules.**
    - The permission covers one march, Newton stamps and commit alike.
      `TransientSolver.solve` withdraws it on exit, failure included, and
      that drops every bypass answer from the caches.
    - The window is measured from the anchor, and only a real full
      evaluation moves the anchor.
    - Values already cached at a bias are never replaced, so the charge a
      step commits is the one the next step first stamps there. A retry
      after a failed attempt that moved the anchor restamps that bias
      afresh; the two differ only as much as at any window edge, where a
      tangent plane hands over to the model.
    - The P5 acceptance read always reaches the network.
    - The support check still runs.
    - The pseudo-transient DC fallback does not grant bypass.
  - **Engagement estimated first.** On the shipped path, 28% (ring) to
    85% (SRAM hold) of DirectNet forwards fell inside the window
    (`count_window.py`).
  - **Outside a transient: byte-identical.**
    - Raw `_eval`: 256 arrays, flag off and on.
    - Flag off: 17 DirectNet catalog archives.
    - Flag on: every DC, OP and AC archive is byte-identical. Transients
      stay within 0.11 µV, and statuses and ERROR rows are unchanged
      (`decks/`).

  Bypass off versus on, TSMC5 small, one process per cell, same time grid
  in every pair (`results/v779_work/bypass/meas/`):

  | Cell | DirectNet wall | BSIM-AR wall | Forward calls | Max \|ΔV\| |
  |---|---:|---:|---:|---:|
  | SRAM hold | 4.0× | **11×** (667 → 60 s) | 0.09–0.14× | 36 nV |
  | SRAM read, write (DirectNet: both states) | 3.8–4.4× | write 4.9× | 0.13–0.20× | 0.10 µV |
  | Inverter | 2.3× | 4.0× | 0.27–0.35× | 70 nV |
  | NAND, NOR, unity buffer | 1.8–2.0× | 2.2–2.4× | 0.41–0.48× | 0.15 µV; NOR `v(pint)` 5.0 / 19 µV |
  | 5-stage ring | 1.3× | 1.5× (2,093 → 1,395 s) | 0.72× | 1.35 / 2.5 µV |

  - **NOR `v(pint)`** moves less than under the batched VJP alone (6.8 and
    26 µV), the same Newton-path noise on a node held by two off devices.
  - **Unchanged ERROR rows.** Three DirectNet cells (`ota_5t_buffer`,
    `multistage_buffer_12t`, `ldo_regulator`) end in the same ERROR in
    both arms.
  - **With P5 in both arms.**
    - BSIM-AR SRAM hold: 793 → 60 s (13×). P5 alone is slower than stock
      there; bypass recovers it.
    - BSIM-AR inverter: 1.7×.
    - DirectNet gains only 1.0–1.3×. Its P5 prediction test passes, and
      the acceptance read evaluates the model at every step's candidate,
      so a hold leaves bypass nothing to skip.
  - **With P4 in both arms.** SRAM write: 3.3× (BSIM-AR, 309 → 94 s),
    2.3× (DirectNet). DirectNet NAND 1.6×, hold 1.4×.
- **Manifest.** Campaign manifests did not record
  `PYCIRCUITSIM_NN_AR_CACHE`, so an AR-cache arm would have shared the
  scored digest. 7231291 recorded it and the batched VJP but missed
  `PYCIRCUITSIM_NN_LAGGED_JACOBIAN`; that knob is recorded now too. A
  collected test fails when the runtime reads a `PYCIRCUITSIM_*` knob that
  is neither recorded nor declared inert.

## Why

- **Cost.** In the V7.7.6 campaign BSIM-AR-Full used 2,067 cell-hours and
  DirectNet-Full used 31 (67×). Wall time is bounded by single BSIM-AR cells
  of up to 57 h. After the V7.7.8 trim, one BSIM-AR size still costs 23–124
  cell-hours per technology ([README](../../README.md#4-evaluate-the-models-on-the-same-test-circuits)).
- **What the cost buys.** The V7.7.6
  [qualification table](../accuracy/v776-evaluation.md#qualification-gates-off)
  shows the families close. BSIM-AR leads on Miller open-loop AC (1–4/5
  against 0–2/5 per size). DirectNet has lower device-level median NRMSE at
  small to large sizes. The families also finish nearly the same number of
  cells without a FAIL or ERROR row: 803 against 799 of 920. That count
  measures completed characterization, not accuracy.

## Where the time goes

**Setup.** TSMC5 NMOS bundles from `results/v771_r2_checkpoints`; CPU, one
OpenMP/MKL/Torch thread (the scored contract); torch 2.10. The host was
shared (load average 50–140), so absolute times are approximate and ratios
are more reliable. Scripts and raw JSON are in `results/v778_work/speed/`
(not in Git): `bench.py` (levers, `off.json` and `on.json`),
`bench_shipped.py` (shipped-path split) and `profile.sh` (real cells).

### Per evaluation

A shipped evaluation is one batch-1 forward pass. DC/OP then runs one
`torch.autograd.grad` per current, 3 in total; transient and AC run 6,
adding the charges. Each yields d/d(Vd, Vg, Vb). Medians are in
milliseconds.

The columns come from two scripts:
- `bench.py`: the eval totals and the value-only (`inference_mode`) forward.
- `bench_shipped.py`: the grad-enabled forward and the backward share. It
  times the forward pass and each `autograd.grad` inside the shipped
  `_eval`; instrumentation adds about 1%.



| Model | Params | DC eval | Transient eval | Forward with grad | Backward share (DC) | Value-only forward |
|---|---:|---:|---:|---:|---:|---:|
| DirectNet small | 56 k | 1.17 | 1.86 | 0.19 | 55% | 0.12 |
| DirectNet xl | 2.1 M | 2.73 | 4.63 | 0.67 | 65% | 0.48 |
| BSIM-AR small | 0.67 M | 44.6 | 67.4 | 12.0 | 68% | 7.1 |
| BSIM-AR medium | 1.9 M | 61.2 | 102 | 17.9 | 71% | 10.8 |
| BSIM-AR large | 5.0 M | 119 | 204 | 37.3 | 76% | 22.1 |
| BSIM-AR xl | 14.8 M | 281 | 475 | 85.9 | 72% | 70.3 |

Three things follow:

1. **The Jacobian costs more than the value.** Backward passes take 55–76%
   of a DC evaluation and up to 83% of a transient one. A value-only forward
   costs 10–25% of a DC evaluation.
2. **BSIM-AR is about 25× DirectNet at equal parameter count** (small,
   0.67 M, 44.6 ms; DirectNet large, 0.90 M, 1.85 ms). The six-step AR loop
   re-encodes the growing prefix and repeats the encoder six times. Every
   backward pass then traverses all six encoder passes.
3. **Python glue is 30% of a DirectNet DC evaluation** (0.37 of 1.22 ms):
   per-element denormalization and NumPy/PyTorch conversions. For BSIM-AR it
   is under 3%.

### Per real cell

`inverter_energy` on TSMC5 runs a 131-point DC VTC and a 2,000-step
transient (2 ps, `uic`) with one NMOS and one PMOS. Profiled with cProfile
under the scored contract:

| | DirectNet small | BSIM-AR small |
|---|---:|---:|
| Wall time | 19 s | 395 s |
| Time inside `_eval` | 59% | 97% |
| … of which autograd backward | 32% | 73% |
| `_eval` calls / network forwards | 24,836 / 5,628 | 24,810 / 5,620 |
| Transient forwards (2,000 steps × 2 devices) | 4,718 | 4,718 |

What the counts show:
- **Per-evaluation cost decides the BSIM-AR cell, not the number of
  evaluations.** Both families make the same solver calls. Solver Python
  overhead is visible only for DirectNet.
- **The voltage cache already removes 77% of `_eval` calls.**
- **Each accepted transient step costs one full evaluation per device.**
  The post-acceptance `get_charges` commit runs the forward pass and all six
  backward passes at the new solution. That cached Jacobian then serves the
  first Newton iteration of the next step. Only 718 further evaluations, 0.18
  per device-step, came from extra iterations.

## Measured levers

Each lever was prototyped outside the runtime on the same bundles. Deviations
are maximum absolute differences against the shipped algorithm, in normalized
output space.

| Lever | BSIM-AR small | BSIM-AR xl | DirectNet small | Values | Jacobian |
|---|---:|---:|---:|---|---|
| Shipped DC / transient eval | 44.6 / 67.4 ms | 281 / 475 ms | 1.17 / 1.86 ms | — | — |
| Batched VJP: 3 or 6 grads in one call (`is_grads_batched`) | 34.2 / 40.3 ms | 181 / 220 ms | 0.62 / 0.66 ms | bit-identical | ≤ 8e-7 |
| AR KV cache (`PYCIRCUITSIM_NN_AR_CACHE=1`), shipped path | 28.1 / 48.5 ms | 167 / 310 ms | n/a | ≤ 5.3e-6 (V7.0.4) | ≤ 1.6e-6 |
| AR cache + batched VJP (transient, 6 grads) | 21.1 ms (3.2×) | 131 ms (3.6×) | n/a | as cache | as cache |
| Batch 4 same-checkpoint devices, forward + 3 grads, per device | 15.6 ms | 102 ms | 0.20 ms | ≤ 7e-7 | ≤ 1.1e-6 |
| Batch 4 + AR cache, per device | 7.3 ms | 65 ms | n/a | as cache | as cache |
| Batch 16 + AR cache, per device | 2.6 ms | 26 ms | n/a | as cache | as cache |
| Value-only forward (`inference_mode`) | 7.1 ms | 70 ms | 0.12 ms | — | none |
| Forward-mode Jacobian (`torch.func` vmap over jvp) | 119 ms | 497 ms | 2.4 ms | ≤ 2e-7 | ≤ 1e-6 |

The batch-1 baseline for the batch rows is the normalized-space forward plus
3 grads: 43.4 ms for BSIM-AR small, 268 ms for xl, and 0.72 ms for DirectNet
small. On CPU, forward-mode AD for BSIM-AR runs only on the math attention
kernel; the flash kernel has no forward-AD rule.

Most catalog circuits have 1–5 devices per checkpoint, which is the batch
that matters. `bias_tree_fanout_17t` (17) and `multistage_buffer_12t` (7 + 5)
are the outliers. NMOS and PMOS use different checkpoints and batch
separately.

## Proposals, ranked

### P1 — remove DirectNet Python glue (bit-identical)

Precompute the per-column normalization constants and denormalize the six
values and 3×3/6×3 derivatives as NumPy vectors, in the same floating-point
operation order. Build the input tensor without a Python list round trip.
This is the V7.0.1 "I3" pattern applied to the full-terminal runtime.

- **Expected gain:** up to about 1.3× on DirectNet evaluations, if most of
  the 0.37 ms glue goes; negligible on BSIM-AR.
- **Gate:** DC, transient and AC CSVs sha256-identical to the current runtime
  on the inverter and opamp decks, plus the collected suite. No campaign.

### P2 — batched VJP for the Jacobian (perturbing, Jacobian only)

Replace the 3 or 6 sequential `autograd.grad` calls in
`_FullTerminalNNBase._eval` with one
`torch.autograd.grad(output, x, grad_outputs=eye, is_grads_batched=True)`.

- **Expected gain** (same-algorithm comparisons in normalized space):
  - BSIM-AR: 1.65–2.07× on transient/AC evaluations and 1.15–1.5× on DC.
  - DirectNet: 2.2–2.4× on transient and 1.4–1.5× on DC.
- **Risk.** Values stay bit-identical, so every converged operating point
  satisfies the same KCL residual. Only the Newton path can move, so the
  risk is basin selection and transient step acceptance, not accuracy at a
  fixed point.
- **Not the rejected replica-batch trick.** That trick replicated the
  forward input and took one backward pass. V7.0 rejected it as slower than
  the alternatives (1.53×) and not bit-identical. P2 leaves the forward pass
  untouched, so the values stay bit-identical.

### P3 — promote the AR KV cache (perturbing)

The cache exists (V7.0.4), gives 1.45–1.73× per BSIM-AR evaluation, and is
covered by `tests/perf/verify_ar_cache.py`. It has never had the full re-gate
its opt-in status requires.

- **Recommendation:** run P2 and P3 together as one re-gate arm. Combined,
  they make a BSIM-AR evaluation about 2.5× cheaper in DC and 3.2–3.7× in
  transient, so the arm itself costs roughly a third of a default arm.

### P4 — batch same-checkpoint devices per Newton iteration (perturbing)

Evaluate in two phases each iteration: collect every NN instance's limited
bias, run one forward pass and Jacobian per checkpoint group, then stamp.

- **Expected gain:** at batch 4, per-device cost falls 2.8× for BSIM-AR
  small, or 5.9× combined with the cache, and 3.6× for DirectNet small.
- **History:** V6.4 and V7.2 shipped batched evaluation for the retired
  LEVEL=73/74 families. It was not carried into the full-terminal runtime.
- **Engineering:** `_stamp_mosfet` in `solver.py` stamps one device at a
  time. The batch path must keep per-device limiting, retreat, the voltage
  cache and `_check_support`. Device models must stay free of matrix
  assembly, so the solver owns the grouping.

### P5 — fewer Jacobians per Newton solve (perturbing, solver)

A value-only forward costs 15% of a BSIM-AR DC evaluation. Two standard SPICE
techniques exploit this:

- **Chord / Jacobian reuse.** Within a time point, keep the last device
  Jacobian and re-evaluate only currents and charges.
- **Device bypass.** In transient, skip a device whose terminal voltages all
  moved less than a tolerance since its last evaluation, and reuse its
  companion model.

Both converge to the same residual but change the iteration path. Chord
iteration can declare convergence on a small step that a stale Jacobian
produced. It needs a KCL-residual acceptance test, the analogue of the
existing "a limited iteration is not converged" rule.

The profile points to the specific form. A transient step averages 1.18
evaluations per device, and its commit evaluation pays for six backward
passes to feed the next step's first Jacobian. With a **value-only commit
plus a lagged Jacobian** (reuse the last Newton Jacobian for the next step's
first iteration), most BSIM-AR steps would cost one forward pass and no
backward.

That forward must be the grad-enabled one, so its charges match the stamp
path bit for bit and the charge history stays consistent:
- it costs 12.0 ms for BSIM-AR small (5.9 ms with the AR cache) instead of
  67 ms;
- the `inference_mode` forward (7.1 ms) takes a different fused encoder path
  (V7.0.4 notes), so it is not interchangeable.

The upper bound on the transient part of this cell is therefore about 5.6×
without the cache. The extra iterations caused by the lagged Jacobian are
the unknown to measure first. Device bypass adds to this in ring and SRAM
transients, where most devices are idle at most steps.

### P6 — model-level changes (new checkpoints and a campaign)

- **Fewer AR steps.** The `ar3` recipe already trains a three-step charge
  chain with a parallel current tail, and the runtime accepts it. It halves
  the sequential encoder passes, so expect about 1.6–2×. Its accuracy at full
  scale is unmeasured.
- **Instance-constant prefix.** Order the tokens as geometry, technology,
  voltage, so the first two have K/V that is constant per instance and
  cacheable across all Newton iterations. This is exact in real arithmetic
  but needs retraining.
- **Use, or distill into, DirectNet where the V7.7.6 tables show no
  BSIM-AR advantage.** BSIM-AR costs 25–100× per evaluation, so the largest
  saving is not running it where DirectNet already matches it. Which gates
  those are is an accuracy question for the clean reports, not settled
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
  90% overhead, but P1 and P2 come first.

## Verification for any perturbing lever

1. Add the knob to the latch-basin march parametrization in
   `tests/test_solver_numerics_contracts.py`, so both stored states of the
   bistable cell must survive it.
2. Add a focused equivalence gate like `tests/perf/verify_ar_cache.py`:
   - bit-identical with the flag off;
   - within a declared tolerance with it on;
   - faster on the shipped configuration.
3. Run a full campaign arm on the V7.7.8 inventory against an unchanged
   control arm from the same commit, as V7.7.6 did for the limiter. Report:
   - convergence changes separately from numeric changes;
   - row-level flips in both directions;
   - the cell-hour saving.

## Suggested order

1. P1. **Done (V7.7.9).**
2. One P2 + P3 re-gate arm, against a control arm from the same commit.
   Code done; the campaign is **deferred**. A P5 arm can share the same
   control.
3. Prototype the value-only commit with a lagged Jacobian (P5). **Done
   (V7.7.9)**, opt-in. Measured above.
4. P4. **Done (V7.7.9)**, opt-in. Measured above; it joins the same
   re-gate arm.
5. P5's device bypass. **Done (V7.7.9, 2026-12-08)**, opt-in. Measured
   above; it joins the same re-gate arm.
6. P6 belongs to the next training cycle.

## Reproduction

```bash
cd results/v778_work/speed
./run_all.sh     # bench.py with the AR cache off and on -> off.json, on.json
./profile.sh     # cProfile of inverter_energy, DirectNet and BSIM-AR small
```

Both scripts pin CPU and one thread, and read `results/v771_r2_checkpoints`.

V7.7.9 gates and measurements are in `results/v779_work/gates/`:
- `capture_eval.py` and `compare_eval.py`: raw `_eval` tuples.
- `run_decks.sh` and `compare_archives.py`: catalog traces against the
  `baseline_src` worktree at V7.7.8.
- `bench_eval.py`: interleaved eval timing.
- `measure_lag.py`: P5 off/on marches.
- `measure_lag_root.py` and `measure_knob.py`: the same marches from a
  frozen worktree (`p5fix_src`, `p4snap`), toggling any knob; P5 with the
  drift bound in `p5fix/`, the P2 path-noise comparator in `p2path/`, P4 in
  `p4meas/`.
- `p4/scratch/f64_floor.py`: batch and batch-1 rows against a float64
  evaluation.

Device-bypass evidence is in `results/v779_work/bypass/`:
- `count_window.py`: in-window forwards on the shipped path.
- `measure_bypass.py`: off/on marches from the frozen `bypass_src`
  worktree, toggling any knob (`meas/`).
- `decks/` with `cmp_decks.py`: catalog archives and gate rows, flag off
  and on.
- `eval_off.npz`, `eval_on.npz`: raw `_eval` tuples, compared with
  `p4/eval_p4off.npz`.
