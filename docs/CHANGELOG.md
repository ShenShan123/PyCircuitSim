# PyCircuitSim changelog

The compact release and decision ledger. Commands live in
[README.md](../README.md), implementation contracts in
[AGENTS.md](../AGENTS.md), scoreboards in [docs/accuracy/](accuracy/).
Detailed chronology and superseded prose remain in Git history.

## Reading historical scores

- V7.3 added the deliberate TSMC6 repeat to headlines: strict circuits /16 →
  /20, device AC /8 → /10, op-amp AC /4 → /5.
- AnalogGym denominators changed as decks were measured, quarantined or
  pruned. Compare totals only over an identical basket.
- Generated reports, not this ledger, own detailed score tables.
- V7.7.8 cut simple-v2 from 30 to 23 cases (1,200 → 920 cells for 40
  checkpoint groups). The clean pool and the simple-v1 `/20` are unchanged.

## V7.8 — encoder–decoder BSIM-AR option

### V7.8.0 — encoder–decoder merge and full re-run

2026-12-08. No checkpoint promoted; published scores remain V7.7.6 until the
re-run completes. The [plan](plans/2026-12-08-v780-encoder-decoder-regate.md)
owns the status and evidence.

- **Merged** `experiment/encoder-decoder-transformer` (`18e44d1`): an opt-in
  LEVEL=76 encoder–decoder (`--transformer-architecture encoder-decoder`),
  parameter-matched to the decoder-only model within 1%. The configuration
  sidecar selects it; bundles without the field load as decoder-only. The
  [2026-10-10 comparison](accuracy/2026-10-10-encoder-decoder-transformer.md)
  rejected it, and the default stays decoder-only.
- **Neutral.** Raw `_eval` arrays are bit-identical to `18e44d1` for both
  architectures and to `b23d892` for the V7.7.2 bundles.
- **Speed knobs.** The device-level rows of the P2, P4, P5 and bypass gates
  pass on encoder–decoder bundles. The P3 AR cache never runs on an
  encoder–decoder model, and a collected test pins that.
- **BSIM-AR flags-off catalog** (closes the V7.7.9 item). On TSMC5 small,
  against V7.7.8, all 16 BSIM-AR archives are byte-identical and all 21
  gate rows are equal, in the six cases the DirectNet check covered.
- **Scope.** All three families at all four sizes. XL decoder-only is
  evaluated from its V7.7.2 bundles, not retrained. XL encoder–decoder was
  deferred, then re-added once retraining stopped (user, 2026-12-09).
- **No DirectNet or decoder-only retraining** (user, 2026-12-09). Retrained
  small bundles reproduced V7.7.2: weights and normalization bit-identical
  for 10/10 DirectNet and 8/10 decoder-only. The V7.7.2 bundles are
  scored as a distinct evaluation arm at `c617d9c`; only the
  encoder–decoder is trained.
- **Bundles tracked in Git (user, 2026-12-16).**
  [`released_checkpoints/`](../released_checkpoints/README.md) holds the 80
  V7.7.2 `r2` bundles and the encoder–decoder bundles completed so far
  (29 of 36). Every file matches its completion marker's SHA-256, and each
  directory has `SHA256SUMS`. Every other dataset and checkpoint stays
  ignored.
- **Surfaced, not fixed.** `test_geometry_audit_checks_the_full_terminal_training_grid`
  fails whenever `BSIMAR_DATA_DIR` is set, before and after the merge.
- **Purge run (2026-12-09).** This closes the V7.7.9 "Purge, pending" item.
  The approved "everything stale" list was deleted, including files the
  gitignored `paper/` draft cites (user, 2026-12-08). Docs that cite these
  paths now point at deleted evidence.
  - Deleted `results/`: `nn_accuracy_20261001`, `nn_accuracy_20261003`,
    `nn_accuracy_20261003_next`, `nn_accuracy_next_cycle`,
    `nn_accuracy_retry_20261005` (C seed checkpoints included),
    `nn_accuracy_kcl_{diagnostic,closure,split}`, `nn_accuracy_source_basis`,
    `amplifier_gds_20261204`, `ac_triage_20261204`, the three
    `plan_review_*`, `research_review_20261004`,
    `research_pipeline_kcl_20261004`, `merge_backup_20261205` and
    `v778_work/tmp`.
  - Deleted from `encoder_decoder_20261010`: the frozen worktree, bundles
    and logs. Kept: `tools/`, `STATUS.md`, the four verdict JSONs and the
    twelve `data.json` reports.
  - Removed the `PyCircuitSim-retry` worktree. Its branch is merged and stays.
  - Deleted the branches `codex/directnet-full-regate-20260827`,
    `codex/v764-eval` and `codex/v764-terminal-l`, each first tagged
    `archive/codex-*`. Also deleted the merged `release/v7.7.1` and
    `release/v7.7.2`, which remain on origin.
  - Kept, because the approved list does not name them: `recipe_bench` and
    the empty `v771_r2_training`.
- **Full-state trainer resume** (2026-12-11, `8bf8d88`, merged at `4f4c67f`).
  - After every epoch, the trainer atomically writes `{prefix}_resume.pt`:
    model, fused AdamW, cosine schedule, EMA, selection counters, the exact
    `_best.pt`/`_norm.npz` bytes and every RNG.
  - `--resume` continues the run and must select the byte-identical
    checkpoint. It refuses a changed commit, seed, dataset, split or
    argument.
  - SWA, epoch snapshots, the worst-group loss and DataLoader runs offer no
    resume point. A recreated DataLoader draws an extra CPU seed.
  - Large and XL encoder–decoder jobs use it, because two server shutdowns
    cost about 160 trainer-hours.
  - The collected CPU test passes. The CUDA gates run after the next reboot.
- **Project moved to `/data3`** (2026-12-11). Eval manifests record resolved
  paths, so `results/v771_r2_checkpoints` and the OSDI `build/` directory stay
  real at their old `/data2` paths until the campaign ends. The plan has the
  details.

## V7.7 — full-terminal-only NN stack

### V7.7.9 — faster NN inference and stale-artifact purge

2026-12-06. No checkpoint promoted. Published scores remain V7.7.6. No
re-gate was run, and every default except P1 is unchanged. The
[speed plan](plans/2026-12-05-nn-inference-speed.md#outcome-v779) owns the
measurements.

- **P1, enabled.** `_FullTerminalNNBase._eval` denormalizes values and
  Jacobians as float64 vectors, in the former operation order, and builds
  the input tensor without a copy.
  - Byte-identical to V7.7.8 on 256 raw `_eval` arrays and on 12 catalog
    traces covering both families.
  - DirectNet small DC eval about 1.15×. The closure and the autograd
    wrapper keep the rest of the glue.
- **P2, opt-in** (`PYCIRCUITSIM_NN_BATCHED_VJP=1`). One `is_grads_batched`
  backward pass replaces 3 or 6 sequential ones.
  - Values stay byte-identical. The Jacobian moves by at most 2.9e-5 of its
    largest entry.
  - Transient eval 1.7–2.1×.
  - It is not Newton-path-only, as the plan assumed: AC reads the Jacobian,
    and open-loop `opamp_rejection` AC moved by up to 0.45% (BSIM-AR).
  - Gate: `tests/perf/verify_batched_vjp.py`.
- **P5, opt-in** (`PYCIRCUITSIM_NN_LAGGED_JACOBIAN=1`). Lagged Jacobian, a
  transient-only knob that is ignored while the NN limiter is on.
  - **Mechanism.** The commit evaluates NN devices value-only. The next
    step's first Newton iteration reuses each device's last Jacobian.
  - **Acceptance.** The iteration is accepted only when that
    linearization predicts the device's currents and charge companion at
    the candidate solution. The tolerance is the current a
    voltage-test-sized perturbation drives.
  - **Drift bound (post-commit review).** 7231291 let a chain of accepted
    lagged steps reuse one Jacobian indefinitely, while the acceptance
    tolerance scales with that stale companion. A lagged Jacobian is now
    refused once any source-relative input has drifted more than
    `ln 2·kT/q` from the bias it was computed at. In every cell also run
    without the bound, counts and traces are unchanged.
  - **Measured** (TSMC5 small, every cell run):
    - DirectNet, 10 transients: 1.7–3.9×.
    - BSIM-AR: inverter 2.8×; NAND, NOR, SRAM write and unity buffer
      1.5–1.8×.
    - **BSIM-AR SRAM hold: 0.87×, slower.** Its output jitter makes the
      prediction test fail in quiescent steps. 7231291 reported only the
      BSIM-AR inverter.
    - Worst trace deviation: NOR `v(pint)`, 8.5 µV (DirectNet) and 27 µV
      (BSIM-AR). The batched VJP alone moves that node by 6.8 and 26 µV, so
      this is Newton-path noise on a node held by two off devices. Every
      other node stays within 0.23 µV.
    - P2+P3+P5 together took the BSIM-AR inverter cell from 473 to 72 s.
  - Gate: `tests/perf/verify_lagged_jacobian.py`.
- **P4, opt-in** (`PYCIRCUITSIM_NN_BATCHED_DEVICES=1`). Devices that share
  a checkpoint are evaluated together; ignored while the NN limiter is on.
  - **Mechanism.** Before each stamping pass, at the transient commit and
    at the P5 acceptance check, the solver passes every NN device's bias to
    `prefetch_batched`. One forward and one backward pass per network fill
    each device's evaluation cache, so stamping is unchanged. Cache hits,
    P5 lagged stamps, support failures and single-member groups stay on the
    batch-1 path.
  - **Flags off:** byte-identical (256 `_eval` arrays, 22 catalog traces).
  - **Values move, unlike P2.** Batch rows are up to 2.5× (RMS) further from
    a float64 evaluation than batch-1 rows. A batched value also depends on
    which devices share the batch, so a device that already caches values
    at its bias keeps them; with P5 this keeps stamped charges equal to the
    committed ones.
  - **Measured** (TSMC5 small): forward calls 0.06–0.56×. BSIM-AR 17-device
    OP 6.6×, SRAM write 2.4×, NAND 1.7×, opamp AC 1.4×; with P2+P3+P5 on in
    both arms, SRAM write 1.9×. Node voltages within 0.16 µV; DirectNet
    opamp AC within 3.6e-4 of peak.
  - Gate: `tests/perf/verify_batched_devices.py` (22/22).
  - The user had kept P4 out of the first V7.7.9 scope ("P5 only"); it was
    added when asked to continue the plan.
- **P5 device bypass, opt-in** (`PYCIRCUITSIM_NN_DEVICE_BYPASS=1`,
  2026-12-08). P5's second technique, added when asked again to continue
  the plan. Transient only; ignored while the NN limiter is on.
  - **Mechanism.** SPICE device bypass against the device's last full
    forward evaluation (the anchor). Inside the voltage window
    (`RELTOL·max + VNTOL` on every source-relative input) and SPICE's
    current test, the device answers with the anchor's tangent plane, with
    no forward pass. Stamped, that answer is the companion linearized about
    the anchor.
  - **Scope.** `TransientSolver.solve` grants it for one march, commit
    included, and withdraws it on exit or failure, dropping every bypass
    answer. Bypass answers never move the anchor, never replace cached
    values and never answer the P5 acceptance read. The pseudo-transient
    DC fallback does not grant it.
  - **Outside a transient: byte-identical.** 256 `_eval` arrays, flag off
    and on; 17 DirectNet catalog archives with the flag off. With the flag
    on, every DC, OP and AC archive is unchanged.
  - **Measured** (TSMC5 small, off versus on):
    - BSIM-AR: SRAM hold 11× (667 → 60 s), SRAM write 4.9×, inverter
      4.0×, NAND, NOR and unity buffer 2.2–2.4×, ring 1.5×.
    - DirectNet: SRAM 3.8–4.4×, inverter 2.3×, NAND, NOR and unity buffer
      1.8–2.0×, ring 1.3×.
    - Forward calls fall to 0.09–0.72×. Every node stays within 0.15 µV
      except the ring output (1.35 and 2.5 µV, full-swing) and NOR
      `v(pint)` (5.0 and 19 µV), which the batched VJP alone moves
      further.
    - With P5 in both arms, the BSIM-AR SRAM hold that P5 alone slowed
      runs 13× faster (793 → 60 s). DirectNet gains only 1.0–1.3×: its
      P5 acceptance read evaluates the model every step.
  - Gate: `tests/perf/verify_device_bypass.py` (19/19).
- **Dead end.** An ABSTOL-only prediction test for P5 rejected 36% of checks
  in quiescent steps, and DirectNet kept 3.7× more backward passes. The
  tolerance has to scale with the stamped companion conductance.
- **Contracts.**
  - The P2, P4 and P5 knobs are in the latch-basin march, run through the
    shipped `_eval` (`TanhSurfaceDevice`), plus P4 with P5 together. The
    P4 arm asserts that a two-row batch really ran.
  - Device bypass is in the latch march alone, with P5, with P4 and with
    both, and each bypass arm asserts that bypass really answered. A
    collected test holds the march-wide grant, its withdrawal on failure,
    and its absence from the DC fallback.
  - The four new gates are in the campaign inventory, and the P4 and
    bypass knobs are in the manifest.
  - Campaign manifests now record `PYCIRCUITSIM_NN_AR_CACHE`. They did not
    before, so an AR-cache arm would have shared the scored digest.
  - **Correction.** 7231291 added the batched-VJP knob to the manifest but
    not the lagged-Jacobian knob, so a P5 arm would have shared the scored
    digest. Both are recorded now, and a collected test fails when the
    runtime reads a `PYCIRCUITSIM_*` knob that is neither recorded nor
    declared inert.
- **Not done.**
  - The P2+P3 (and P4, P5) re-gate arm against a same-commit control is
    deferred (user).
  - P6 needs new checkpoints and belongs to the next training cycle.
- **Purge, pending.** The user approved deleting the stale experiment
  artifacts ("everything stale"), but the deletion did not run; 7231291
  described it as done. Open before it runs:
  - the paper draft's claim audits cite raw files under
    `nn_accuracy_20261001`, `nn_accuracy_next_cycle` and
    `nn_accuracy_kcl_closure`;
  - `experiment/encoder-decoder-transformer` and three local `codex/*`
    branches are unmerged and have no `archive/*` tag yet;
  - the recorded list added `recipe_bench` and the empty
    `v771_r2_training`, which the approved option did not name.

  The README pilot commands already use placeholder paths.

### V7.7.8 — trimmed evaluation inventory and tutorial scripts

2026-12-05. No checkpoint promoted; published scores remain V7.7.6.

- **Seven simple-v2 cases deleted.** The catalog drops from 34 to 27 cases:
  `ring_osc_supply`, `switchcap_multicycle`, `inverter_chain`,
  `transmission_gate_hold`, `bias_tree_fanout_{3t,5t,9t}`. A full evaluation
  is now 35 jobs per model/size/technology instead of 42 at OMP=1.
- **Evidence** (V7.7.6 `off` arm, 40 groups per case):
  - None of the seven produced a FAIL or ERROR row.
  - Together they cost 584 of 2,097 cell-hours (28%), including the longest
    cell (57 h, BSIM-AR XL `ring_osc_supply`).
  - `ring_osc_supply`'s period error was within 0.41 pp of `ring_osc` in
    every group.
  - The 3T/5T/9T bias-node errors equal 17T's within 1.3 µV.
  - The `transmission_gate_hold` trace is flat (NRMSE about 1e-13 %).
  - `inverter_chain` NRMSE spans at most 0.24 pp across the eight models of
    any one technology.
- **Coverage given up:**
  - the dynamic supply current of a free-running ring (only
    `ring_osc_supply` reported it);
  - ten-cycle switched-capacitor drift (V7.7.6 median 0.70 mV, maximum
    8.0 mV);
  - FO4 chain delay;
  - transmission-gate hold droop and feedthrough;
  - the fanout device-count ladder.
- **`beta_multiplier` kept** despite 12.8% of cell-hours. 76 of its 120
  rows were ERROR, and deleting it would lose two failure classes seen
  nowhere else: DirectNet large TSMC16 nonconvergence, and BSIM-AR medium
  TSMC7 support rejection.
- **Cleanup that went with the cases.**
  - Five templates and four orphaned metric profiles (`inverter_chain`,
    `hold_droop`, `switchcap_multicycle`, `ring_supply`) were removed with
    their oracles.
  - The frozen simple-v2 renders changed by deletions only.
  - `campaign_case_matrix.py` keeps the removed suites' tiers. Its re-render
    of the V7.7.6 pools is byte-identical to `v776-case-matrix-off.md`.
- **Tutorial scripts.** The README is now a stage-by-stage tutorial built on
  four root scripts: `simulate_reference.py`, `generate_data.py`,
  `train_models.py` and `evaluate_models.py`.
  - Stages 2–4 are thin front ends to `main.py` with a reduced option set and
    a shared `results/tutorial` default.
  - Stage 1 calls the new public harness entry
    `run_reference_analysis`, the reference half of every circuit gate. A
    collected test pins its decks to the frozen render hashes.
  - On TSMC5, stage 1 ran 73/73 analyses in 29 s.
- **Surfaced, not fixed.**
  - The scored `opamp` gate rounds its bias and sweep voltages to 1 mV on
    TSMC5/6/7; the catalog renders them at full precision. Both are frozen
    by hash, so changing either changes a published deck.
  - The preserved V7.7.2 bundles (data source `6be8334`) fail the
    identical-source check at HEAD; they failed it before this release too.
    `evaluate_models.py` and `main.py evaluate` therefore cannot score them.
    The README documents the distinct-runtime-arm dispatcher command instead.
  - Planners that read the catalog now count 23 simple-v2 cases; for
    example, `v772_evaluate.py --plan` reports 920 simple-v2 jobs. Resume a
    closed campaign only from its frozen worktree.
- **[Inference-speed proposal](plans/2026-12-05-nn-inference-speed.md).**
  Measured per-eval costs and ranked levers; nothing implemented.

### V7.7.7 accuracy cycle (2026-10-01 to 2026-12-05) — no promotion

Accuracy experiments on the V7.7.7 release, most as matched screens against a
same-commit control C (DirectNet medium, TSMC5/12 × NMOS/PMOS). No arm was
promoted; the release stays V7.7.7. Arm table: [plan](plans/2026-10-01-nn-accuracy-improvement.md#what-has-been-tried).

- **Band gds loss G (2026-12-05), rejected at calibration.** A bounded
  relative gds loss on saturated band rows (0.05–10 µA/fin, all geometries),
  mapped through the label current. Calibrated as paired 40-epoch DN-medium
  fine-tunes on seed 42.
  - Every λ (0.001–0.3) brings band gds error to 0.3–3.1 % median and 1–17 %
    p90; the control is at 4.8–13.2 % and 22–63 %. Every λ also fails the
    registered value guards, because band Id/gm error grows with λ.
  - λ = 0.001 missed on TSMC12 PMOS only (gm 1.506×, limit 1.5×). The user
    approved the low-λ extension after the registered grid failed; no third
    round.
  - Dead end: λ search on gds alone. A successor needs explicit band Id/gm
    terms.
  - Kept: `prepare_current_jacobian_data.py --modelcard-binding
    parent-currents` and `scripts/replay_amplifier_ac.py` (forced-OP replay
    of eight amplifier AC cells). Purged: the G loss, band selection,
    `--checkpoint-rule` and `--require-init-normalization`; `a4ba509` is the
    last commit holding them.
  [Calibration](accuracy/2026-12-05-band-gds-calibration.md).

- **Amplifier AC attribution (2026-12-04), diagnostic.** No simulator or
  interface defect was found.
  - The PyCircuitSim LEVEL=72 control matches NGSPICE to ≤ 0.017% on 94/95
    AC rows.
  - NN Jacobians match their own finite differences. Stored labels equal the
    runtime reference.
  - Open-loop AC misses come from NN saturation-gds error at 0.2–4 µA, which
    leaves 0.03–1 mV of uncancelled pair offset.
  - One recipe's 4-seed envelope spans 0.08–11.86 dB.
  - float64 inference is not a fix: it flips convergence both ways.
  - Same-recipe seeds lose 3–33 pilot rows against each other. The user
    approved a seed-distribution acceptance rule for the amplifier plan.
  - New diagnostic: `scripts/screen_amplifier_band.py`.
  [Report](accuracy/2026-12-04-amplifier-ac-attribution.md),
  [plan](plans/2026-12-04-amplifier-ac-accuracy.md).

- **Encoder–decoder Transformer (2026-10-10 to 11-04), rejected.** 40
  parameter-matched encoder–decoder BSIM-AR candidates against 40
  decoder-only controls, all four scales, 920 cells per arm on frozen
  `18e44d1`. The control wins 71% of paired rows (median NRMSE 0.48% vs
  0.90%) and every scale × technology cell except large TSMC16. The candidate
  converges more rows only at the small scale. BSIM-AR stays decoder-only;
  the code remains on `experiment/encoder-decoder-transformer`. The
  [report](accuracy/2026-10-10-encoder-decoder-transformer.md) owns the
  measurements.

- **Both-family retry (2026-10-05 to 10-13), closed.** Every arm on
  DirectNet-Full and BSIM-AR-Full was rejected; E1/E1b/E4 on BSIM-AR were
  withdrawn for cost. The K2 claim of matched GPU random draws is withdrawn
  (its CPU-only RNG fork still reset CUDA). Only **W_bounded** returns to
  `main`, opt-in and BSIM-AR only: it was the closest arm (vs C 2 lost / 25
  gained; vs preserved 10 lost / 7 gained, no new qualification failure).
  Unbounded W is not kept. Archived arm code: tag `archive/accuracy-retry-20261005`.
  The [retry report](accuracy/2026-10-05-rejected-proposal-retry.md) owns the
  measurements. Defaults are unchanged.

- **Plan review round 2.** [Diagnostics](accuracy/2026-10-01-nn-plan-review-round2.md)
  retracted the claim that smaller current-normalization scales fix the
  drain-origin region (dead band, wrong conductance); found reference-bin
  drift, low-current quantization, holdout reassignment, and source-current
  errors hidden by exact KCL.
- **Infrastructure.** Derivative sidecars validated against a 200-quantum DC
  resolution mask plus full AC checks; native NGSPICE value calibration;
  frozen splits; experimental objectives reject non-finite gradients.
- **O** (signed drain-origin data): TSMC12 Miller gain error 4.64 → 0.112 dB,
  but 15 converged rows lost; rejected.
- **N** (`--id-asinh-scale` on O data): 130/130 pilot rows, convergence
  360/366, but five baseline solves lost and a negative-gds point; rejected.
- **R** (cosine horizon, large): fixes pilot TSMC5 Miller; adds a high-NFIN DC
  failure, lost convergences, negative slopes; rejected. **S** (snapshot
  selection) picks R's weights; no gain.
  [O/N/R/S](accuracy/2026-10-03-v777-model-experiments.md).
- **W** (worst-group loss), **B** (within-bin NFIN coverage): fail frozen
  guards 4/4; B's 648-point origin screen passed without overriding them.
  [Report](accuracy/2026-10-03-next-cycle-model-experiments.md).
- **J** (physical current-Jacobian loss): 3 non-finite errors, 1 canceled;
  predicted currents overflowed when squared. `hypot` replays the captured
  steps but still overflows 3/4 (E6).
  [Capture](accuracy/2026-10-03-next-cycle-model-experiments.md#j-capture-follow-up-2026-10-04).
- **SB** (learn `i_s`, derive `i_d`): KCL-derived source amplifies head error
  over 1e6 in up to 83,037 hot rows per bundle (derived drain ≤ 9.4e5). Hot
  source p99 at 0.3–10% of control and off-current falls, but drain gds p95
  1.2–2.4×, 382–668 new negative gds. Rejected 4/4.
  [Report](accuracy/2026-10-04-source-basis-screen.md).
- **K** (four learned currents, KCL projection weighted `σ_k²(s_k²+I_k²)`):
  raw drain gds at hot |Vds| ≤ 5 mV p99 73–625 mS vs C 4–17 mS. Rejected 4/4.
  [Report](accuracy/2026-10-04-kcl-closure-screen.md).
- **K-diag** (TSMC5 NMOS, seeds 42/7): masking the source loss restores C's
  slope (gds p99 8.3/12.0 vs 12 mS; active 2,154/515 mS). Learning `i_s`
  through the shared trunk causes K's failure.
  [Diagnostic](accuracy/2026-10-04-kcl-closure-screen.md#follow-up-diagnostic-source-task-interference-2026-10-04).
- **K2** (`--current-basis kcl_split`: `i_s` from a separate 128-wide MLP fed a
  detached tech embedding; commit `4388793`): rejected 4/4. Primary met 4/4
  (cold/nominal off-current median 0.53–1.20 → 0.11–0.70 decades); drain
  slope restored (pooled gds ≈ C; TSMC5 NMOS hot-region p99 9.8 vs C 12.1 mS).
  But 33–36/36 derivative groups, 329–452 new negative gds and value tails at
  every temperature breach, the worst often charges trained with C's
  objective: single-seed 1.02× guards may be at retraining-noise level. +26%
  parameters, ~2× CPU Jacobian; C retrains reproduced bit-for-bit.
  [Report](accuracy/2026-10-04-kcl-closure-screen.md#k2-separate-source-network-2026-10-05).
- **E1–E7 re-try** (16/16 controls bit-for-bit): no survivor. E1/E1b
  id-Sobolev `ERROR` 3/4; E2 subthreshold and E3 µA-band losses cut
  cold/nominal off-current error to 0.09–0.55 decades; E4 charge-Sobolev
  cuts ∂q/∂V error 3–5×; E5 normalization anchoring (near-null) fails as
  hard; E6 overflows 3/4; E7 LDS reweighting rejected. Losses mapping labels through the
  predicted current run away (captured inner 773).
  [Report](accuracy/2026-10-04-earlier-family-retry.md).
- **Trained-temperature restriction.** LEVEL=75/76 raise at any temperature
  but 248.15, 300.15 and 398.15 K; the 300–398 K gate-current onset was never
  trained. Scored rows unchanged.
- **Decisions.** BSIM-AR replication uses `medium`; hot (+125 °C) work is
  deferred ([decisions](plans/2026-10-01-nn-accuracy-improvement.md#decisions-2026-10-04)).
- **Purge.** All rejected-arm code removed; `4388793` is the last commit with
  it.
  - Removed: J/W/B losses, data modules and preparation scripts;
    `--current-basis source|kcl|kcl_split` (incl. KCL projection and split
    model); `--mask-target-loss`; E1–E7 ports (normalized-id Sobolev, charge
    Jacobian, LDS modes); `--normalization-from`/`--steps-per-epoch`; the S
    snapshot selector.
  - Screens merged into `scripts/screen_matched_candidate.py`: regression
    vetoes only, `--allow-differ seed` for seed-spread calibration. W's
    absolute 0.5-decade off-current target was dropped: it rejects an
    unchanged control.
  - Kept: derivative-label sidecars (`scripts/prepare_current_jacobian_data.py`),
    the 648-point origin screen, `--id-asinh-scale`, O-data preparation,
    cosine horizon, epoch snapshots, frozen splits, the temperature
    restriction. Default paths equal `5257b08` plus that restriction.
  - 1,263 tests pass, none skipped.

### V7.7.7 — geometry-correct reference modelcards

- Reference helpers bake each device's actual NFIN; card caches and filenames
  key on fin counts. Rewriting geometry after default-bin selection was
  invalid; NFIN=3 was wrong in the off region too.
- Inverter supply energy is signed integration on each engine's native grid
  ([methodology](accuracy/methodology.md#inverter-supply-energy-v777)); old
  values are not comparable.
- [Phase 1 report](accuracy/2026-10-03-v777-phase1-attribution.md): bin audit,
  failure ledger, re-baselines, temperature screen, demand census.
  [Model experiments](accuracy/2026-10-03-v777-model-experiments.md): 24
  bundles, seven pilot passes (92 jobs / 366 rows each). V7.7.6 remains the
  published campaign.
- DC logging no longer re-evaluates models at an unlimited Newton trial. A
  never-switching SRAM write sweep is a candidate `ERROR`; pilots were rerun.
- Opt-in experiment tools: drain-origin data with frozen splits, raw targets
  and row identities; `--id-asinh-scale`; cosine horizon; averaged snapshots
  (weights unchanged). 1,187 tests, none skipped.

### 2026-10-01 — V7.7.6 report promotion and evidence purge

- Clean reports render from the V7.7.6 scored arm (`ff4234b`, manifest
  `297868d0`). Strict simple-v1 by size: DirectNet 18, 20, 20, 20/20; BSIM-AR
  19, 17, 20, 20/20 (medium counts the TSMC12 Miller cell, failing only at 4
  threads, as `ERROR`).
- Removed 14 superseded reports; they remain at `bde2c11`, and links point
  there. The simple-v2 contract moved to `methodology.md` §2.
- Local purge: `results/` 37 → 13 GB, twelve campaign worktrees, the 15 GB
  regate directory. Kept `v771_r2_checkpoints`/`v771_r2_data` (280 artifacts,
  10 datasets) and the V7.7.6 worktree. 1,175 tests.

### 2026-09-30 — V7.7.6 evaluation

80 V7.7.2-trained bundles, all 1,840 nominal cells at `ff4234b`, limiter off
(scored) and on ([report](accuracy/v776-evaluation.md); matrices
[off](accuracy/v776-case-matrix-off.md), [on](accuracy/v776-case-matrix-on.md)).

- Off: 1,602 PASS, 238 FAIL; on: 1,638 PASS, 202 FAIL; no `infra`. NGSPICE
  converged in all 7,232 rows per arm.
- 7,214 of 7,232 rows match V7.7.5 on every scored field. The capacitor fix
  corrects four published values: three DirectNet small `diffpair_active_load`
  rows (2.1–4.6% → 0.01–0.04% NRMSE) and round 3's BSIM-AR medium TSMC16
  `nn_subckt` AC row (an `ERROR`, not 43%).
- The limiter converts 71 of 128 support rejections (36 cells FAIL → PASS); 56
  become non-convergence. Changed BSIM-AR cells run a median 3.2× longer.
  Default stays off.
- BSIM-AR costs 67× DirectNet in cell-hours (2,067 vs 31).
- KCL re-stamp of every scored DC sweep: no point off a fixed point.

### V7.7.6 — capacitor-state fix and opt-in NN limiting

Released 2026-09-25.

- **Fix.** `_pseudo_transient_dc` restores every capacitor's companion and
  integration state; leaked `_g_eq`/`_i_eq` turned capacitors into 2C/dt
  conductances in later DC solves (regression: 0.067 V vs 0.4 V).
- **Opt-in limiter** (`PYCIRCUITSIM_NN_NR_LIMIT=1`): out-of-box evaluations
  run at the nearest in-box bias and mark the iteration limited;
  `_check_support` still rejects out-of-box answers. Bit-identical when idle;
  passes the latch-basin contract. Motivation: 440 reference-only runs showed
  65 of round 2's 100 support rejections were Newton trial states
  ([plan](plans/2026-09-21-v776-nn-voltage-limiting.md)).
- Manifests record set numerics knobs (`runtime_knobs`).
- Harness merge `b688412` (the branch both rounds ran on): DC endpoints,
  signed canary currents, subthreshold windows, AC phase, integrity corners,
  CMRR/PSRR and SRAM attribution. Pre-merge scores do not transfer.
- Cleanup: removed `_DirectNetFullBase`; `.gitignore` covers bundles and
  tensors anywhere. Tests 1,101 → 1,171.

### 2026-09-25 — V7.7.5 checkpoint round 3 and round-report verification

[Round 3](https://github.com/ShenShan123/PyCircuitSim/blob/bde2c11/docs/accuracy/v775-round3.md):
seven remaining suites, 280 cells at `b24bfca`, 237 PASS, 43 FAIL.

- DirectNet-Full: device AC 38/40, Miller open-loop AC 4/20, inverter 398/400,
  canary 120/120. BSIM-AR-Full: 40/40, 13/20, 400/400, 120/120.
- Both families overestimate off-current in every scoreable subthreshold row
  (median about two decades); 25 of 80 rows are too flat to fit a swing.
- Found the `_pseudo_transient_dc` capacitor leak (BSIM-AR medium TSMC16
  `nn_subckt`: 8–11 mV instead of 0.80 V); no other saved DC row affected.
  Fixed in V7.7.6.

Retractions from rounds 1–2:

- BSIM-AR medium ring averaged 269 min, not 85 (≈187×); "34–90×" does not
  hold. Round-2 per-cell median 39×, span 0.6–2,516×.
- Last five round-2 cells took 28–53 h and held the round open 33.6 h, not
  four days.
- Support diagnostic left six round-1 and 35 round-2 rejections unchecked.
- Inverter energy is 18–33% high on TSMC5/6/7, 2–12% low on TSMC12/16.
- LDO line-regulation and Miller gain errors have mixed sign.
- NAND/NOR start-up node errors span 0.52–1.92 V.
- BSIM-AR beats DirectNet on median NRMSE on two technologies, not three.
- Four BSIM-AR error labels were wrong.

### 2026-09-15 — V7.7.5 checkpoint targeted round 2

[Round 2](https://github.com/ShenShan123/PyCircuitSim/blob/bde2c11/docs/accuracy/v775-round2.md):
23 simple-v2 cases (920 cells) plus ring/Miller at OMP 2/4 (160 cells).

- Fixed both round-1 harness defects first; every error row is now
  candidate-attributed.
- 65 checked support rejections are Newton trial states, not missing data.
  NGSPICE's first `uic` step overshoots the rails (NOR2 `v(pint)` −1.165 V),
  causing 0.52–1.92 V errors that are not model error.
- DirectNet-Full: ring/Miller 40/40 at OMP 1/2/4. L1–L4 converge 24–25/25,
  83–87/90, 107–119/135, 35–44/45. TSMC5 inverter energy 25.8–27.1% high; LDO
  line regulation wrong-signed in 7 of 18 rows.
- BSIM-AR-Full: 1,032 of 1,180 rows converged; weaker at L3/L4
  (`beta_multiplier` 19/60). Median 39× DirectNet cost per cell.

### 2026-09-14 — V7.7.5 checkpoint quick round 1

[Round 1](https://github.com/ShenShan123/PyCircuitSim/blob/bde2c11/docs/accuracy/v775-quick-round1.md):
80 V7.7.2 bundles, 480 nominal OMP=1 cells; a continue/stop check, not a
qualification.

- DirectNet-Full: simple-v1 18, 20, 20, 20/20 by size (small misses: TSMC6/7
  switch-cap droop); device DC 128, 129, 127, 126/129; L4 OTA buffer 45/60.
- BSIM-AR-Full: device DC 128/129 small, 129/129 otherwise; simple-v1 19, 18,
  20, 20/20. Ring 35×/187× and switch-cap 37×/93× DirectNet cost.
- Two harness defects (CMRR row → `infra`; SRAM mislabels candidate failures)
  were recounted as candidate `ERROR`s.

### 2026-09-12 — V7.7.2 model evaluation scheduled

A 19,266-job audited arm over every gate, corner and parametric dimension
([schedule](plans/2026-09-12-v772-model-evaluation.md)). Each stop was
repaired with tests; weights, equations and thresholds unchanged.

- Arm 1 (20 jobs): terminal AC omitted `phase_maxerr_deg`.
- Arm 2 (171 jobs): a subthreshold window kept 0.216 of 4.246 decades; the
  reference fallback now applies below four points or 0.5 decades. 12 hot
  references peaking at zero gate bias become diagnostic `ERROR`s.
- Arm 3 (1,310 jobs): DC endpoints dropped by roundoff (160 vs 161 points).
  The canary double-negated PMOS current (~200% MRE). AR-cache Jacobian
  deviation 2.31e-4 vs 1e-4; cache-off stays scored.
- Arm 4 (3,398 jobs): hierarchy summary discarded AC phase.
- Arm 5 stopped at 3,429 jobs; the schedule closed there.

### V7.7.5 — repository cleanup

Maintenance release; no training or accuracy promotion.

- Removed uncalled code (DC last-solution accessor, scalar normalizer
  derivative API, recipe-delta builder, `OsdiModel.set_param()`, and others)
  and the `pybind11` requirement. No numerical path changed.
- Removed LEVEL=73/74 reports and completed plans
  (`git show 64ecd33:<path>`).
- Retractions stay binding: pre-`gds`-fix AC/opamp scores and OMP flip
  rankings are invalid; removed-family rankings do not qualify current
  models; TSMC6 repeats TSMC7. The V7.4 capacity decline traces to unsampled
  intra-bin geometry, not capacity or exposure bias.
- Cross-linked READMEs; fixed the terminal `id` API and sign docs. 1,101 tests.

### V7.7.3 — root NN workflow and corrected-solver arm

- `main.py` exposes `simulate`, `data`, `train`, `evaluate` and `flow`, with
  isolated artifact roots, GPU selection, dry-run preview and protected
  outputs. Every backend option is reachable. No new model.
- Planned a separately provenanced arm scoring the corrected runtime on V7.7.2
  checkpoints ([plan](plans/2026-09-06-v773-corrected-solver-arm.md)).

### V7.7.2 — complete four-terminal model refresh (training complete 2026-09-11)

- Ten datasets, 80 S/M/L/XL bundles
  ([schedule](plans/2026-09-05-v772-full-retraining.md)), absorbing completed
  V7.7.1 jobs; reuse requires identical numerical source. Training closed
  2026-09-11; evaluation never completed, so V7.7.2 is a trained inventory,
  not a scored campaign.
- [Harness audit](https://github.com/ShenShan123/PyCircuitSim/blob/bde2c11/docs/accuracy/v772-harness-audit.md):
  the geometry guard had measured 463/463 on the wrong grid; added solver,
  metric-oracle, AC-phase and render-freeze contracts; `--tech "TSMC5,"` used
  to exit 0; AGENTS.md dropped ±5 V/±10 V clamps no code implemented.
- Fixed BE capacitor-current history, stop-time clipping and variable-step
  BDF-2 coefficients. Added witnesses for no AC GMIN, opt-in LTE and per-tech
  variant codes. 838 tests.

### V7.7.1 — regeneration and retraining (superseded by V7.7.2)

[Schedule](plans/2026-09-04-v771-full-retraining.md). Findings:

- `_subvt_off_points()` read `id` instead of `i_d` (`KeyError` crash).
- CUDA FASTEST_FIRST ordering mapped device 0 to a busy RTX; allocation now
  uses GPU UUIDs (`v771_r2_*` roots).
- Unidentifiable subthreshold slopes are candidate `ERROR`s, not crashes.
- Pilot +125 C NMOS miss (19.47% NRMSE) is the learned surface; PyCMG vs
  NGSPICE 0.0164%.

### V7.7.0 — retire reduced compact-model families (2026-09-04)

- LEVEL=75 is the default NN family, LEVEL=76 the autoregressive alternative;
  LEVEL=73/74 are rejected, not remapped.
- Removed the reduced runtime and `gm/gds/gmb` stamp; every MOSFET supplies
  full 4x4 stamps. One data contract: `i_d,i_g,i_b,qd,qg,qb`.
- Evidence unchanged: LEVEL=75 20/20 simple circuits, 115/129 device DC, 2/5
  Miller AC.
- `nn_gate.py` resolved both families regardless of selection (~40× cost,
  unpinned scoring); it now honors `PYCIRCUITSIM_NN_FORCE_LEVEL`.

## V7.6 — full-terminal families and closure

### V7.6.10 — metric oracles, hierarchy breadth, and stale-test purge (2026-09-04)

[Audit](https://github.com/ShenShan123/PyCircuitSim/blob/bde2c11/docs/accuracy/v7610-harness-audit.md);
no threshold or denominator change.

- All 80 analysis layouts across 47 metric profiles get identity and mutation
  checks. Found and fixed PMOS self-biased-cascode compliance measured with
  the NMOS sweep orientation.
- The NN flat/nested buffer gate runs DC, transient and AC (TSMC12 LEVEL=73
  differences 0 V, 0 V, 1.06e-22 V).
- Added a PMOS-only generated-cascode-bias topology; LEVEL=73 stays an
  explicit nonconvergence.
- Merged the duplicated full-terminal contract modules. 567 tests; 600/600
  clean jobs.

### V7.6.9 — harness coverage audit: untested features and engine agreement (2026-09-04)

[Audit](https://github.com/ShenShan123/PyCircuitSim/blob/bde2c11/docs/accuracy/v769-harness-audit.md);
no threshold or denominator change.

- Three simulator-free gate suites were never collected by pytest; now they
  are. `Inductor`, `TransientSolver(integration_method=)`, `set_temperature`,
  transient branch currents and current-source sign regained hermetic tests.
  256 → 357 tests.
- `Parser._parse_value` read `m` as mega and rejected `meg`/`mil`/unit text:
  `1m` was 1 MOhm to the candidate and 1 mOhm to NGSPICE on an identical
  deck. Now matches a table measured on NGSPICE 45.2; `_eval_expr` had the
  same bug. No result moved.
- The parser warns on dropped `PHYSICAL_DIRECTIVES`. `cshunt`/`rshunt` are not
  applied (AnalogGym translator removed in V7.6.6).
- Terminal currents and transcapacitance accept the 14-corner matrix;
  `cascode_ac` scores both polarities. Ten gates that ignored argv now reject
  unknown flags.
- Regression caught only by simulator-backed gates: reordering
  `UNIT_SUFFIXES` broke `verify_subckt` (11/11 → 7/8); fixed.

### V7.6.8 — fail-closed circuit evidence and missing-model coverage (2026-09-03)

- Froze SHA-256 hashes of all 40 simple-v1 decks; the `/20` score is
  unchanged.
- Partial or unconverged solves can no longer be characterized diagnostics.
  Rows record family, checkpoint pins, campaign digest, threads and error
  origin; physical parity covers values, waveforms, temperature, `.ic`,
  analysis cards, VT, L and NFIN. LEVEL=72 PyCircuitSim is an opt-in third
  control.
- Catalog repairs re-tiered several cases and merged `mos_ratio_reference`
  into `diode_load`. Corners gained VT, N/P length and high-NFIN cases.
- New diagnostics: four-terminal KCL sweeps, 4x4 transcapacitance, inverter
  leakage/delay/energy, both SRAM states, L4 closed-loop AC/PSRR, active-load
  pair, 3/5/9/17-device fanout ladder, 12-MOS cold start, flat/nested NN
  subcircuits. Diagnostics, not a new score.
- Withdrawn as solver-owned or reference-invalid: active-load DC sweep, fanout
  transient, wide 12-MOS DC transfer.
- **AC gate correction.** Device and opamp AC now use one physical bias
  located by LEVEL=72, not each model's own peak. Historical device-AC `/10`
  and opamp-AC `/5` used per-engine bias and are not comparable. A TSMC12
  LEVEL=75 smoke passed both polarities with an 8.91 dB opamp gain miss.
- Hierarchy fixtures stay in `circuit_templates/subcircuits/` as flattening
  oracles. DEC/OCT sweeps now match NGSPICE point placement.
- [Audit](https://github.com/ShenShan123/PyCircuitSim/blob/bde2c11/docs/accuracy/v768-template-harness-audit.md).

### V7.6.7 — evaluation coverage: device integrity, self-bias, and feedback (2026-09-02)

Motivation: DirectNet-Full L75 `large` scored 20/20 simple-v1, 10/10 device AC
and 100/100 inverter configurations while solving 0/248 AnalogGym decks
([plan](plans/2026-09-02-v767-evaluation-coverage.md)). All additions are
diagnostics; simple-v1 is unchanged.

- Renamed `examples/` to `circuit_templates/` with tiers L0–L4 plus
  `subcircuits/`; `template_deck()` enforces one tier per topology.
- Added device integrity (`gds`, `Ioff`, swing, `Ron`, `gm/gds/gmb` by one
  stencil, `id = -i(Vds)` for both engines); CMRR/PSRR, mirror range, SRAM
  write margin, switch-cap accumulation, ring supply current.
- Held-out self-bias (`diode_load`, `beta_multiplier`, `self_biased_cascode`)
  and feedback (`unity_gain_buffer`, `ota_5t_buffer`, `ldo_regulator`) cases.
  Every L4 case runs one transient without `uic`. The above-ten-device claim
  was retracted in V7.6.8.
- Unconverged rows stay `ERROR` with a non-scoring diagnostic payload; signals
  with no reference range are excluded from aggregates.
- On served DirectNet L73 `large`, a diode-connected NMOS fed through a
  resistor fails convergence while the ideal-current-source version converges
  ([report](https://github.com/ShenShan123/PyCircuitSim/blob/bde2c11/docs/accuracy/device-and-feedback-coverage-v767.md)).

### V7.6.6 — clean repository and full-terminal requalification (2026-09-02)

- Retired the AnalogGym corpus as an executable gate; history stays here.
- Replaced 48 example decks with 29 `.spice.tmpl` sources rendering both
  candidate and reference decks. Removed `verify_complex_*` aliases.
- Moved test artifacts to `results/tests/`; a catalog guard keeps them out of
  source directories.
- Provenance: untracked files count as dirty; manifests require a clean
  worktree; bundles carry checksum-bound dataset identity.
- Versioned the existing matrix as `simple-v1` (/20 unchanged) and added 12
  held-out `simple-v2` topology pairs in a separate pool that does not enter
  qualification totals.

### Post-V7.6.4 — LEVEL=76 simple-circuit recovery (2026-09-01)

- The parser applies global `.temp` to LEVEL=72–76 regardless of card order;
  `-25 C` stays inside the 248.15 K support edge. On TSMC5 LEVEL=76 large DC
  this lifted the unchanged checkpoint from 22/26 to 25/26; NMOS `+125 C`
  remains a model failure at 21.86% NRMSE.
- Added value-only subthreshold loss for `i_d`, opt-in training-overlay
  splits (caught 12,789 hot-NMOS rows landing entirely in validation) and
  opt-in LEVEL=76 autoregressive fine-tuning.
- Fresh TSMC5 S/M/L/XL: 26/26 DC at all tiers; inverter 20, 20, 20, 19/20;
  strict non-opamp complex 3, 2, 3, 2 of three; Miller opamp an error at every
  tier. Selected Small, Large, XL rollout and Medium teacher bundles
  ([report](https://github.com/ShenShan123/PyCircuitSim/blob/bde2c11/docs/accuracy/BSIM-AR-L76-simple-circuits.md)).
- Rejected polarity hybrids (Medium switch-cap droop 1.598 mV vs 0.650 mV
  allowance), support-aware stamping and a physical line search.

### Post-V7.6.3 — V7.6.4 closure loop and cleanup (2026-08-29 to 2026-08-31)

- Terminal-upper-edge data removed the dominant length-support error.
  Support-aware limiting, matched-row appends and exact OSDI current-J
  fine-tuning still left the TSMC5 basket at 0/15 or lost the Song basin.
- A bounded 15-cycle basin-entry study (normalization anchoring, Hermite
  training, pass-current correction, unrolled loss, 0.1 V cap, cold
  residual/step distillation, C2 local adapters) failed every predeclared
  gate. The best quadratic arm reached 1.022918× held-out NMOS MAE against
  the 1.02× limit; cold-loss residual/step ratios were 1.29005/0.931470 vs
  0.50/0.50. Production LDO stayed 0/28; LEVEL=75 stayed 0/248.
- Removed experiment-only code and rejected payloads
  ([closure plan](plans/2026-08-29-v764-complex-circuit-closure-loop.md)).

### V7.6.3 — targeted LEVEL=75 recovery (2026-08-29)

- Added rail endpoints, pass-device guards and a LEVEL=75 0.1 V Newton-step
  cap. Large: inverter 91/100 → 100/100, op-amp AC 0/5 → 3/5, strict circuits
  5/20 → 20/20; device DC 114/129, CS AC 10/10.
- Four tiers: strict 16, 20, 20, 19/20 (warm-started development evidence).
  All 0/248 on AnalogGym (184 rows needed absent lengths, 18 excluded NFIN=1).
- Rejected a device-boundary limiter, an old PMOS warm start (device DC
  58/129), normalization-only widening and an incomplete detector
  ([report](https://github.com/ShenShan123/PyCircuitSim/blob/bde2c11/docs/accuracy/DirectNet-L75-v763-targeted.md)).

### V7.6.2 — clean DirectNet-Full qualification (2026-08-28)

- Fixed the PMOS scalar-current comparison sign; added checksum-bound
  dataset-to-checkpoint provenance.
- 40 clean bundles, one 240-job pass: strict 8, 5, 5, 7/20 small → XL.
  AnalogGym large 0/248 (41/326 metric cells agree).
- LEVEL=75 rejected for promotion; LEVEL=73 large stayed served
  ([report](accuracy/DirectNet-L75-clean.md)).

### V7.6.1 — full-terminal BSIM-AR and campaign integrity (2026-08-27)

- Added experimental LEVEL=76 `bsimar-full` with six terminal surfaces and
  analytical closure.
- Initial DirectNet-Full pass: 0, 2, 0, 1/20. AnalogGym corrected from 0/218
  to 0/248 (missing metrics are failures).

### V7.6.0 — attributed boundaries and LEVEL=75 introduction (2026-08-27)

- Fixed NN instance multipliers: TSMC5 LDO max error 12.3250 V → 0.306632 V,
  still 0/3.
- Exact reduced OSDI failed a hot Fan sweep at 12/15 (817.3 V max error),
  showing a full-terminal interface was required.
- Introduced experimental LEVEL=75 `directnet-full` with full 4x4 Jacobians
  ([report](https://github.com/ShenShan123/PyCircuitSim/blob/bde2c11/docs/accuracy/DirectNet-L75-V760-recovery.md)).

## V7.5 — AnalogGym migration and evidence repair

### V7.5.17 — audited clean matrix and PFN retirement (2026-08-26)

- Retired PFN/TabPFN and its old LEVEL=75 path.
- Coverage audit made convergence, signed current, temperature, body bias,
  reverse VDS, joint corners and 339/339 geometry binding.
- 480-job clean pass: strict DirectNet 5/7/9/10 and BSIM-AR 9/9/12/11 of 20;
  device and op-amp AC 0/10 and 0/5 (NN operating points unconverged).
- The 6–14 h BSIM-AR XL AC tail was repeated failed DC, not a hang; the AR
  prefix cache stayed default-off.

### V7.5.13–V7.5.16 — layout, retraining, and honest gates (2026-08-19 to 2026-08-25)

- Moved PDKs to `PDKs/`; separated the BSIM-CMG evaluator from the NN stack.
- Ten retrained DirectNet large bundles largely passed focused gates except
  Miller op-amp and corrected device AC. LEVEL=73 AnalogGym 0/248 with 35.41%
  MRE, -42.66 R², 73.22% NRMSE, 12.696 V max error over 80,299 samples.
- Retracted a 10/10 device-AC claim (all DC linearization states unconverged)
  and a 54,045-sample aggregate that omitted later segments.
- Repaired log races, checkpoint-root selection and report completeness;
  corrected residual probes and high-gain AC bias refinement. Drivers fail
  before dispatch on a missing interpreter.

### V7.5.8–V7.5.12 — measured corpus and transient closure (2026-08-13 to 2026-08-18)

- Reduced the corpus from 375 to 255 rows, preserving verdicts; measured
  runtime cut 47% (the 55% estimate was retracted).
- Fixed nodeset clamp/release, PULSE breakpoint coalescing, cshunt/rshunt on
  flattened nodes and transient sampling.
- LEVEL=72 basket 242/248: AC 139/139, source DC 30/30, temperature DC 45/45,
  transient 28/34; seven invalid decks NOT_COMPARABLE.
- Retracted Leung/Peng instability claims (mismatched transient resolution).
- Dead ends: global stride 1 cost 15× and worsened charge-pump agreement;
  control-mode cshunt removal did not undo parse-time shunts; lowered decks
  could not rebuild the absent source tree.

### V7.5.0–V7.5.7 — migration foundations (2026-08-10 to 2026-08-13)

- Imported the AnalogGym corpus with shared analysis, provenance and campaign
  infrastructure.
- Fixed full-terminal LEVEL=72 stamps, source-relative OSDI evaluation,
  GMIN/limiting, transient history/retries, PULSE handling and parser parity.
- Rejected local equation substitutes, partial capacitance rows, unmatched AC
  GMIN, output-only interpolation, indiscriminate BDF-2 and presentation-only
  timestep changes: none solved the same problem as NGSPICE.

## V7.4 — clean rebuild and repository consolidation

- Vendored PyCMG and pruned stale plans, results and scripts.
- Rebuilt 40 DirectNet and 40 BSIM-AR clean checkpoints. DirectNet large
  served at 14/20; XL 15/20 at 2.3× cost. BSIM-AR declined 18→17→15→13
  small → XL.
- CPU/GPU binding gates matched 12/16; CUDA stayed opt-in. The rebuild did
  not reproduce V7.3 recipe peaks.

## V7.3 — normalized evidence

- Reports regenerate from one committed, complete campaign; clean controls
  are separate from recipe addenda.
- Historical recipe peaks (DirectNet 19/20, BSIM-AR 20/20) are not clean or
  production verdicts.

## V7.2–V7.0 — performance and corrected accuracy

- Added topology-versioned caches, batched/fused NN tails, AR caching, CUDA
  selection, thread control and DC/OP charge-Jacobian avoidance.
- Bit-identical optimizations shipped; floating-point-perturbing ones stayed
  opt-in. Rejected TF32, torch.compile and bfloat16 DirectNet inference.
- Restored TSMC6 as an independent repeat; retracted comparisons mixing pre-
  and post-gds-fix code.

## V6 — foundational milestones

### V6.12–V6.13 — hierarchy and silent-green audit

- Added subcircuit flattening and flat-vs-hierarchical gates.
- Fixed 22 validation/parser/solver/model issues; replaced abs(gds) with a
  sign-preserving floor and re-gated every checkpoint.

### V6.8–V6.11 — model families and TSMC6

- Reintroduced BSIM-AR LEVEL=74 with resolver/force-level support.
- Trained TSMC6 as the deliberate TSMC7 repeat.
- PFN/TabPFN LEVEL=75 stayed research-only on cost/accuracy; retired V7.5.17.

### V6.6–V6.7 — recipe and universal studies

- Curriculum and universal DirectNet studies peaked at 14/16–15/16; universal
  models stayed explicit-pin only.

### V6.4–V6.5 — production baseline, AC, and circuit training

- Per-technology DirectNet and the 14/16 baseline, including 8/8 hard-IC SRAM
  and the lifted-source canary.
- Added AC analysis and NN AC gates; fixed a switch-cap clock bug and retracted
  the affected model diagnosis.
- Differentiable DC training produced the first 16/16, a recipe peak rather
  than a clean production result.

## Earlier history

Before V6 the project grew from a pure-Python simulator through BSIM-CMG/PyCMG
integration, SPICE parsing, DC/transient solvers, initial NN compact models and
the first NGSPICE harnesses. Use Git history for that chronology.
