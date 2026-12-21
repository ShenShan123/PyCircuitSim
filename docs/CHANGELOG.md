# PyCircuitSim changelog

The compact release and decision ledger. Commands live in
[README.md](../README.md), implementation contracts in
[AGENTS.md](../AGENTS.md), scoreboards in [docs/accuracy/](accuracy/).
Detailed chronology and superseded prose remain in Git history. Plans and
reports removed on 2026-12-16 are at `47b8240`
(`git show 47b8240:docs/<path>`).

## Reading historical scores

- V7.3 added the deliberate TSMC6 repeat to headlines: strict circuits /16 →
  /20, device AC /8 → /10, op-amp AC /4 → /5.
- AnalogGym denominators changed as decks were measured, quarantined or
  pruned. Compare totals only over an identical basket.
- Generated reports, not this ledger, own detailed score tables.
- V7.7.8 cut topology diagnostics from 30 to 23 cases (1,200 → 920 cells for 40
  checkpoint groups). The gate inventory and the circuit qualification `/20` are unchanged.

## V7.8.2 — opt-in DirectNet ensemble

2026-12-20. The [ensemble comparison](accuracy/v782-ensemble.md) records
the four candidates, their convergence, and the circuit-specific tradeoffs.
The runtime keeps the 1:2:1 medium, large and XL model. The equal-weight
pairs and trio introduced failures on the cascode, diode-load or inverter
sweeps. The V7.8.0 qualification scores and single-model defaults stand.
[Build and use the ensemble](../README.md#directnet-ensemble) from the
existing released weights.

### Audit of V7.7.9 through V7.8.1

The audit covered 58 commits from the first V7.7.9 change `7231291`
through `7e08565` (base `2fdc5e1`), including the V7.8.0 merge, training
resume, V7.8.1 cleanup, technology restrictions and later report promotion.

- **V7.7.9.** All 80 focused checks passed across AR caching, batched VJP,
  batched devices, lagged Jacobians and device bypass. The archived
  convergence comparison reproduced 51 recoveries and 36 losses with the
  fast options enabled. All perturbing options remain off by default.
- **V7.8.0.** Verified collection and data hashes for all 54 archived
  collections, 2,652 jobs per arm. Both arms have 11,828 matching row
  identities. All reference solves converged. The four scored collections
  reproduced both family tables. The builder had accepted a fast collection
  alongside three standard ones at the same commit. It now requires flags
  off and consistent training, runtime, NGSPICE, OSDI and PDK identities.
  Removed obsolete V7.7.6 attribution from the generated family reports and
  corrected the campaign test that still expected the previous score.
- **V7.8.1.** Verified 424 files across the two released checkpoint roots.
  Explicit model paths now reject the opposite polarity. Training and
  inference reserve the last embedding row for UNKNOWN. The README now
  documents the actual automatic size search order.

## V7.8 — encoder–decoder BSIM-AR option

### 2026-12-20 — Results grouped by testcase tier

Reference traces, evaluation jobs and standalone outputs now follow the
[template tiers](../README.md#results-by-testcase-tier). The original
cross-tier manifests and collected data remain intact. Regrouping the
1,560 campaign jobs changed no measurements or denominators. The model
reports distinguish model size from testcase tier.

### 2026-12-19 — V7.8.0 report promotion

The V7.8.0 campaign replaces V7.7.6 as the score of record (user). It scores
the same 80 V7.7.2-trained bundles on runtime `c617d9c`; no checkpoint is
promoted and the encoder–decoder stays opt-in.

- Qualification reports use the V7.8.0 `r2` gate collection. It was collected as
  four per-size units, so `v730_docs_build.py` gained a multi-unit pass
  (`--campaign v780_r2`): each unit is checked against its own manifest,
  all must share one gate commit, and a size measured twice is refused.
- Every verdict is unchanged. Strict circuit scores by size stays DirectNet 18, 20,
  20, 20/20 and BSIM-AR 19, 17, 20, 20/20. Only the 6T SRAM read SNM metrics
  move, because the reference bakes each NFIN point's own bin (V7.7.7); for
  example DirectNet small TSMC5 goes from 6.10% to 1.93%.
- The accuracy index, its scoreboard and the root README name V7.8.0;
  [`v776-evaluation.md`](accuracy/v776-evaluation.md) stays as the previous
  score of record.

### V7.8.1 — three-model cleanup and released bundles

2026-12-16. A package release with no new accuracy result: published scores
remain V7.7.6, and the V7.8.0 campaign keeps its identity (`v780_campaign`,
runtime `c617d9c`).

- **Bundles tracked in Git (user, 2026-12-16)** in
  [`released_checkpoints/`](../released_checkpoints/README.md): the 80 V7.7.2
  `r2` bundles and all 36 encoder–decoder bundles (29 at first, the rest
  as each completed; the last on 2026-12-18), each checked against its
  marker's SHA-256. Every other dataset and
  checkpoint stays ignored.
- **Second purge (2026-12-16, user).**
  - Docs: 12 closed plans and 9 accuracy screens deleted after their unique
    facts were folded into this ledger; this ledger and the speed and V7.8.0
    plans compressed. All are at `47b8240`.
  - Disk: `results/v778_work`, `v779_work` (its four worktrees' uncommitted
    states are on local branches `archive/v779_work-{bypass_src,p4snap,p5fix_src}`)
    and `v780_work`; the `/data3` copy of `results/v771_r2_checkpoints`
    (tracked copy `released_checkpoints/v772_r2`; the pinned `/data2` copy
    stays); partial weights of interrupted and aborted campaign jobs (logs and
    records kept); CPU smoke and probe outputs; the `/data2` campaign stub; two
    stale tarballs. `paper/` moved to `/data3/home/shenshan/PyCircuitSim-paper`.
  - Kept: `results/v771_r2_data`, the only data whose hashes match the V7.7.2
    markers, and the V7.7.6 evaluation worktree.
  - Code (`e53afd0`; everything removed is at `47b8240`):
    - Closed-campaign and one-off screening scripts, with their tests:
      `v771_campaign`, `v772_consolidate`, `v772_evaluate`,
      `v772_evaluate_review`, `encoder_decoder_campaign`,
      `v777_prepare_origin_data`, `screen_matched_candidate`,
      `screen_origin_candidate`, `prepare_current_jacobian_data` and
      `calibrate_worst_group_coefficient`.
    - `verify_bsimcmg_inverter_op.py` was removed with `v772_evaluate`, its
      only scheduler, and then restored, because it is an NGSPICE reference
      gate the user did not list. The gate inventory stays at 33.
    - Code left without callers: `neural_network/data/current_jacobian.py`,
      `normalizer_from_stats` and `nn_generate.drain_origin_points`. The
      `drain_origin` sample-class code stays, because datasets persist it.
    - Dead code: pycmg `load_spice_rhs_dc` and `clear_model_cache`, NN
      `create_directories`, and the bsim_cmg conftest `ALL_TECH_NAMES`.
    - Root suite: 1,430 → 1,328 passed; the 102 removed items are exactly
      those in the deleted tests.
- **"-Full" dropped from model names (user, 2026-12-16).**
  - DirectNet-Full is now DirectNet and BSIM-AR-Full is now BSIM-AR.
  - The model modules are now `mosfet_directnet.py` and `mosfet_bsimar.py`.
  - New gate rows record `DirectNet`/`BSIM-AR`. The collector still accepts
    the old names (`canonical_model_family`), which every earlier campaign
    and the frozen V7.8.0 runtime write.
  - The `FAMILY=` deck assertion accepts `directnet`/`bsimar`.
  - Unchanged, because they are stored in files: the marker `family` values
    `directnet-full`/`bsimar-full`, which published bundles and campaign
    manifests hash, the `dnf`/`tff` stems and historical campaign IDs.
  - Entries below keep their original names. Before V7.7.0, a bare
    "DirectNet" or "BSIM-AR" there means the retired reduced LEVEL=73/74
    family.
- **Only three NN compact models remain (user, 2026-12-16).** DirectNet
  (LEVEL=75), decoder-only BSIM-AR and encoder–decoder BSIM-AR (LEVEL=76),
  all full-terminal and per-technology. Removed, each at `47b8240` or later
  as noted:
  - Leftovers of retired versions (`b6867c1`): the parser's LEVEL=73/74 hint
    (the generic unsupported-LEVEL error stays), the `FAMILY=…-full` alias,
    the `TechConfig` alias and a test of removed reduced-model options.
  - Z-score output normalization (`efdda92`): `asinh` is the only mode, as
    in every bundle since V7.7.0; loaders reject any other mode.
  - The three-target `ar3`/`ar3roll` BSIM-AR variant (`efe7992`): three
    autoregressive charges plus a parallel current tail; no bundle used it.
    `ar_target_dim` stays in sidecars and markers and must equal 6.
  - The universal technology scope: `refac_*` and bare `dnf_*`/`tff_*`
    fallback stems, `--universal` generation, the 18-code universal
    vocabulary and its training default. `--tech-scope` is now required.
    The parser raises when no complete per-tech bundle exists (formerly a
    nonexistent fallback path) or when a stem does not name its technology
    (formerly the universal vocabulary). The registry codes stay, because
    dataset label sidecars store them.
  - Evidence against `365f386`, the last pushed tree before these removals:
    - Fixed-seed CPU training of a DirectNet, decoder-only and
      encoder–decoder model on 20,000 TSMC5 rows: identical `_best.pt`
      SHA-256.
    - Terminal and charge stamps of one bundle per model: `array_equal`.
    - Checkpoint resolution over every (level, tech, VT, polarity) on both
      released roots: all 150 real resolutions identical; only the 90
      former not-found sentinels now raise.
    - The five `tests/perf` gates on `released_checkpoints/v772_r2`: 80/80
      checks pass.
    - Root suite 1,305 passed; bsim_cmg `-m "not slow"` 303 passed.
    The training-side `--exclude-techs`, inert once every other technology
    is excluded automatically, is removed too. A custom `--exp-name` must
    keep the `{tech}_dnf_`/`{tech}_tff_` prefix to load.
  - Kept on purpose: the marker values `directnet-full`/`bsimar-full`, the
    decoder-only default for a sidecar without `architecture` (V7.7.2
    bundles), `canonical_model_family` for rows written before V7.8.1, the
    registry codes and `UNKNOWN_CODE_ID` that dataset labels store, the
    data-side `--exclude-techs` (prunes `--tech all`), and `--num-tech-codes`
    and `--p-unknown` (the local UNKNOWN row is still trained).

- **A technology is always explicit; no leave-one-out remnants (user,
  2026-12-16).**
  - `--tech` is required by every `main.py` stage, the four tutorial scripts
    and `generate_nn_data.py` (formerly `tsmc5`, or `asap7` for the
    generator); only `--list` modes run without it. `recipe_train.sh`
    requires `TECHS`. Device classes require a VT code (`vt_code`; formerly
    the UNKNOWN row by default); model classes require `num_tech_codes`
    (formerly the universal 18 or 22).
  - Removed: the trainers' and loader's `exclude_techs` (rows of another
    technology are now always dropped), `--finetune-size` and its
    `finetune_*.npz` split, which nothing read. `eval/loo_labels.py`, the
    label-sidecar builder, is now `data/tech_labels.py`.
  - Evidence against `60d1a82`: identical tiny-training `_best.pt` SHA-256
    without `exclude_techs`, `array_equal` stamps, and identical DirectNet
    TSMC5 DC and encoder–decoder TSMC12 lifted-source tables. With
    `PYCIRCUITSIM_NN_STRICT_TECH_CODE=1` (raise instead of using the UNKNOWN
    row) the root suite and the TSMC7 gates pass. Root suite 1,311,
    bsim_cmg not-slow 303.

- **TSMC only; unknown inputs raise (user, 2026-12-16).**
  - No option offers ASAP7: `main.py` data `--tech`/`all`/`--data-exclude-techs`,
    `generate_nn_data.py`, the NN and LEVEL=72 gate `--tech` lists, and the
    PyCMG `generate_training_data.py`/`sensitivity_analysis.py` scripts
    (`selectable_techs()`). ASAP7 left the NN data registry and its label
    scan; its codes 18–21 stay reserved, so every TSMC code and local
    vocabulary is unchanged (checked). `PDKs/ASAP7`, PyCMG's `ASAP7` entry
    and `ALL_TECHS["ASAP7"]` remain as the tracked BSIM-CMG test fixture.
  - An unknown technology, VT variant or device type, and a bundle of another
    technology, raise and list what is supported (`validate_nn_device`). The
    UNKNOWN embedding row is no longer an inference fallback, so the
    `PYCIRCUITSIM_NN_STRICT_TECH_CODE` switch is gone; `generate_nn_data.py`
    rejects unknown `--variants` before any work.
  - The per-technology code input remains, renamed `vt_code` below: it
    selects the VT variant (3–5 per technology) inside one model.

- **`tech_code` is now `vt_code` (user, 2026-12-16).** Inside a
  per-technology model the code selects a VT variant, so the Python names
  follow: the device keyword `vt_code`, the model and dataset `vt_codes`,
  and the `[NN-resolver]` log field. There is no alias. The loader names
  the dataset's registry codes `registry_codes` until it remaps them.
  - Kept so every released bundle loads: the state-dict key
    `tech_embedding` and the sidecar key and option `num_tech_codes`
    (`--num-tech-codes`). `global_tech_codes` in `worst_group.py` keeps its
    name because it holds registry codes, not VT codes.
  - Four `tests/perf` gates had built devices without a code since
    `7a827ad`; they now pass `vt_code=0`.
  - Evidence against `651d3aa`: root suite 1,315 passed both before and
    after. The five `tests/perf` gates on `released_checkpoints/v772_r2`
    pass 80/80. A TSMC12 HVT inverter OP is byte-identical on both released
    roots (LEVEL=75 and decoder-only LEVEL=76 on `v772_r2`,
    encoder–decoder LEVEL=76 on `v780_ed`).

### V7.8.0 — encoder–decoder merge and full re-run

2026-12-08. No checkpoint promoted; published scores remain V7.7.6 until the
re-run completes. The [plan](plans/2026-12-08-v780-encoder-decoder-regate.md)
owns the status and evidence.

- **Merged** `experiment/encoder-decoder-transformer` (`18e44d1`): an opt-in
  LEVEL=76 encoder–decoder (`--transformer-architecture encoder-decoder`),
  parameter-matched to the decoder-only model within 1% and selected by the
  configuration sidecar. The
  [2026-10-10 comparison](accuracy/2026-10-10-encoder-decoder-transformer.md)
  rejected it; the default stays decoder-only.
- **Neutral.** Raw `_eval` arrays are bit-identical to `18e44d1` for both
  architectures and to `b23d892` for the V7.7.2 bundles. The P2, P4, P5 and
  bypass device gates pass on encoder–decoder bundles; P3 never runs on one.
  On TSMC5 small against V7.7.8, all 16 BSIM-AR flags-off archives are
  byte-identical and all 21 gate rows equal (closes the V7.7.9 item).
- **Scope.** All three families at all four sizes; only the encoder–decoder
  is trained (user, 2026-12-09). Retrained small bundles reproduced V7.7.2
  bit-for-bit (10/10 DirectNet, 8/10 decoder-only), so the V7.7.2 bundles
  are scored as a distinct arm at `c617d9c`.
- **Full-state trainer resume** (`8bf8d88`, merged at `4f4c67f`): an atomic
  `{prefix}_resume.pt` per epoch that restores the exact `_best.pt` and
  normalization bytes; `--resume` refuses any changed commit, seed, dataset,
  split order or training argument. Not resumable: SWA, epoch
  snapshots, the worst-group loss and DataLoader runs. CUDA gates 1–3 passed
  on 2026-12-12; two shutdowns had cost about 160 trainer-hours.
- **Moved to `/data3`** (2026-12-11). Eval manifests record resolved paths, so
  `results/v771_r2_checkpoints` and the OSDI `build/` stay real at their old
  `/data2` paths until the campaign ends.
- **Re-run complete (C4, 2026-12-19):** 27/27 units in both arms,
  [`v780-evaluation.md`](accuracy/v780-evaluation.md). The `r2` arm reproduces
  every V7.7.6 gate count; its only differing rows are `circuit_sram_snm`
  `read_snm`/`nfin_sweep`, most likely through V7.7.7's per-NFIN reference
  modelcards (`b385118`; inferred from one cell, not rerun). ED-XL TSMC5,
  TSMC6 and TSMC12 rows equal the 2026-10-10 campaign exactly. The
  encoder–decoder trails decoder-only at every size (median NRMSE, XL
  0.32% against 0.18%). The `fast` arm flips 87 rows' convergence (51
  rescued, 36 lost); single-knob and knob-pair reruns attribute them, with P4
  (batched devices) involved in 68 and the P5 knobs in none. It became the
  score of record on 2026-12-19 (below).
- **Surfaced, not fixed.** `test_geometry_audit_checks_the_full_terminal_training_grid`
  fails whenever `BSIMAR_DATA_DIR` is set, before and after the merge.
- **Purge (2026-12-09).** The approved "everything stale" list: eighteen
  `results/` paths (`nn_accuracy_*`, `amplifier_gds_20261204`,
  `ac_triage_20261204`, `plan_review_*`, `research_*_20261004`,
  `merge_backup_20261205`, `v778_work/tmp`); everything in
  `encoder_decoder_20261010` except `tools/`, `STATUS.md`, the verdict JSONs
  and the `data.json` reports; the `PyCircuitSim-retry` worktree; three
  `codex/*` branches (tagged `archive/codex-*` first) and the merged
  `release/v7.7.{1,2}` (still on origin).

## V7.7 — full-terminal-only NN stack

### V7.7.9 — faster NN inference and stale-artifact purge

2026-12-06. No checkpoint promoted; published scores remain V7.7.6. P1 is the
only default change. The V7.8.0 `fast` arm is the deferred re-gate.
AGENTS.md owns the knob contracts, and the
[speed plan](plans/2026-12-05-nn-inference-speed.md#outcome-v779) owns the
per-cell tables.

| knob | default | speed (TSMC5 small) | numerics | gate |
|---|---|---|---|---|
| P1 float64 denormalization, no copy | on | DirectNet DC eval ≈ 1.15× | byte-identical (256 `_eval`, 12 traces) | — |
| P2 `_BATCHED_VJP` | off | transient eval 1.7–2.1× | values identical; Jacobian ≤ 2.9e-5 of max; **AC moves** (≤ 0.45% `opamp_rejection`) | `verify_batched_vjp` |
| P5 `_LAGGED_JACOBIAN` | off | DirectNet 1.7–3.9×; BSIM-AR 1.5–2.8×, **BSIM-AR SRAM hold 0.87× (slower)** | NOR `v(pint)` ≤ 27 µV (P2 alone 26) | `verify_lagged_jacobian` |
| P4 `_BATCHED_DEVICES` | off | BSIM-AR 17-device OP 6.6×, SRAM write 2.4× | batch rows ≤ 2.5× RMS further from float64; nodes ≤ 0.16 µV | `verify_batched_devices` 22/22 |
| P5 bypass `_DEVICE_BYPASS` (12-08) | off | BSIM-AR SRAM hold 11× (13× with P5); DirectNet SRAM 3.8–4.4× | ≤ 0.15 µV except ring 2.5 µV, NOR 19 µV; DC/OP/AC unchanged | `verify_device_bypass` 19/19 |

- **P2 is not Newton-path-only**, as planned: AC reads the Jacobian directly.
- **Corrections to `7231291`.**
  - Chained lagged steps could reuse one Jacobian indefinitely. Reuse is
    now refused beyond an input drift of `ln 2·kT/q`.
  - The manifest omitted the lagged-Jacobian and AR-cache knobs, so a P5 or
    P3 arm would have shared the scored digest. A collected test now fails
    on any unrecorded `PYCIRCUITSIM_*` knob.
  - It reported only the BSIM-AR inverter, and called the stale-artifact
    purge done; the purge ran in V7.8.0.
- **Dead ends.** An ABSTOL-only P5 acceptance rejected 36% of quiescent
  checks, so the tolerance must scale with the companion conductance.
  Forward-mode AD at batch 1 is 2–3× slower. TorchScript/ONNX are
  unmeasured.
- **Not done.** P3 (AR cache, 1.45–1.73× per eval) has no solo re-gate. P6
  (`ar3` about 1.6–2×, an instance-constant token prefix, distilling into
  DirectNet) needs new checkpoints.
- **Contracts.** P2, P4, P5 and bypass are in the latch-basin march; the
  bypass grant and its withdrawal are tested; the four gates are in the
  campaign inventory.

### V7.7.8 — trimmed evaluation inventory and tutorial scripts

2026-12-05. No checkpoint promoted; published scores remain V7.7.6.

- **Seven diagnostic circuits deleted** (34 → 27): `ring_osc_supply`,
  `switchcap_multicycle`, `inverter_chain`, `transmission_gate_hold`,
  `bias_tree_fanout_{3t,5t,9t}`; 35 jobs per model/size/technology instead of
  42. In the V7.7.6 `off` arm none had a FAIL or ERROR row, together they cost
  584 of 2,097 cell-hours (the longest cell, 57 h, was BSIM-AR XL
  `ring_osc_supply`), and each duplicated a kept case within 0.41 pp or
  1.3 µV or had a flat trace. Given up: ring supply current, ten-cycle
  switch-cap drift (V7.7.6 max 8.0 mV), FO4 delay, hold droop and
  feedthrough, the fanout ladder. `beta_multiplier` stays: 76 of its 120 rows
  were ERROR, in two failure classes seen nowhere else.
- **Not built: a quick evaluation profile** (2026-09-28 proposal). The V7.7.5
  cost split was BSIM-AR 98.5% (XL 51%), OMP 2/4 repeats 37%, TSMC6 21%,
  DirectNet 1.5%, and a quick profile cannot see OMP flips, TSMC6 variability
  or start-up basins.
- **Tutorial scripts.** The README is a stage-by-stage tutorial on four root
  scripts; stages 2–4 front `main.py`, and stage 1 calls the public harness
  entry `run_reference_analysis`, pinned to the frozen render hashes.
- **Surfaced, not fixed.** The scored `opamp` gate rounds its bias and sweep
  voltages to 1 mV on TSMC5/6/7 while the catalog renders full precision
  (both frozen by hash). The V7.7.2 bundles (data source `6be8334`) fail the
  identical-source check at HEAD, so they are scored through the
  distinct-runtime-arm dispatcher. Resume a closed campaign only from its
  frozen worktree.
- **[Inference-speed proposal](plans/2026-12-05-nn-inference-speed.md):**
  measured per-eval costs and ranked levers; implemented in V7.7.9.

### V7.7.7 accuracy cycle (2026-10-01 to 2026-12-05) — no promotion

Matched screens against a same-commit control C (DirectNet medium, TSMC5/12 ×
NMOS/PMOS). No arm was promoted; the release stays V7.7.7. Guards, in order:
matched screen → 648-point origin → matched-bias Miller → 84-job/358-row
pilot; the 92-job qualification pass is separate. Same-seed A100 retrains are
bit-identical; the Blackwell (GPU1) diverges, and it trained 13 of the 80
V7.7.2 bundles.

- **Band gds loss G (2026-12-05), rejected at calibration.** A bounded
  relative gds loss on saturated band rows (0.05–10 µA/fin), as paired
  40-epoch DirectNet-medium fine-tunes. Every λ (0.001–0.3) brings band gds
  error to 0.3–3.1% median (control 4.8–13.2%) but fails the value guards,
  because band Id/gm error grows with λ. Dead ends: a λ search on gds alone
  (a successor needs band Id/gm terms), a physical-unit J loss (dominated by
  large currents) and more data (band coverage is adequate). Kept:
  `prepare_current_jacobian_data.py --modelcard-binding parent-currents`,
  `scripts/replay_amplifier_ac.py`. The G loss and its options were purged;
  `a4ba509` is the last commit with them.
- **Amplifier AC attribution (2026-12-04)**
  ([report](accuracy/2026-12-04-amplifier-ac-attribution.md)). No simulator
  or interface defect: LEVEL=72 matches NGSPICE to ≤ 0.017% on 94/95 AC rows.
  Open-loop misses come from saturation-gds error at 0.2–4 µA. One recipe's
  4-seed envelope spans 0.08–11.86 dB; the NGSPICE operating point cuts TSMC5
  Miller error from 11.86 to 3.91 dB, while TSMC5 LDO PSRR stays 23.8 dB off.
  float64 inference flips convergence both ways.
- **Seed-distribution acceptance rule (user, 2026-12-04).** Same-recipe seeds
  lose 3–33 of 358 pilot rows against each other, so "any lost row vs one
  control rejects" fails a null retrain. Candidate seeds are judged against
  the control-seed distribution: mean converged rows ≥ the control mean,
  qualification failures ≤ the control maximum, and no row may fail in every
  candidate seed while passing in every control seed.
- **Open.** A runtime warning for per-variant L gaps (TSMC5/6/7 NMOS at 16 nm
  has no trained bin). PyCircuitSim LEVEL=72 controls fail LDO line regulation
  on four technologies where NGSPICE converges, and exceed 1% NRMSE in 12
  SRAM-mode rows: an unattributed solver item.
- **Encoder–decoder Transformer (2026-10-10 to 11-04), rejected.** 40
  parameter-matched candidates against 40 decoder-only controls on `18e44d1`:
  the control wins 71% of paired rows (median NRMSE 0.48% vs 0.90%) and every
  scale × technology cell except large TSMC16. The code was merged as an
  opt-in in V7.8.0; the
  [report](accuracy/2026-10-10-encoder-decoder-transformer.md) owns the
  measurements.
- **Both-family retry (2026-10-05 to 10-13), closed.** Seed 42 unless noted.
  "Lost" counts converged pilot rows of 358; "neg." means new negative origin
  gds.

  | arm | DirectNet-Full (L75) | BSIM-AR-Full (L76) |
  |---|---|---|
  | C seeds 7/17/123 | 12/12 fail the old raw screen (392–684 neg.) | 12/12 fail (288–1,063) |
  | O drain-origin data | 15 lost | 150 epochs: 12 lost vs preserved |
  | N `s_id` = 1e-7 A | 1 neg. | 19 lost, a qualification failure |
  | R large / S snapshot | 4 neg. / selects R | 12 lost vs R_control / same |
  | W worst-group loss | 1 neg. | non-finite (inner ≈ 111 vs ±22.7 labels) |
  | W_bounded | — | closest: 2 lost / 25 gained vs C |
  | B NFIN coverage | 9 lost | 9 neg. |
  | SB / K / K2 | 4 lost / 42 neg. / 2–4 lost per seed | 6 neg. / 19 neg. / 30–48 neg. |
  | J physical Jacobian | 16 lost vs O_J | 32 lost, 3 failures |
  | drain warp / PDK-bin identity | 15 lost / 14 lost | 4 neg. / 7 neg. |
  | resolved secants | 4 lost / 15 gained vs O | 11 lost, TSMC5 opamp AC failure |
  | E1, E1b, E4 | below | withdrawn for cost (E1 ≈ 96 GPU-h per bundle) |
  | E2, E3 / E5, E6, E7 | below | 34, 32 neg. / 8, 30, 38 lost |

  Every arm that passed origin lost at least 8 rows against the preserved
  model, inside the seed envelope. The K2 claim of matched GPU random draws is
  withdrawn. Only **W_bounded** returned to `main`, opt-in and BSIM-AR only.
  Arm code: tag `archive/accuracy-retry-20261005` (`1707e0f`). J passes need
  math SDPA (flash attention fails second derivatives).
- **Pre-retry DirectNet screens (2026-10-01 to 10-05), all rejected.** O cut
  TSMC12 Miller error 4.64 → 0.112 dB but lost 15 rows. J's squared currents
  overflow (`hypot` still overflows 3/4). SB's KCL-derived drain amplifies
  head error over 1e6; changing the derived terminal moves the closure error
  without removing it. K's drain gds p99 reached 73–625 mS vs 4–17 mS,
  because `i_s` shares the trunk (K-diag); K2 (`4388793`) fixed the slope but
  failed 33–36/36 derivative groups. E1–E7 (earlier families) had no
  survivor. Retraction: E1 failed from a float32 `sinh` overflow (fixed in
  `2c59075`), not label scale, and still runs away after it. LEVEL=72
  reproduces the Miller polarity split and the NAND/NOR start-up error, so
  neither is a training error.
- **Plan review round 2.** Smaller current-normalization scales do not fix
  the drain origin (`d(asinh(I/s))/dV = (dI/dV)/√(I²+s²)`; +125 °C origin gds
  −4.48 nS vs 0.609 mS). Float32 `te.outputs` reconstruction corrupts
  references; holdouts move on data growth, so the split seed is separate;
  exact KCL (< 6e-23 A) hid 4,517–7,805× source errors.
- **Infrastructure.** Derivative sidecars checked against a 200-quantum DC
  mask and full AC; native NGSPICE value calibration; frozen splits; non-finite
  gradients rejected. Editing a tracked file after a launch records
  `training_dirty=True`.
- **Trained-temperature restriction.** LEVEL=75/76 raise at any temperature
  but 248.15, 300.15 and 398.15 K; TSMC5 PMOS |Ig| rises from 5.05 nA at
  40 °C to 2.5 mA at 70 °C, a range never trained. BSIM-AR replication uses
  `medium`; hot (+125 °C) work is deferred (decisions 2026-10-04).
- **Purge.** Rejected-arm code removed (`4388793` is the last commit with
  it): J/W/B losses, `--current-basis`, `--mask-target-loss`, the E1–E7 ports,
  `--normalization-from`/`--steps-per-epoch`, the S selector. Screens merged
  into `scripts/screen_matched_candidate.py`. Kept: derivative sidecars, the
  origin screen, `--id-asinh-scale`, O data, cosine horizon, epoch snapshots,
  frozen splits. 1,263 tests.

### V7.7.7 — geometry-correct reference modelcards

- Reference helpers bake each device's actual NFIN; card caches and filenames
  key on fin counts. Rewriting geometry after default-bin selection was
  invalid; NFIN=3 was wrong in the off region too (TSMC6/7 PMOS off-current
  moved 26.23%).
- Inverter supply energy is signed integration on each engine's native grid
  ([methodology](accuracy/methodology.md#inverter-supply-energy-v777)). The
  old metric gave 26.90 / 12.76 / 46.44% at 2 / 1 / 0.5 ps steps, the new one
  0.80%, so old values are not comparable.
- DC logging no longer re-evaluates models at an unlimited Newton trial. A
  never-switching SRAM write sweep is a candidate `ERROR`.
- Opt-in experiment tools: drain-origin data with frozen splits,
  `--id-asinh-scale`, cosine horizon, averaged snapshots. The Phase 1
  attribution and model-experiment reports are at `47b8240`. 1,187 tests.

### 2026-10-01 — V7.7.6 report promotion and evidence purge

- Qualification reports used the V7.7.6 scored arm (`ff4234b`, manifest
  `297868d0`). Strict circuit scores by size: DirectNet 18, 20, 20, 20/20; BSIM-AR
  19, 17, 20, 20/20 (medium counts the TSMC12 Miller cell, failing only at 4
  threads, as `ERROR`).
- Removed 14 superseded reports; they remain at `bde2c11`, and links point
  there. The diagnostic contract moved to `methodology.md` §2.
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
  become non-convergence. Changed BSIM-AR cells run a median 3.2× longer, so
  the hypothesis that it shortens the BSIM-AR cost tail is refuted. Default
  stays off.
- BSIM-AR costs 67× DirectNet in cell-hours (2,067 vs 31).
- KCL re-stamp of every scored DC sweep: no point off a fixed point.

### V7.7.6 — capacitor-state fix and opt-in NN limiting

Released 2026-09-25.

- **Fix.** `_pseudo_transient_dc` restores every capacitor's companion and
  integration state; leaked `_g_eq`/`_i_eq` turned capacitors into 2C/dt
  conductances in later DC solves (regression: 0.067 V vs 0.4 V).
- **Opt-in limiter** (`PYCIRCUITSIM_NN_NR_LIMIT=1`): out-of-box evaluations
  run at the nearest in-box bias and mark the iteration limited;
  `_check_support` still rejects out-of-box answers. Bit-identical when idle.
  Motivation: 65 of round 2's 100 support rejections were Newton trial
  states; 35 were never attributed (33 AC rows, 2 `self_biased_cascode`).
- Manifests record set numerics knobs (`runtime_knobs`). Harness merge
  `b688412` (DC endpoints, signed canary currents, subthreshold windows, AC
  phase, integrity corners, CMRR/PSRR, SRAM attribution): pre-merge scores do
  not transfer.
- Removed `_DirectNetFullBase`; `.gitignore` covers bundles and tensors
  anywhere. Tests 1,101 → 1,171.

### 2026-09-25 — V7.7.5 checkpoint round 3 and round-report verification

[Round 3](https://github.com/ShenShan123/PyCircuitSim/blob/bde2c11/docs/accuracy/v775-round3.md):
seven remaining suites, 280 cells at `b24bfca`, 237 PASS, 43 FAIL.
DirectNet-Full device AC 38/40, Miller open-loop AC 4/20, inverter 398/400;
BSIM-AR-Full 40/40, 13/20, 400/400. Both families overestimate subthreshold
off-current (median about two decades). Found the `_pseudo_transient_dc`
capacitor leak (BSIM-AR medium TSMC16 `nn_subckt`: 8–11 mV instead of
0.80 V), fixed in V7.7.6.

Retractions from rounds 1–2: the BSIM-AR medium ring averaged 269 min, not 85
(per-cell median 39×, span 0.6–2,516×); the last round-2 cells held the round
open 33.6 h, not four days; 41 support rejections were unchecked; inverter
energy is 18–33% high on TSMC5/6/7 and 2–12% low on TSMC12/16; LDO and Miller
errors have mixed sign; BSIM-AR beats DirectNet on median NRMSE on two
technologies, not three; four BSIM-AR error labels were wrong.

### 2026-09-15 — V7.7.5 checkpoint targeted round 2

[Round 2](https://github.com/ShenShan123/PyCircuitSim/blob/bde2c11/docs/accuracy/v775-round2.md):
23 diagnostic circuits (920 cells) plus ring/Miller at OMP 2/4 (160 cells), after
both round-1 harness defects were fixed. 65 checked support rejections are
Newton trial states, not missing data. NGSPICE's first `uic` step overshoots
the rails (NOR2 `v(pint)` −1.165 V), causing 0.52–1.92 V errors that are not
model error. DirectNet-Full: ring/Miller 40/40 at OMP 1/2/4. BSIM-AR-Full:
1,032 of 1,180 rows converged, weaker at L3/L4, at a median 39× DirectNet
cost per cell.

### 2026-09-14 — V7.7.5 checkpoint quick round 1

[Round 1](https://github.com/ShenShan123/PyCircuitSim/blob/bde2c11/docs/accuracy/v775-quick-round1.md):
80 V7.7.2 bundles, 480 nominal OMP=1 cells; a continue/stop check, not a
qualification. Circuit gates by size: DirectNet-Full 18, 20, 20, 20/20; BSIM-AR-Full
19, 18, 20, 20/20, at 35–187× DirectNet cost on ring and switch-cap.

### 2026-09-12 — V7.7.2 model evaluation scheduled

A 19,266-job audited arm over every gate, corner and parametric dimension;
arm commits `1028046`, `2014a64`, `50a8d6a`, `5e10af8`, then r5. Each stop was
repaired with tests; weights, equations and thresholds unchanged. The stops:
terminal AC omitted `phase_maxerr_deg`; a subthreshold window kept 0.216 of
4.246 decades (fallback below four points or 0.5 decades); DC endpoints
dropped by roundoff; the canary double-negated PMOS current; AR-cache Jacobian
deviation 2.31e-4 vs 1e-4, so cache-off stays scored; the hierarchy summary
discarded AC phase. Arm 5 stopped at 3,429 jobs, and the schedule closed on
2026-09-21.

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
  checkpoints; the 09-12 evaluation and V7.7.6 realized it. Not done: freeze
  diagnostic thresholds after a 3-repeat LEVEL=72 matrix, and retire
  `circuit_sweep.py` now that the 3/7/9-stage templates exist.

### V7.7.2 — complete four-terminal model refresh (training complete 2026-09-11)

- Ten datasets, 80 S/M/L/XL bundles, absorbing completed V7.7.1 jobs.
  Training source `6be8334` in the frozen worktree `PyCircuitSim-v771`. Reuse
  requires identical numerical source: an exact Git-inventory hash over the
  numerical inputs, excluding Markdown. Training closed 2026-09-11;
  evaluation never completed, so V7.7.2 is a trained inventory, not a scored
  campaign. The bundles are tracked in `released_checkpoints/v772_r2`.
- [Harness audit](https://github.com/ShenShan123/PyCircuitSim/blob/bde2c11/docs/accuracy/v772-harness-audit.md):
  the geometry guard had measured 463/463 on the wrong grid; added solver,
  metric-oracle, AC-phase and render-freeze contracts; `--tech "TSMC5,"` used
  to exit 0; AGENTS.md dropped ±5 V/±10 V clamps no code implemented.
- Fixed BE capacitor-current history, stop-time clipping and variable-step
  BDF-2 coefficients. Added witnesses for no AC GMIN, opt-in LTE and per-tech
  variant codes. 838 tests.

### V7.7.1 — regeneration and retraining (superseded by V7.7.2)

- `_subvt_off_points()` read `id` instead of `i_d` (`KeyError` crash).
- CUDA FASTEST_FIRST ordering mapped device 0 to a busy RTX; allocation now
  uses GPU UUIDs (`v771_r2_*` roots). Concurrent sidecar writers collide, so
  datasets are labeled before parallel training.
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
no threshold or denominator change. All 80 analysis layouts across 47 metric
profiles get identity and mutation checks, which found PMOS
self-biased-cascode compliance measured with the NMOS sweep orientation. The
NN flat/nested buffer gate runs DC, transient and AC. Merged the duplicated
full-terminal contract modules. 567 tests; 600/600 gate jobs.

### V7.6.9 — harness coverage audit: untested features and engine agreement (2026-09-04)

[Audit](https://github.com/ShenShan123/PyCircuitSim/blob/bde2c11/docs/accuracy/v769-harness-audit.md);
no threshold or denominator change.

- Three simulator-free gate suites were never collected by pytest; now they
  are, and several solver features regained hermetic tests (256 → 357).
- `Parser._parse_value` read `m` as mega and rejected `meg`/`mil`/unit text:
  `1m` was 1 MOhm to the candidate and 1 mOhm to NGSPICE on an identical
  deck. It now matches a table measured on NGSPICE 45.2. No result moved.
- The parser warns on dropped `PHYSICAL_DIRECTIVES`. `cshunt`/`rshunt` are not
  applied (AnalogGym translator removed in V7.6.6).
- Reordering `UNIT_SUFFIXES` broke `verify_subckt` (11/11 → 7/8), caught only
  by simulator-backed gates; fixed.

### V7.6.8 — fail-closed circuit evidence and missing-model coverage (2026-09-03)

- Froze SHA-256 hashes of all 40 circuit qualification decks; the `/20` is unchanged.
- Partial or unconverged solves can no longer be characterized diagnostics.
  Rows record family, checkpoint pins, campaign digest, threads and error
  origin; physical parity covers values, waveforms, temperature, `.ic`,
  analysis cards, VT, L and NFIN.
- New diagnostics (not a new score): four-terminal KCL sweeps, 4x4
  transcapacitance, inverter leakage/delay/energy, both SRAM states, L4
  closed-loop AC/PSRR, the fanout ladder, 12-MOS cold start, NN subcircuits.
  Withdrawn as solver-owned or reference-invalid: active-load DC sweep, fanout
  transient, wide 12-MOS DC transfer.
- **AC gate correction.** Device and opamp AC use one physical bias located by
  LEVEL=72, not each model's own peak; historical device-AC `/10` and
  opamp-AC `/5` are not comparable.
- DEC/OCT sweeps match NGSPICE point placement
  ([audit](https://github.com/ShenShan123/PyCircuitSim/blob/bde2c11/docs/accuracy/v768-template-harness-audit.md)).

### V7.6.7 — evaluation coverage: device integrity, self-bias, and feedback (2026-09-02)

Motivation: DirectNet-Full L75 `large` scored 20/20 circuit qualification, 10/10 device AC
and 100/100 inverter configurations while solving 0/248 AnalogGym decks. All
additions are diagnostics; circuit qualification is unchanged.

- Renamed `examples/` to `circuit_templates/` with tiers L0–L4 plus
  `subcircuits/`; `template_deck()` enforces one tier per topology.
- Added device integrity checks, CMRR/PSRR, mirror range, SRAM write margin,
  switch-cap accumulation and held-out self-bias and feedback cases. Every L4
  case runs one transient without `uic`.
- Unconverged rows stay `ERROR` with a non-scoring diagnostic payload.
- Dead ends: a ring cold start from the DC OP sits at the metastable point,
  so its result is floating-point luck; a MOSFET start-up device keeps
  conducting at min-L, so Tier A uses a resistor.
- Silent defects found: `VINP_SPEC` was frozen before case overrides, and a
  declared metric was never emitted while the check skipped it on rows that
  error. Parser limits: no E/F/G/H sources, diodes, BJTs, `.noise` or `.pz`.

### V7.6.6 — clean repository and full-terminal requalification (2026-09-02)

- Retired the AnalogGym corpus as an executable gate; history stays here.
- Replaced 48 example decks with 29 `.spice.tmpl` sources rendering both
  candidate and reference decks; test artifacts moved to `results/tests/`.
- Provenance: untracked files count as dirty; manifests require a clean
  worktree; bundles carry checksum-bound dataset identity.
- Versioned the existing matrix as the circuit qualification score (/20 unchanged) and added 12
  held-out topology pairs outside qualification totals.

### Post-V7.6.4 — LEVEL=76 simple-circuit recovery (2026-09-01)

- The parser applies global `.temp` to LEVEL=72–76 regardless of card order;
  this lifted an unchanged TSMC5 LEVEL=76 large checkpoint from 22/26 to 25/26
  DC. NMOS `+125 C` remains a model failure at 21.86% NRMSE.
- Added value-only subthreshold loss for `i_d`, opt-in training-overlay splits
  (caught 12,789 hot-NMOS rows landing entirely in validation) and opt-in
  LEVEL=76 autoregressive fine-tuning
  ([report](https://github.com/ShenShan123/PyCircuitSim/blob/bde2c11/docs/accuracy/BSIM-AR-L76-simple-circuits.md)).
- Rejected polarity hybrids, support-aware stamping and a physical line search.

### Post-V7.6.3 — V7.6.4 closure loop and cleanup (2026-08-29 to 2026-08-31)

- A bounded 15-cycle basin-entry study failed every predeclared gate. A
  solved-curve loss cut Vout MAE 70.3 → 23.6 mV yet LDO stayed 0/28; a 0.1 V
  cap in the AnalogGym adapter gave 0/28 converged at 617.77 s against 1.49 s;
  local adapters were rejected on support margin (6.51 vs 0.25). LEVEL=75
  stayed 0/248.
- Lesson: the LDO failure is coordinated across devices and KCL rows, so a
  single-device fix is not defensible; a new arm needs a new mechanism and new
  held-out circuits. Experiment-only code was removed.

### V7.6.3 — targeted LEVEL=75 recovery (2026-08-29)

Added rail endpoints, pass-device guards and a LEVEL=75 0.1 V Newton-step cap.
Large: inverter 91/100 → 100/100, op-amp AC 0/5 → 3/5, strict circuits 5/20 →
20/20 (warm-started development evidence); 0/248 on AnalogGym. Rejected a
device-boundary limiter, an old PMOS warm start and normalization-only
widening ([report](https://github.com/ShenShan123/PyCircuitSim/blob/bde2c11/docs/accuracy/DirectNet-L75-v763-targeted.md)).

### V7.6.2 — clean DirectNet-Full qualification (2026-08-28)

Fixed the PMOS scalar-current comparison sign; added checksum-bound
dataset-to-checkpoint provenance. 40 clean bundles, one 240-job pass: strict
8, 5, 5, 7/20 small → XL; AnalogGym large 0/248. LEVEL=75 rejected for
promotion; LEVEL=73 large stayed served ([report](accuracy/DirectNet-L75.md)).

### V7.6.1 — full-terminal BSIM-AR and campaign integrity (2026-08-27)

Added experimental LEVEL=76 `bsimar-full` with six terminal surfaces and
analytical closure. AnalogGym corrected from 0/218 to 0/248 (missing metrics
are failures).

### V7.6.0 — attributed boundaries and LEVEL=75 introduction (2026-08-27)

Fixed NN instance multipliers (TSMC5 LDO max error 12.3 → 0.31 V, still 0/3).
Exact reduced OSDI failed a hot Fan sweep (817.3 V max error), so a
full-terminal interface was required. Introduced experimental LEVEL=75
`directnet-full` with full 4x4 Jacobians
([report](https://github.com/ShenShan123/PyCircuitSim/blob/bde2c11/docs/accuracy/DirectNet-L75-V760-recovery.md)).

## V7.5 — AnalogGym migration and evidence repair

### V7.5.17 — audited clean matrix and PFN retirement (2026-08-26)

Retired PFN/TabPFN and its old LEVEL=75 path. The coverage audit made
convergence, signed current, temperature, body bias, reverse VDS, joint
corners and 339/339 geometry binding. 480-job clean pass: strict DirectNet
5/7/9/10 and BSIM-AR 9/9/12/11 of 20; device and op-amp AC 0/10 and 0/5 (NN
operating points unconverged). The 6–14 h BSIM-AR XL AC tail was repeated
failed DC, not a hang.

### V7.5.13–V7.5.16 — layout, retraining, and honest gates (2026-08-19 to 2026-08-25)

- Moved PDKs to `PDKs/`; separated the BSIM-CMG evaluator from the NN stack.
- Ten retrained DirectNet large bundles: LEVEL=73 AnalogGym 0/248 (73.22%
  NRMSE, 12.696 V max error over 80,299 samples).
- Retracted a 10/10 device-AC claim (all DC linearization states unconverged)
  and a 54,045-sample aggregate that omitted later segments.
- Repaired log races, checkpoint-root selection, report completeness, residual
  probes and high-gain AC bias refinement.

### V7.5.8–V7.5.12 — measured corpus and transient closure (2026-08-13 to 2026-08-18)

- Reduced the corpus from 375 to 255 rows, preserving verdicts; runtime cut
  47% (the 55% estimate was retracted).
- Fixed nodeset clamp/release, PULSE breakpoint coalescing, cshunt/rshunt on
  flattened nodes and transient sampling. LEVEL=72 basket 242/248.
- Retracted Leung/Peng instability claims (mismatched transient resolution).
- Dead ends: global stride 1 cost 15× and worsened charge-pump agreement;
  control-mode cshunt removal did not undo parse-time shunts; lowered decks
  could not rebuild the absent source tree.

### V7.5.0–V7.5.7 — migration foundations (2026-08-10 to 2026-08-13)

- Imported the AnalogGym corpus with shared analysis, provenance and campaign
  infrastructure. Fixed full-terminal LEVEL=72 stamps, source-relative OSDI
  evaluation, GMIN/limiting, transient history/retries, PULSE handling and
  parser parity.
- Rejected local equation substitutes, partial capacitance rows, unmatched AC
  GMIN, output-only interpolation, indiscriminate BDF-2 and presentation-only
  timestep changes: none solved the same problem as NGSPICE.
- Dead end (V7.5.2): a branch-current LTE test. Its third divided difference
  is Newton noise independent of dt, so the march thrashed into about 4,096
  pieces. The transient LTE follows NGSPICE CKTterr on charge state, whose
  loosener prevents this.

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
- V7.0.4: the AR prefix cache moves shipped-checkpoint outputs by ≤ 5.3e-6 and
  autograd Jacobians by ≤ 1.6e-6, because CPU `F.linear` is not row-stable,
  so it stays opt-in.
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
