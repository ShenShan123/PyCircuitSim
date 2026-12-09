# V7.8.0 — encoder–decoder merge, full re-run and speed re-gate

Status: **merged to `main` at `c617d9c`; campaign running.** Started 2026-12-08.

## Scope (user, 2026-12-08)

- Merge `experiment/encoder-decoder-transformer` into `main` as **V7.8.0**.
  The encoder–decoder stays opt-in; the
  [2026-10-10 comparison](../accuracy/2026-10-10-encoder-decoder-transformer.md)
  rejected it, and this merge promotes nothing.
- Close the V7.7.9 open items: the deferred speed re-gate, BSIM-AR measured at
  TSMC5 small only, the BSIM-AR flags-off catalog comparison, and the purge.
- Re-run data, training, tests and evaluation with the V7.7.9 runtime.
- XL decoder-only and XL encoder–decoder are deferred to the next round
  (user, 2026-12-09). DirectNet XL stays.
- Purge: delete everything in the approved "everything stale" list, including
  files the gitignored `paper/` draft cites. From
  `results/encoder_decoder_20261010`, keep `tools/`, `STATUS.md`, the verdict
  JSONs and the `data.json` reports.

## Merge

| Step | Result |
|---|---|
| Conflicts | `train.py` keeps both argument guards; README, CHANGELOG and the 2026-10-10 plan keep `main`'s newer text, with the encoder–decoder option ported into the README |
| Full pytest | 1,414 passed. Two failures predate the merge: `test_geometry_audit_checks_the_full_terminal_training_grid` fails on `main` too whenever `BSIMAR_DATA_DIR` is set, and passes without it |
| Raw `_eval` neutrality | Bit-identical: ED 64/64 and DO 64/64 arrays against frozen `18e44d1`; V7.7.2 bundles 256/256 against `b23d892` |
| Speed knobs on ED bundles | `verify_batched_vjp` 18/18, `verify_lagged_jacobian` 11/11, `verify_batched_devices` 22/22, `verify_device_bypass` 19/19. The circuit marches in these gates use DirectNet by design; the ED rows are device-level |
| AR cache (P3) on ED | Inert by construction: `TransformerEncoderDecoderModel.forward` never takes the cached path. A collected test pins this, so a fast-arm ED row means every knob except P3 |
| BSIM-AR flags-off catalog | Against V7.7.8 (`baseline_src`), TSMC5 small, the six cases of the DirectNet check: all 16 archives byte-identical and all 21 gate rows equal, including two ERROR rows (`results/v780_work/decks_tff/cmp_all.txt`). This closes the V7.7.9 "DirectNet only" item |

Evidence: `results/v780_work/` (not in Git).

## Campaign

Single source: the V7.8.0 commit `c617d9c`, frozen worktree
`results/v780_campaign/source`; tools, job lists, state and logs in
`results/v780_campaign/`. Data, training and evaluation all run there, so
no distinct-arm provenance is needed.

| Step | What | Status |
|---|---|---|
| C1 | Regenerate the 10 canonical datasets (`main.py data`); compare arrays against `results/v771_r2_data` | done 2026-12-09: all 36 sample arrays of every dataset bit-identical; only 5 provenance arrays differ (command, release, commit, modelcard text hashes, and the unused class name `drain_origin`) |
| C2 | Train 100 bundles, clean recipe (seed 42, EMA), GPUs 0/2/3/4: DirectNet 40 and decoder-only 30 (no XL) in `checkpoints/`, encoder–decoder 30 (no XL) in `checkpoints_ed/` | running since 2026-12-09 03:26Z (a 03:22Z start put two jobs on GPU 1, because CUDA's default index 0 is the Blackwell; killed after 3 min, nothing written; slots now pin A100 UUIDs); 7 slots (two each on GPUs 0/2/3, one on GPU 4, which another user saturates); small first, then medium, then longest-first (`tools/train_queue.py`) |
| C3 | Evaluate each size as its bundles finish: 1,950 cells per arm (DirectNet 780, decoder-only 585, encoder–decoder 585), two arms | queued; `tools/eval_queue.py` starts each size's off/fast pair when its bundles validate (21 units) |
| C4 | Report: scoreboard, ED versus DO, arm comparison | pending |

Arms, same commit, same bundles, run concurrently:

- **off**: the scored flags-off contract and the V7.8.0 scoreboard.
- **fast**: `PYCIRCUITSIM_NN_BATCHED_VJP`, `_AR_CACHE`, `_LAGGED_JACOBIAN`,
  `_BATCHED_DEVICES` and `_DEVICE_BYPASS` all `=1`.

Report convergence flips separately from numeric changes. Attribute each flip
by re-running only that cell one knob at a time.

Cost estimate from the 2026-10-10 campaign and V7.7.6, without XL
Transformers:

- Training: about 435 GPU-hours (DirectNet 23, decoder-only 238,
  encoder–decoder 174).
- Evaluation: about 1,480 cell-hours for the off arm, plus the fast arm.
  The longest V7.7.6 cells at these sizes take 20–26 h.

## Purge

Done 2026-12-09, ahead of the campaign: it touches nothing the campaign
reads, and the V7.7.9 purge was lost once when a session ended. Script:
`results/v780_campaign/tools/purge.sh`; the [changelog](../CHANGELOG.md#v780--encoderdecoder-merge-and-full-re-run)
lists what was deleted.
