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
- XL decoder-only is deferred to the next round (user, 2026-12-09).
  XL encoder–decoder was deferred too, then re-added once retraining
  stopped. DirectNet XL stays.
- DirectNet and decoder-only are not retrained (user, 2026-12-09). The
  V7.7.2 bundles in `results/v771_r2_checkpoints` are scored as a distinct
  evaluation arm (dataset source `6be8334`, runtime `c617d9c`). Only the
  encoder–decoder, whose October bundles were purged, is trained.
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

Runtime: the V7.8.0 commit `c617d9c`, frozen worktree
`results/v780_campaign/source`; tools, job lists, state and logs in
`results/v780_campaign/`. Encoder–decoder data, training and evaluation run
there. DirectNet and decoder-only use the V7.7.2 bundles as a distinct
evaluation arm.

Why the V7.7.2 bundles (verified 2026-12-09, `results/v780_work/r2_probe/`):

- Retrained small bundles reproduced them: DirectNet 10/10 and decoder-only
  8/10 have bit-identical weights and normalization. The configuration
  sidecar only gains `architecture` and `parameter_count`. Two decoder-only
  weight sets differ, probably from nondeterministic GPU kernels.
- All 80 V7.7.2 bundles load at `c617d9c`; the distinct-arm manifest
  builds at every size.
- One canary cell per family, run through that arm, gives gate rows
  identical to the retrained bundles' (12/12, apart from the manifest
  digest).

| Step | What | Status |
|---|---|---|
| C1 | Regenerate the 10 canonical datasets (`main.py data`); compare arrays against `results/v771_r2_data` | done 2026-12-09: all 36 sample arrays of every dataset bit-identical; only 5 provenance arrays differ (command, release, commit, modelcard text hashes, and the unused class name `drain_origin`) |
| C2 | Train the encoder–decoder: 40 bundles (small to XL) in `checkpoints_ed/`, clean recipe, GPUs 0/2/3/4 | small 10/10 done; large running since 2026-12-09 13:34Z; XL, added at 14:05Z, goes next, then medium, longest first (`tools/train_queue.py`). The first start, at 03:22Z, put two jobs on GPU 1, because CUDA's default index 0 is the Blackwell. Those jobs were killed after 3 min with nothing written, and slots now pin A100 UUIDs. Retrained small DirectNet and decoder-only (20 bundles) are kept as a cross-check. Seven medium decoder-only jobs were stopped when retraining ended |
| C3 | Evaluate, off and fast arms together: `r2` (DirectNet at all four sizes, decoder-only small to large; 1,365 cells per arm), `ed` (small to XL; 780) and the `main` small cross-check (390) | running; 6/27 units done (`tools/eval_queue.py`) |
| C4 | Report: scoreboard, ED versus DO, arm comparison, retrained-versus-V7.7.2 cross-check | pending |

Arms, same commit, same bundles, run concurrently:

- **off**: the scored flags-off contract and the V7.8.0 scoreboard.
- **fast**: `PYCIRCUITSIM_NN_BATCHED_VJP`, `_AR_CACHE`, `_LAGGED_JACOBIAN`,
  `_BATCHED_DEVICES` and `_DEVICE_BYPASS` all `=1`.

Report convergence flips separately from numeric changes. Attribute each flip
by re-running only that cell one knob at a time.

Cost estimate (2026-10-10 campaign and V7.7.6):

- Training: about 400 GPU-hours of encoder–decoder medium to XL.
- Evaluation: about 2,240 cell-hours for the off arm, plus the fast arm
  and the small cross-check. XL cells take up to 46 h.

## Purge

Done 2026-12-09, ahead of the campaign: it touches nothing the campaign
reads, and the V7.7.9 purge was lost once when a session ended. Script:
`results/v780_campaign/tools/purge.sh`; the [changelog](../CHANGELOG.md#v780--encoderdecoder-merge-and-full-re-run)
lists what was deleted.
