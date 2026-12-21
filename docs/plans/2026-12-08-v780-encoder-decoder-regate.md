# V7.8.0 evaluation and training record

The campaign closed on 2026-12-19. The [evaluation](../accuracy/v780-evaluation.md)
covers all 27 units in both arms. Its four `r2` gate collections supply the
[qualification reports](../accuracy/README.md). V7.8.1 retains these scores.

## Frozen sources

| Purpose | Commit | Local evidence under `results/` |
|---|---|---|
| DirectNet and decoder-only training | `6be8334` | `v771_r2_data/` |
| Evaluation and initial encoder–decoder training | `c617d9c` | `v780_campaign/source/` |
| Resumable encoder–decoder training | `8bf8d88` | `v780_campaign/trainer_src/` |
| Prior evaluation for the C4 cross-check | `ff4234b` | `v776_campaign/source/` and `v776_campaign/eval/` |

The [bundle inventory](../../released_checkpoints/README.md) records training
commits, technology coverage and the TSMC16 XL NMOS seed. The regenerated
datasets matched all 36 sample arrays in each original dataset. Five
provenance arrays differed, so both dataset roots remain separate.

## Evidence after the move

The campaign moved to `/data3` during evaluation. Active units kept their
original checkpoint and OSDI paths until the final report. The completed
manifests retain those paths and hashes. The old copies have been removed.
Use a fresh directory for a new run as described in the
[workflow guide](../../README.md#run-the-complete-checkpoint-matrix).

The [runtime analysis](../accuracy/v780-evaluation.md#runtime) identifies
which timings survived the move and which arms ran under different loads.
The original launch plan, restart logs and attribution decisions are in
Git at `84fa242`.
