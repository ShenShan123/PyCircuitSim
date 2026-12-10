# V7.8.0 — encoder–decoder merge, full re-run and speed re-gate

Status: **merged to `main` at `c617d9c`; campaign resumed 2026-12-10 12:30Z after a server shutdown.** Started 2026-12-08.

## Scope (user, 2026-12-08)

- Merge `experiment/encoder-decoder-transformer` into `main` as **V7.8.0**.
  The encoder–decoder stays opt-in; the
  [2026-10-10 comparison](../accuracy/2026-10-10-encoder-decoder-transformer.md)
  rejected it, and this merge promotes nothing.
- Close the V7.7.9 open items: the deferred speed re-gate, BSIM-AR measured at
  TSMC5 small only, the BSIM-AR flags-off catalog comparison, and the purge.
- Re-run data, training, tests and evaluation with the V7.7.9 runtime.
- XL decoder-only is not retrained; its V7.7.2 bundles are evaluated
  (user, 2026-12-09). XL encoder–decoder was deferred, then re-added once
  retraining stopped.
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
| C2 | Train the encoder–decoder: 40 bundles (small to XL) in `checkpoints_ed/`, clean recipe, GPUs 0/2/3/4 | 15/40 done: small 10/10, large 5/10. The shutdown killed seven trainers: two large jobs near epoch 170 of 300, and five XL jobs at up to epoch 60. The trainer can only warm-start from weights, so all seven restart from scratch. Their partial files are parked in `train_state/interrupted/`. Resumed 12:30Z: 7 XL running; pending: XL 3, large 5, medium 10, longest first (`tools/train_queue.py`). For the five restarted XL jobs that were checked, the first 2–3 epoch losses match the pre-shutdown logs at the printed five decimals. Each ED trainer uses about 2.7 GB of GPU memory. The first start, at 03:22Z on 12-09, put two jobs on GPU 1, because CUDA's default index 0 is the Blackwell. Those jobs were killed after 3 min with nothing written, and slots now pin A100 UUIDs. Retrained small DirectNet and decoder-only (20 bundles) are kept as a cross-check. Seven medium decoder-only jobs were stopped when retraining ended |
| C3 | Evaluate, off and fast arms together: `r2` (DirectNet and decoder-only at all four sizes; 1,560 cells per arm), `ed` (small to XL; 780) and the `main` small cross-check (390) | 12/27 units done (`tools/eval_queue.py`). Done: all small units except `r2` simple-v2; `r2` canaries at every size; `r2` large clean. Resumed 12:45Z: the six running `r2` units relaunched. Each skipped exactly its finished cells. Every fast arm was already complete, so only off-arm cells rerun: XL clean 8, XL simple-v2 8, small simple-v2 8, medium 3, large 1. Nine ED units wait for bundles |
| C4 | Report: scoreboard, ED versus DO, arm comparison, retrained-versus-V7.7.2 cross-check. In the speed comparison, flag by start time every cell that ran while the data disk (`/dev/sdd`) was saturated after the reboot (about 95% busy from 2026-12-10 12:00Z until it settles) | pending |

Arms, same commit, same bundles, run concurrently:

- **off**: the scored flags-off contract and the V7.8.0 scoreboard.
- **fast**: `PYCIRCUITSIM_NN_BATCHED_VJP`, `_AR_CACHE`, `_LAGGED_JACOBIAN`,
  `_BATCHED_DEVICES` and `_DEVICE_BYPASS` all `=1`.

Report convergence flips separately from numeric changes. Attribute each flip
by re-running only that cell one knob at a time.

Cost estimate (2026-10-10 campaign and V7.7.6):

- Training: about 400 GPU-hours of encoder–decoder medium to XL.
- Evaluation: about 3,000 cell-hours for the off arm, plus the fast arm
  and the small cross-check. XL cells take up to 46 h.

## Progress report (2026-12-10 07:20Z)

Interim and diagnostic. Twelve of 27 units are complete, so nothing here is a
scored result; the report waits for one complete pass. Numbers come from
`results/v780_campaign/analysis/interim.py` (output in `interim.json`).

**Fast arm against off arm** (five knobs on, same cells, same host load):

| Unit | Gate rows | Convergence flips | Pass/fail changes | Median / max \|ΔNRMSE\| (pp) | Cell-hours off → fast |
|---|---:|---|---|---|---|
| `r2` large clean | 958 | 3 ok→ERROR | 3 pass→ERROR | 9e-7 / 13.9 | 106 → 16 (6.5×) |
| `r2` small clean | 958 | none | none | 8e-7 / 0.28 | 40 → 6.2 (6.5×) |
| `main` small clean | 958 | none | none | 8e-7 / 0.02 | 24 → 3.7 (6.6×) |
| `main` small simple-v2 | 720 | 9 ERROR→ok | — | 1e-5 / 0.44 | 94 → 13 (7.3×) |
| `ed` small clean | 479 | none | none | 6e-15 / 0.07 | 28 → 5.9 (4.8×) |
| `ed` small simple-v2 | 360 | 1 ERROR→ok | — | 1e-5 / 0.30 | 29 → 6.0 (4.8×) |
| canaries (6 units) | 30–60 each | none | none | ≤ 5e-6 max | 1.3–2.2× |

- **Speed.** The fast arm cuts clean and simple-v2 cell-hours 4.8–7.3×. The
  encoder–decoder gains less (4.8×). That fits P3 never running on it, but
  the cause is not isolated.
- **The three pass→ERROR rows are one cell, repeated at OMP 1/2/4:**
  DirectNet large TSMC6, scored `opamp` gate, `transfer` analysis. With the
  knobs on, the DC solve visits `Vbs = −0.906 V` on `Mn1`, outside the
  certified box (lower bound about −0.89 V), and the runtime rejects it.
  One-knob reruns attribute it to **P4 (batched devices)**: P4 alone
  reproduces the ERROR, while P2, P3, the P5 lagged Jacobian and bypass
  each pass alone (`results/v780_campaign/analysis/knob_attr/`). P4's
  batch rows depart from batch-1 values by float32 rounding, which moved
  the Newton path out of the box.
- **The 13.9 pp outlier is DirectNet large TSMC12 `nn_subckt` AC.** NRMSE is
  79% off and 93% fast, so the row is already ill-conditioned. AC reads the
  Jacobian, which P2 perturbs.
- **Numeric change elsewhere is negligible.** Medians are 1e-5 pp or less.

**Retrained versus V7.7.2 bundles** (small, off arm, gate rows):

- Canary: 54/60 rows identical. Clean: 832/958 identical.
- Every differing row is in decoder-only TSMC7 or TSMC12, the two groups whose
  retrained weights differ. This supports scoring the V7.7.2 bundles.

**Encoder–decoder against October** (small, off arm, against the kept
2026-10-10 `data.json`):

- All 869 shared gate rows are identical in status and metrics: canary
  30, clean 479, simple-v2 360. The 35 October-only rows belong to
  simple-v2 cases deleted in V7.7.8.
- Training on the merged trainer therefore reproduces the October small
  bundles in every scored detail.

**Not yet available:** the medium, large and XL encoder–decoder units (still
training) and the `r2` medium and XL clean units and every `r2` simple-v2
unit (running). Also pending: one-knob attribution of the simple-v2 flips,
the October comparison at medium to XL, and per-family scoreboards.

### Resume after the shutdown

A shutdown kills both supervisors, every trainer (an XL encoder–decoder job
loses up to about 35 h) and every running cell. Nothing completed is lost:
validated bundles, collected units and finished cell logs all stay on disk.

Before the shutdown, stop only the supervisors:

```bash
bash /data2/home/shenshan/PyCircuitSim/results/v780_campaign/tools/pre_shutdown.sh
```

Otherwise a worker that dies before its supervisor gets recorded at
shutdown. Signal deaths (exit −15/−9, 143/137) are already read as
interruptions, not failures.

After the reboot:

```bash
cd /data2/home/shenshan/PyCircuitSim/results/v780_campaign
git -C source status --porcelain           # must print nothing (frozen c617d9c)
nvidia-smi                                 # A100s 0/2/3/4; never GPU 1
PY=/data2/home/shenshan/.conda/envs/pycircuitsim/bin/python
setsid nohup $PY -u tools/train_queue.py --slots 1 --gpus 0 0 2 2 3 3 4 >> logs/train_queue.log 2>&1 < /dev/null &
setsid nohup $PY -u tools/eval_queue.py --par 8 --units 8 >> logs/eval_queue.log 2>&1 < /dev/null &
```

- **Training.** A `running` record whose trainer is gone is checked first. A
  validating bundle is marked complete. Otherwise its partial `_best.pt` is
  parked under `train_state/interrupted/`, because the trainer refuses to
  overwrite it, and the job is requeued.
- **Evaluation.** A `running` or `interrupted` unit with no live process is
  relaunched. `v710_regate.sh` skips every cell whose log already carries
  one valid `V710_DONE` with the same campaign digest. Tested in place on
  the finished `small_main_canary`: both arms exited 0, 10/10 cells were
  skipped, no log changed, and all 36 manifest digests were unchanged
  (`analysis/manifest_digests_before_resume.txt`).
- **Duplicates.** Each supervisor holds a `flock` on
  `{train,eval}_state/supervisor.lock`; a second copy exits.
- **A remaining `failed` or `needs_review` record** is a real failure, so
  the supervisor refuses to start. Inspect its log. If it records a
  shutdown death, move the record into the matching `interrupted/` folder
  and restart.
- **Status:** `tools/train_queue.py --status`, `tools/eval_queue.py --status`.
  The training status call reloads every complete bundle, which took over
  10 min on the saturated disk after the reboot. Reading the record JSONs
  is faster.
- **Watchdog (added 2026-12-10).** `tools/watchdog.sh` runs every 20 min
  from the user crontab (`13,33,53 * * * *`). It relaunches a dead
  supervisor with the commands above only when all of these hold: no
  supervisor process exists, the lock is free, the worktree is clean, no
  record needs diagnosis, and work remains. It logs to
  `logs/watchdog.log`. `pre_shutdown.sh` pauses it until the next boot.
  Tested: a killed eval supervisor was relaunched, and the new one adopted
  all six live units. To remove it:
  `crontab -l | grep -v v780_campaign/tools/watchdog.sh | crontab -`.

## Purge

Done 2026-12-09, ahead of the campaign: it touches nothing the campaign
reads, and the V7.7.9 purge was lost once when a session ended. Script:
`results/v780_campaign/tools/purge.sh`; the [changelog](../CHANGELOG.md#v780--encoderdecoder-merge-and-full-re-run)
lists what was deleted.
