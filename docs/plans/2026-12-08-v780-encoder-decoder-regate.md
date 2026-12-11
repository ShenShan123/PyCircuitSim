# V7.8.0 — encoder–decoder merge, full re-run and speed re-gate

Status: **merged to `main` at `c617d9c`.**
- The project moved to `/data3` on 2026-12-11. Evaluation resumed there at 13:13Z.
- GPU training waits for the next reboot, because GPU 2 has faulted again.
- The trainer resume is at `8bf8d88`, merged to `main` at `4f4c67f`; its CPU gate passes. After the reboot, the watchdog runs CUDA gates 1–3, then starts large and XL if they pass.

Started 2026-12-08.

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
| C2 | Train the encoder–decoder: 40 bundles (small to XL) in `checkpoints_ed/`, clean recipe, GPUs 0/3/4 (GPU 2 excluded, user 2026-12-11) | **2026-12-11 14:05Z: 18/40 done**: small 10/10, large 5/10, medium 4/10 (`tsmc6` nmos installed from the [move](#project-move-to-data3-2026-12-11)), and `tsmc12` medium pmos installed at 14:03Z. 22 remain: medium 6, large 5, XL 10. Medium uses the `c617d9c` trainer; large and XL use the resume trainer, after its CUDA gates. *Earlier status:* 15/40 done: small 10/10, large 5/10. No bundle has finished since 2026-12-10 05:54Z; the [2026-12-11 report](#progress-report-2026-12-11-0500z) lists the interruptions. After the reboot, 25 jobs remain: XL 10, large 5, medium 10, longest first (`tools/train_queue.py`). The trainer can only warm-start from weights, so every interrupted job restarts from scratch, with its partial files parked in `train_state/interrupted/`. Restarted jobs repeat their first epochs: in five XL restarts that were checked, the first 2–3 epoch losses match the earlier logs at the printed five decimals. Each ED trainer uses about 2.7 GB of GPU memory. The first start, at 03:22Z on 12-09, put two jobs on GPU 1, because CUDA's default index 0 is the Blackwell. Those jobs were killed after 3 min with nothing written, and slots now pin A100 UUIDs. Retrained small DirectNet and decoder-only (20 bundles) are kept as a cross-check. Seven medium decoder-only jobs were stopped when retraining ended |
| C3 | Evaluate, off and fast arms together: `r2` (DirectNet and decoder-only at all four sizes; 1,560 cells per arm), `ed` (small to XL; 780) and the `main` small cross-check (390) | **2026-12-11 13:13Z:** relaunched from `/data3`. About 20 in-flight cells were lost to the move. The relaunch skipped exactly the finished cells: medium clean 148/150, medium simple-v2 229/230, XL clean 11/150 and XL simple-v2 4/230, plus every fast-arm cell. *Earlier status:* 14/27 units done (`tools/eval_queue.py`): every small unit, the `r2` canaries at every size, and `r2` large clean and simple-v2. At the second shutdown, four `r2` units were still running their off arms (every fast arm is complete): XL clean 8/150 cells, XL simple-v2 4/230, medium clean 148/150, medium simple-v2 229/230. Nine ED units wait for bundles. A relaunched unit skips exactly its finished cells; this was verified at the first resume. Evaluation runs on CPU, so the GPU fault does not affect it. No cell finished after the first reboot shows an NGSPICE timeout or a reference error |
| C4 | Report: scoreboard, ED versus DO, arm comparison, retrained-versus-V7.7.2 cross-check. In the speed comparison, flag by start time every cell that ran while the data disk (`/dev/sdd`) was saturated after the reboot (about 95% busy from 2026-12-10 12:00Z; still 96% at 17:17Z, under 1% at 19:17Z, so treat 19:17Z as the end). The `r2` small simple-v2 cell-hour ratio is not a speed measurement: 217 of its 230 off-arm cells ran after the reboot, mostly during the saturation, while its fast arm ran before the shutdown | pending |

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

## Progress report (2026-12-11 05:00Z)

This report is interim and diagnostic. Fourteen of 27 units are complete, and
none of the encoder–decoder bundles have been evaluated beyond small. Numbers
come from `analysis/interim.py`. Its output is `interim.json`; the 07:20Z
output is kept as `interim_20261210T0720Z.json`.

**Interruptions since the last report:**

| When (UTC) | Event | Lost |
|---|---|---|
| 12-10 ~10:05Z | Server shutdown | 7 trainers: two large near epoch 170, five XL at up to epoch 60; 28 off-arm cells |
| 12-10 12:00–19:17Z | After the reboot, other users' jobs kept the data disk (`/dev/sdd`) about 95% busy | Inflated cell wall times; no timeouts |
| 12-10 14:10Z | GPU 2 fell off the bus, and new CUDA processes have failed box-wide since then | 2 XL trainers (1.7 h); no new training job could start |
| 12-11 ~05:40Z | Second server shutdown | 5 XL trainers at epochs 80–150, about 17 h each; about 20 running cells, 7 of them about 16 h old |

In total, about 160 trainer-hours were lost. The trainer has no full-state
resume, so any interruption costs a job's entire run.

**Training rate.** An XL encoder–decoder epoch takes about 11.5 min with two
jobs on a GPU, and 6.5 min with one. A run stops at epoch 300, or 80 epochs
after its best. All five XL jobs were still improving when killed:
`tsmc6` nmos last improved at epoch 144 of 150, and the other four at their
last printed epoch, 80–86. So one XL job needs at least 30 h, and two to a GPU
plausibly 45–55 h. With 25 jobs left on 7 slots, training needs about 4
uninterrupted days. The encoder–decoder XL evaluation then needs up to 2 more,
because its cells take up to 46 h.

**Two new units, fast arm against off arm.** Neither has pass/fail rows,
which the 07:20Z table shows as "—".

| Unit | Gate rows | Convergence flips | Median / max \|ΔNRMSE\| (pp) | Cell-hours off → fast |
|---|---:|---|---|---|
| `r2` large simple-v2 | 720 | 8 ERROR→ok, 5 ok→ERROR | 1e-5 / 1.96 | 167 → 26 (6.3×) |
| `r2` small simple-v2 | 720 | 8 ERROR→ok | 1e-5 / 0.44 | 132 → 17 (no speed claim: the off arm ran after the reboot) |

- **Large simple-v2: the fast arm newly fails five rows.** Decoder-only
  TSMC6 and TSMC7 `diode_load` fail `supply_down` and `supply_ramp`, and
  DirectNet TSMC12 `nand2` fails `input_b`. These are the first ok→ERROR
  flips outside the DirectNet TSMC6 opamp `transfer` cell, which was
  attributed to P4.
- **Rows the fast arm newly solves:**
  - Large: DirectNet TSMC6 `opamp_rejection` (4 analyses) and
    `beta_multiplier` `supply_down`; decoder-only `diode_load` `load_high`
    at TSMC6, TSMC7 and TSMC16.
  - Small: DirectNet TSMC12 `sram6t_modes` write margins, TSMC16
    `ota_5t_buffer` and TSMC5 `unity_gain_buffer` transfer; decoder-only
    TSMC5 `ldo_regulator` (4 analyses).
- **One-knob attribution is still pending** for every flip except the opamp
  `transfer` cell.
- The earlier units' rows and the retrained-versus-V7.7.2 cross-check are
  unchanged from the 07:20Z report.

**Resume after this shutdown.** It is automatic:

- `pre_shutdown.sh` stopped both supervisors at 04:40Z and paused the
  watchdog for the current boot only. Trainers and cells kept running until
  power-off.
- Within 20 min of the reboot, the crontab watchdog relaunches both
  supervisors. It does so only if the worktree is clean and no record needs
  diagnosis.
- Training uses `--gpus 0 0 2 2 3 3 4` if GPU 2 is a healthy A100 again, and
  `0 0 3 3 4 4` if not.
- **Training resumes with `--only medium`** (user decision, 2026-12-11).
  Large and XL wait for the resume-capable trainer described in
  [Trainer resume](#trainer-resume-user-decision-2026-12-11), because a job
  started on `c617d9c` can never be resumed. The watchdog counts only medium
  jobs toward "done" (`TRAIN_ONLY` in `tools/watchdog.sh`).
- Training is not relaunched while `nvidia-smi -L` reports a fault. In that
  case an admin must reset the GPU.
- Check progress with `tail logs/watchdog.log logs/*_queue.log`. The manual
  commands under "Resume after the shutdown" still work.

## Project move to `/data3` (2026-12-11)

The user moved the project from `/data2/home/shenshan/PyCircuitSim` to
`/data3/home/shenshan/PyCircuitSim`. The copy ran 11:43–12:40Z, and the originals
were deleted while every post-reboot process kept running, so those processes
wrote into deleted files from then on. Evidence and the tool backups are in
`results/v780_campaign/analysis/move_20261211/`.

- **Two paths stay real at `/data2` until the campaign ends.** Each eval unit's
  manifest records the *resolved* checkpoint directory and OSDI path, and a
  drifted manifest refuses to resume. The unfinished `r2` units pin these two
  paths, so both are byte-identical copies (`diff -r`):
  - `/data2/.../results/v771_r2_checkpoints`
  - `/data2/.../external_compact_models/bsim_cmg/build`

  `/data2/.../PDKs/TSMC*` link to `/data3`; the manifest stores PDK paths as
  relative keys. Do not put a symlink anywhere in a pinned path's ancestry.
- **Manifest gate** (`move_20261211/manifest_gate.txt`):
  - All 24 `r2` manifests regenerate byte-identically.
  - The 12 `main`/`ed` small manifests differ only in `checkpoint_dir`. Their
    units are complete and are never re-dispatched.
  - New ED units record `/data3` checkpoint paths.
- **Evaluation:**
  - The old tree was stopped at about 13:00Z: the supervisor and 32 processes,
    with about 20 in-flight cells lost.
  - It was relaunched from `/data3` at 13:13Z, and the skips matched the
    finished cells exactly (C3).
- **Training:**
  - Recreating the two live medium trainers' checkpoint directory at the old
    path let them finish.
  - `tsmc6` nmos ended at 13:04Z (early stop 126, selected 86). Its marker
    hashes, `training_commit` `c617d9c` and clean flag were verified, and its
    bundle and full log were installed on `/data3`. Its `/data3` record still
    says `running`; the next supervisor validates and settles it.
  - Three medium jobs that died of CUDA faults were parked in
    `train_state/interrupted/20261211T131500Z/` with notes:
    - `tsmc16` nmos and pmos: GPU 2 fell off the bus at 08:16Z.
    - `tsmc5` pmos: it had early-stopped at epoch 68, then its final test pass
      on GPU 3 raised `CUDA error: unknown error`.
- **GPU 2 fell off the bus again at about 08:16Z, and no new CUDA process can
  start anywhere on the box.** This was checked at 12:55Z. GPU work resumes
  only after a reboot or an admin GPU reset. GPU 2 is excluded for now (user).
- **Repairs:**
  - `git worktree repair` relinked every moved worktree.
  - `eval.sh`, `watchdog.sh`, `pre_shutdown.sh` and the crontab entry now use
    `/data3`.
  - The main checkout shows 282 mode-only changes (100644→100755) from the
    copy; content is unchanged and the frozen worktree is clean.

## Trainer resume: implemented 2026-12-11

Branch `feat/v780-trainer-resume`, commit `8bf8d88` (merged at `4f4c67f`),
worktree `results/v780_campaign/trainer_src`. It follows the design below, with three
additions:
- The state carries the exact `_best.pt` and `_norm.npz` bytes. The npz bytes
  embed write times, so restoring the bytes keeps the marker hashes true.
- Only the device-resident loader is resumable. A recreated `DataLoader` draws
  a worker seed from the CPU generator, which the uninterrupted run drew only
  at epoch 1. Campaign jobs force `BSIMAR_LOADER=device`.
- `main.py`'s pre-flight lets `--train-resume` past an existing partial bundle.

| Gate | Result |
|---|---|
| 4 (collected CPU test) | `tests/test_trainer_resume.py`, 8 passed. Removing the RNG restore or the `_best.pt` restore fails it. Full suite: 1,430 passed once the gitignored OSDI and TSMC links exist in the worktree |
| 1–3 (CUDA) | Scripted in `analysis/trainer_resume/cuda_gates.py`. The runs are ED small, tsmc5 nmos, the campaign command at 8 epochs and 500k rows, two per GPU. Cases: control ×2, the frozen `c617d9c` trainer, a SIGKILL mid-epoch, an in-process SIGKILL between a best save and its state write (`gate_hook.py`), and both in one run. Each resumed bundle must also load in the frozen `c617d9c` runtime; a resumed CPU bundle does. A CUDA fault, an OOM or a mistimed kill yields no verdict and the gate reruns; after three such runs the watchdog alerts. The watchdog launches the gate on the GPU-4 A100, by UUID, once CUDA works. On PASS it trains `--only medium large xl`; on FAIL it alerts and holds large and XL. The CPU smoke (`--smoke-cpu`, real dataset at 20k rows) passed every case |

Queue wiring (`tools/train_queue.py`, backup in `analysis/trainer_resume/`):
- Large and XL run from `trainer_src` with `BSIMAR_LOADER=device`.
- `validate()` accepts `c617d9c` or `8bf8d88` against the one dataset commit.
- An interrupted resumable job keeps its bundle and relaunches with `--resume`.
- A trainer that exits with a CUDA-fault signature in its log is recorded as
  `interrupted`, not `failed`. The signature check flagged all three of
  today's faults. The watchdog then waits for CUDA and relaunches it, with no
  manual parking.
- GPU slots name the three healthy A100s by UUID (`watchdog.sh`), because
  indices shift if GPU 2 drops out of the PCI scan.
- `/data2/home/shenshan/PyCircuitSim/README.md` marks that tree as
  load-bearing.

## Schedule (2026-12-11 13:30Z)

1. **Until the shutdown, expected around 2026-12-12 05:00Z (user): CPU only.**
   - Evaluation runs: the four unfinished `r2` units. Cells still running at
     the shutdown are rerun after it; XL cells take up to 46 h.
   - `tools/pre_shutdown.sh` runs at 04:00Z via `at` job 8. Cancel it with
     `atrm 8` if the shutdown moves. It stops the supervisors and pauses the
     watchdog for this boot only, so if the shutdown is late, no new eval unit
     starts.
   - Done at 14:03Z: the `tsmc12` medium pmos bundle is installed.
2. **After the reboot (automatic, within 20 min):**
   - The watchdog relaunches evaluation and the medium supervisor (6 jobs,
     about 5 h, GPUs 0/3/4 two per GPU).
   - It runs the CUDA gates on GPU 4 alongside (well under 1 h).
3. **When the medium supervisor exits and the gates passed:**
   - The watchdog relaunches training with large (5) and XL (10). At two jobs
     per GPU that is about 4 days.
   - The ED medium, large and XL eval units start as each size completes. ED
     XL cells take up to 46 h.

## Trainer resume (user decision 2026-12-11)

Add a full-state resume to the trainer. Large and XL encoder–decoder jobs
train with it, and the evaluation runtime stays at `c617d9c`. The default
manifest path binds only the dataset commit, so bundles from the new
training commit evaluate unchanged. Each bundle's marker keeps its own
training commit.

**Design** (`_train_loop`, `neural_network/cli/train.py --resume`):

- Write `{prefix}_resume.pt` after every epoch, through a temp file and
  `os.replace`. It holds:
  - the model, optimizer (fused AdamW), scheduler and EMA `AveragedModel`
    states;
  - the best weights and the normalization statistics;
  - `best_val`, `selected_epoch`, `bad`, epoch and accumulated wall time;
  - the loader kind;
  - the CPU and CUDA RNG states.
- On resume:
  - Refuse unless commit, dirty flag, seed, dataset SHA-256,
    `split_order_sha256` and the training arguments all match.
  - Force the saved loader kind. Otherwise free GPU memory can pick a
    different loader, which shuffles from a different RNG.
  - Rewrite `_best.pt` and the normalization file from the resume state.
    `_best.pt` is written non-atomically, before the resume file.
  - Restore the RNG last.
  - Record every resume in the completion marker.
  - Delete the resume file after completion.
- Refuse `--resume` in modes that are not gated: SWA, epoch snapshots and
  the worst-group loss.

**Gates**, on CUDA with the encoder–decoder, EMA and the device loader, at the
exact commit the campaign trains at:

1. **Control:** two uninterrupted runs are bit-identical. Two decoder-only
   retrains have not been.
2. **Neutrality:** the new trainer, never interrupted, matches the
   `c617d9c` trainer.
3. **Resume:** `SIGKILL` mid-epoch, between a best save and the state write,
   and twice in one run; each final `_best.pt` hash equals the
   uninterrupted run's.
4. **Collected test:** a CPU test of the same logic.

Build in a fresh worktree on a branch, because the main checkout's mode bits
would record `training_dirty: true`.

**Campaign wiring:**

- Split `tools/train_queue.py` so trainer code comes from the new worktree,
  while data and checkpoints stay under `source/`.
- `validate()` accepts the two training commits against the one dataset
  commit.
- `interrupted()` keeps `{stem}_*` and relaunches with `--resume` when a
  resume file exists.

**Verified 2026-12-11:**

- `_full_terminal_dataset_provenance` accepts a dataset from any clean
  commit.
- `v710_regate_manifest.py` hashes only the explicit `_best.pt`,
  `_norm.npz` and `_best.pt.complete` names.
- The runtime resolver in `pycircuitsim/parser.py` builds explicit
  `_best.pt` paths and never globs.

So a `_resume.pt` file is never read by evaluation.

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
bash /data3/home/shenshan/PyCircuitSim/results/v780_campaign/tools/pre_shutdown.sh
```

Otherwise a worker that dies before its supervisor gets recorded at
shutdown. Signal deaths (exit −15/−9, 143/137) are already read as
interruptions, not failures.

After the reboot:

```bash
cd /data3/home/shenshan/PyCircuitSim/results/v780_campaign   # moved 2026-12-11
git -C source status --porcelain           # must print nothing (frozen c617d9c)
nvidia-smi                                 # A100s 0/3/4; never GPU 1 or 2
PY=/data2/home/shenshan/.conda/envs/pycircuitsim/bin/python
setsid nohup $PY -u tools/train_queue.py --slots 1 --gpus 0 0 3 3 4 4 --only medium >> logs/train_queue.log 2>&1 < /dev/null &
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
