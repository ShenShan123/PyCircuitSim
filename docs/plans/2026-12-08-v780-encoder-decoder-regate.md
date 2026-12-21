# V7.8.0 — encoder–decoder merge, full re-run and speed re-gate

Status: **merged to `main` at `c617d9c`; campaign complete (2026-12-19).** Training is
complete, 36/36 bundles, all in `released_checkpoints/v780_ed` (user).
Evaluation finished 27/27 at 2026-12-19 14:52Z and the C4 report is
[`v780-evaluation.md`](../accuracy/v780-evaluation.md);
see [Restart 2026-12-18 and C4 attribution](#restart-2026-12-18-and-c4-attribution). `tsmc16` XL
nmos is scored at seed 43, whose best validation loss beat seed 42's. Replace a
status cell when it changes; do not append "Earlier status" chains. History
sections were compressed on 2026-12-16; the full text is at `47b8240`.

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
  V7.7.2 bundles are scored as a distinct evaluation arm (dataset source
  `6be8334`, runtime `c617d9c`) from their pinned `/data2` copy; a tracked
  copy is in `released_checkpoints/v772_r2`. Only the encoder–decoder, whose
  October bundles were purged, is trained.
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
| BSIM-AR flags-off catalog | Against V7.7.8, TSMC5 small, the six cases of the DirectNet check: all 16 archives byte-identical and all 21 gate rows equal, including two ERROR rows. This closes the V7.7.9 "DirectNet only" item |

The evidence directory `results/v780_work/` was deleted on 2026-12-16.

## Campaign

Runtime: the V7.8.0 commit `c617d9c`, frozen worktree
`results/v780_campaign/source`; tools, job lists, state and logs in
`results/v780_campaign/`. Encoder–decoder data, training and evaluation run
there. DirectNet and decoder-only use the V7.7.2 bundles as a distinct
evaluation arm.

Why the V7.7.2 bundles (verified 2026-12-09; probe evidence deleted on
2026-12-16):

- Retrained small bundles reproduced them: DirectNet 10/10 and decoder-only
  8/10 have bit-identical weights and normalization. The configuration
  sidecar only gains `architecture` and `parameter_count`. Two decoder-only
  weight sets differ, probably from nondeterministic GPU kernels or the
  Blackwell (GPU1), which trained 13 of the 80 V7.7.2 bundles.
- All 80 V7.7.2 bundles load at `c617d9c`; the distinct-arm manifest
  builds at every size.
- One canary cell per family, run through that arm, gives gate rows
  identical to the retrained bundles' (12/12, apart from the manifest
  digest).

| Step | What | Status |
|---|---|---|
| C1 | Regenerate the 10 canonical datasets (`main.py data`); compare arrays against `results/v771_r2_data` | done 2026-12-09: all 36 sample arrays of every dataset bit-identical; only 5 provenance arrays differ (command, release, commit, modelcard text hashes, and the unused class name `drain_origin`) |
| C2 | Train the encoder–decoder: 40 bundles (small to XL) in `checkpoints_ed/`, clean recipe, GPUs 0/3/4 by A100 UUID (GPU 2 excluded, user 2026-12-11 and 2026-12-14; CUDA's default index 0 is the Blackwell). TSMC7 large and XL are skipped (user, 2026-12-14), so 36 bundles | **2026-12-16 03:10Z: 29/36 done; six trainers run and one is queued.** Four XL bundles finished before the reboot, each after 300 epochs: `tsmc12` pmos, `tsmc5` nmos and pmos, and `tsmc16` pmos. After the 01:53Z reboot every interrupted job resumed: XL nmos `tsmc6` after epoch 140, `tsmc12` after 247 and `tsmc16` (seed 43) after 96. XL `tsmc6` pmos and large pmos `tsmc12` and `tsmc16` started fresh, and large `tsmc6` pmos waits for a slot. Training should end about 12-17 15:00–19:00Z; see [Restart 2026-12-16](#restart-2026-12-16). Retrained small DirectNet and decoder-only (20 bundles) are kept as a cross-check |
| C3 | Evaluate, off and fast arms together: `r2` (DirectNet and decoder-only at all four sizes; 1,560 cells per arm), `ed` (small to XL; 780, now 702 without TSMC7 large and XL) and the `main` small cross-check (390) | **done 2026-12-19 14:52Z: 27/27 units, both arms.** Report: [`v780-evaluation.md`](../accuracy/v780-evaluation.md) |
| C4 | Report: scoreboard, ED versus DO, arm comparison, retrained-versus-V7.7.2 cross-check. In the speed comparison, flag by start time every cell that ran while the data disk (`/dev/sdd`) was saturated after the reboot (about 95% busy from 2026-12-10 12:00Z; still 96% at 17:17Z, under 1% at 19:17Z, so treat 19:17Z as the end). The `r2` small diagnostic cell-hour ratio is not a speed measurement: 217 of its 230 off-arm cells ran after the reboot, mostly during the saturation, while its fast arm ran before the shutdown. The same holds for `ed` medium gate and diagnostic and `r2` medium gate and diagnostic units: their fast arms ran before the 12-12 crash and their off arms after it, at load about 95. `ed` large and XL cover four technologies against `r2`'s five, so compare families on the common technologies and rescale any total. Do not rerun `analysis/interim.py` as it stands ([Restart and decisions](#restart-2026-12-13-and-decisions-2026-12-14)) | **done 2026-12-19: scored report [`v780-evaluation.md`](../accuracy/v780-evaluation.md)** (`analysis/c4_report.py`). Attribution: 87 flipped rows in batches b1–b3 (b4, `ed` XL gate collection, has none); every control bit-identical; P4 sole cause of 32 and involved in 68, P3 alone 10, P2 alone 5; three cells resolved by knob pairs; AR-M TSMC5 `opamp_rejection` (4 rows) needs three or more knobs. Concurrent per-cell speed pairs exist only for `ed` large diagnostic (4 cells) and three `ed` canaries; ED-XL rows differ from October only in TSMC16 (seed-43 nmos) |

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

## Closeout (2026-12-19, user)

- **Score of record:** V7.8.0 replaces V7.7.6. Both qualification reports render from
  the `r2` gate collection (four per-size units, `--campaign v780_r2`). Only
  the SRAM read SNM metrics change; see the
  [changelog](../CHANGELOG.md#2026-12-19--v780-report-promotion).
- **No three-knob reruns.** AR-M TSMC5 `opamp_rejection` stays
  `interaction (3+ knobs)`.
- **Both campaign cron entries are removed** (`tools/watchdog.sh` and
  `analysis/knob_attr_c4/watchdog.sh`); nothing in the campaign runs anymore.

## Restart 2026-12-18 and C4 attribution

- **Clean reboot.** The host shut down at 10:01Z and booted at 10:09Z. The
  crontab watchdog relaunched the evaluation supervisor at 10:13Z with
  23/27 units complete. The four `ed` large and XL gate and diagnostic units
  resumed: finished cells were skipped and in-flight cells restarted from
  zero. Those were mostly ring-oscillator and SRAM cells, about 2.3 h into
  their run. The A100 that kept faulting (the old index 2) is no longer on
  the bus, so `nvidia-smi` lists four GPUs; training needs none.
- **C4 attribution (user, 2026-12-18): one-knob reruns of every convergence
  flip**, then the C4 report at 27/27. Tools are in
  `results/v780_campaign/analysis/knob_attr_c4/`:
  - `run.py` freezes a batch's flipped rows (`flips.jsonl`) at first run.
    Each (family, arm, cell) gets its own output root with a one-line job
    file, so no manifest covers more than one cell. Tasks run longest-first
    (V7.7.6 cell time), 24 at a time, at `nice 15` (scored units run at 10).
    The driver is idempotent: rerunning it resumes the batch.
  - Arms: controls `off` and `all` on every cell, repeated as `off_rep2` and
    `all_rep2` on OMP>1 cells, plus the single knobs P2, P4, P5-lagged and
    P5-bypass. P3 runs only on decoder-only cells: the AR cache exists only
    in the decoder-only transformer and is pinned inert on the
    encoder–decoder. `attr_eval.sh` is a private copy of `tools/eval.sh`.
    A rerun manifest differs from its unit's only in the bundle subset, the
    job fields and exactly one `runtime_knobs` entry (checked on an `ed` P4
    root).
  - The verdicts were fixed before any result was read
    (`attribute.py`): `control failed` (a rerun control differs in
    ERROR-ness from the unit), one knob, several knobs each sufficient, or
    `interaction` (no single knob is sufficient; combinations need a user
    decision).
  - Batch 1 started at 12:21Z: the 23 complete units, 78 rows, 45 cells,
    293 reruns and about 318 estimated cell-hours, an upper bound because
    the `ed` cells are estimated from decoder-only times. **The C4 speed
    section must flag every `ed` large and XL cell that ran from 12:21Z
    until batch 1 ends** as running beside the reruns.
  - `watchdog.sh` there resumes any driver after a reboot and chains them:
    batch 2 (`ed` large and XL diagnostics) once both units are complete,
    batch 3 (`ed` large gate collection) once it is complete, batch 4 (`ed` XL
    gate collection) at 27/27, and after each batch `pairs.py` on its `interaction`
    cells. It runs from the user crontab at minutes 7, 27 and 47
    (user, 2026-12-18).
- **Batch 1 result (12:21:35Z–18:29:25Z; 293/293 collected).** Every rerun
  control equals its unit row in status, error kind and metrics on all 78
  rows, so the flips are deterministic. Verdicts: P4 alone 24, P3 alone 10,
  P2 alone 5, several single knobs each sufficient 32 (P2+P4 20, P2+P3+P4
  9, P3+P4 3), `interaction` 7, `control failed` 0. P5-lagged and P5-bypass
  are never sufficient alone; both act only inside a transient march, and
  nearly every flip is a DC sweep or operating point.
- **Interaction follow-up (user, 2026-12-19): every knob pair** on the four
  `interaction` cells, 36 reruns (`main` AR-S TSMC12 `beta_multiplier`,
  `r2` AR-XL TSMC5 `ota_5t_buffer`, DN-M TSMC16 `beta_multiplier`, AR-M
  TSMC5 `opamp_rejection`). A flip that no pair reproduces stays
  `interaction (3+ knobs)`.
- **Evaluation 25/27 at 03:50Z (12-19).** `ed` large diagnostics finished at
  12-18 19:32Z and XL diagnostics at 12-19 02:55Z. Only the two gate units
  remain, and their `off` arms set the pace: large at 59/60 cells, XL at
  6/60 (ring-oscillator cells). `ed` large gate collection finished at 05:12Z
  (26/27); XL gate collection's `off` arm is at 8/60.

## Training complete (2026-12-18)

The last seven encoder–decoder bundles finished without a reboot or CUDA
fault. Each was copied to `released_checkpoints/v780_ed`, checked against
its marker's SHA-256 and pushed as it finished (user, 2026-12-16 and
2026-12-17). All run at `8bf8d88`, seed 42 except `tsmc16` XL nmos.

| Bundle | Completed (UTC) | Epochs run | Selected epoch | Best val | Release commit |
|---|---|---:|---:|---:|---|
| XL `tsmc12` nmos | 12-16 15:35Z | 300 | 275 | 0.00274 | `e7417af` |
| XL `tsmc6` nmos | 12-17 04:08Z | 300 | 274 | 0.00211 | `3fd87e4` |
| large `tsmc16` pmos | 12-17 08:08Z | 202 (early stop) | 122 | 0.00389 | `1a5445d` |
| large `tsmc12` pmos | 12-17 18:34Z | 300 | 271 | 0.00387 | `161ee34` |
| XL `tsmc6` pmos | 12-17 20:39Z | 296 (early stop) | 216 | 0.00372 | `4b8bacf` |
| large `tsmc6` pmos | 12-18 07:36Z | 295 (early stop) | 215 | 0.00489 | `133407b` |
| XL `tsmc16` nmos (seed 43) | 12-18 07:50Z | 300 | 238 | 0.00243 | `ed2eea9` |

- **Seed rule resolved.** Seed 43 ended at 0.00243, below seed 42's
  0.002902, so seed 43 is scored and the parked seed-42 bundle stays in
  `train_state/superseded/`.
- **Evaluation.** The `ed` large units dispatched at 07:37Z and the XL units
  at 07:51Z. The large canary completed at 07:45Z (4/4 cells pass in both
  arms), and the interim report was regenerated at 22/27 (`778dc2e`).
- Shared GPUs slowed the tail: XL `tsmc16` nmos averaged 840 s per epoch and
  XL `tsmc6` pmos 515 s.

## Restart (2026-12-16)

- **Reboot.** The previous boot ended at 2026-12-16 01:49Z, and the box was
  up at 01:53Z (`uptime`; `journalctl` and `ls` now print CST, UTC−6). GPU 2
  is back on the bus and idle, and CUDA works again. The watchdog relaunched
  both supervisors at 02:13Z.
- **Before the reboot**, the stopped supervisor's live trainers finished four
  XL bundles. Each ran 300 epochs, resumed twice and validated at `8bf8d88`,
  clean:

  | XL bundle | Completed (UTC) | Selected epoch | Best val |
  |---|---|---:|---:|
  | `tsmc12` pmos | 12-15 18:31Z | 229 | 0.00153 |
  | `tsmc5` nmos | 12-15 22:33Z | 269 | 0.00477 |
  | `tsmc5` pmos | 12-15 23:15Z | 268 | 0.00147 |
  | `tsmc16` pmos | 12-16 00:01Z | 276 | 0.00235 |

- **The reboot cost no training.** `tsmc16` XL nmos (seed 43) was the only
  live trainer, and it resumed after epoch 96. XL `tsmc12` nmos resumed after
  epoch 247, its state at the 12-15 fault, and XL `tsmc6` nmos after 140.
- **The `FIRST` order held.**
  - XL `tsmc6` pmos (fresh) and nmos (`--resume`) took GPU 0's two slots at
    02:16–02:17Z.
  - XL `tsmc12` and `tsmc16` nmos took GPU 3.
  - Large `tsmc12` and `tsmc16` pmos took GPU 4.
  - Large `tsmc6` pmos has no record yet; it takes the first free slot.
- **Checks.** `atq` is empty, and `source` and `trainer_src` are clean.
  Evaluation is at 21/27, unchanged since the interim report's 12-14 22:11Z
  stamp, so the report was not regenerated. Its six `ed` large and XL units
  wait for bundles.
- **Another user's launcher** (`--gpu-ids 0,1`) started at 02:08Z and had no
  process on a GPU at 03:10Z. If it lands on GPU 0, the `tsmc6` XL jobs slow
  down; sharing GPU 3 on 12-15 cost 15–25% per epoch.

**State at 03:10Z**, from the resume files. Rates in this boot: XL on GPU 0
9–9.5 min per epoch, XL on GPU 3 10–12 min, large on GPU 4 5.7 min. The
five finished large bundles early-stopped at epochs 106–153 (selected 26–73),
which sets the large ranges. Large `tsmc6` pmos starts when seed 43 frees its
slot, or at about 12:00Z if seed 43 keeps training. The four XL bundles that
finished before the reboot match their markers' `_best.pt`, normalization and
configuration SHA-256 (checked at 03:20Z; `validate()` does not hash them).

| Job | GPU | Epoch | Best epoch (val) | Ends at epoch | Expected end (UTC) |
|---|---|---:|---|---|---|
| XL `tsmc6` pmos | 0 | 5 | 4 (0.01448) | up to 300 | 12-17 15:00–19:00Z |
| XL `tsmc6` nmos | 0 | 145 | 144 (0.00254) | 224–300 | 12-16 15:00Z to 12-17 04:00Z |
| XL `tsmc12` nmos | 3 | 251 | 250 (0.00276) | 300 | 12-16 11:00–13:00Z |
| XL `tsmc16` nmos (seed 43) | 3 | 100 | 53 (0.00301) | 133–300 | 12-16 about 09:00Z without a new best |
| large `tsmc12` pmos | 4 | 8 | 8 (0.00746) | 106–153 (up to 300) | 12-16 12:00–17:00Z (12-17 07:00Z at 300) |
| large `tsmc16` pmos | 4 | 8 | 8 (0.00770) | 106–153 (up to 300) | 12-16 12:00–17:00Z (12-17 07:00Z at 300) |
| large `tsmc6` pmos | — | queued | — | 106–153 (up to 300) | 12-16 19:00Z to 12-17 01:30Z (12-17 13:30Z at 300) |

**State at 12:59Z** (last logged epoch; best epoch and val). No job has
finished since 03:10Z, so `released_checkpoints/v780_ed` still holds all 29
complete bundles and evaluation is still 21/27.

| Job | Logged epoch | Best epoch (val) |
|---|---:|---|
| XL `tsmc6` pmos | 53 | 53 (0.00469) |
| XL `tsmc6` nmos | 210 | 206 (0.00225) |
| XL `tsmc12` nmos | 280 | 275 (0.00274) |
| XL `tsmc16` nmos (seed 43) | 136 | 136 (0.00282) |
| large `tsmc12` pmos | 72 | 72 (0.00421) |
| large `tsmc16` pmos | 72 | 72 (0.00405) |

- Seed 43 broke its plateau: 0.00282 at epoch 136 is below seed 42's
  0.002902, so it no longer early-stops near epoch 133. Under the rule below,
  seed 43 is scored unless its final best rises above seed 42's, which a best
  value cannot do. No swap is needed.
- Every campaign GPU is now shared with other users' jobs (12:59Z
  `nvidia-smi`): a vLLM engine on GPU 0 (24.6 GB) and GPU 3 (20.6 GB), a
  32 GB training run on GPU 4, and small jobs on GPUs 0, 3 and 4. XL `tsmc6`
  pmos averaged about 12 min per epoch instead of 9.5, and the large pmos jobs
  reached only epoch 72, so the 12-17 estimate below slips.

**Estimate.** This replaces the 12-15 simulation, which assumed that four
short XL tails still competed for slots.

- XL `tsmc6` pmos is the critical path. Every XL pmos job so far ran the
  full 300 epochs, selecting epochs 229–276.
- It runs paired at about 9.5 min per epoch until XL `tsmc6` nmos ends. It
  then runs alone at about 6.5 min, the 12-11 measurement.
- That gives 12-17 about 15:00Z if `tsmc6` nmos stops at epoch 224, and
  about 18:40Z if it runs to 300. Both assume no interruption and an
  unshared GPU 0.
- The `ed` large units can start when large `tsmc6` pmos finishes, and the
  `ed` XL units after XL `tsmc6` pmos.

**Decision (user, 2026-12-16 03:40Z): which `tsmc16` XL nmos bundle is scored.**

- Seed 43 trains until it stops. If its final `best_validation_loss` is above
  seed 42's 0.002902114…, seed 42 is restored and scored, and seed 43 is
  parked. Otherwise seed 43 is scored.
- The swap follows the seed-42 `NOTE.txt`:
  - Park the four seed-43 files, its record and its log in
    `train_state/superseded/`, with `SHA256SUMS`.
  - Move the seed-42 files back.
  - Delete the `SEEDS` entry, after a backup.
  - The live supervisor needs no restart, because it validates complete
    records only at startup.
- Do not edit `SEEDS` before seed 43 stops. A relaunch would resume its
  seed-43 state with `--seed 42`, the trainer would refuse, and the `failed`
  record would stop the queue.

The evidence at the time of the decision:

- Seed 43's best is val 0.00301 at epoch 53, with nothing better through
  epoch 100. Without a new best it early-stops at epoch 133, about 09:00Z.
- The parked seed-42 bundle has best val 0.00290 at epoch 42; that run
  stopped at epoch 122.
- Both runs record the same `split_order_sha256` (`1ae6a7fb…`), so they share
  one validation set and their losses compare directly.
- This is the "seed 43 plateaus too" case the 12-14 decision left open.
  Counter-evidence: XL `tsmc6` nmos set its best at epoch 55, then broke its
  plateau at epochs 118, 140 and 144.
- It has not plateaued for certain: 47 bad epochs so far, while XL `tsmc6`
  nmos found a new best after 63. Its completion marker, written when it
  stops, allows a fuller comparison than validation loss alone.
- The choice must be made before the `ed` XL units dispatch, because their
  manifest hashes the installed bundle. Those units also wait for XL `tsmc6`
  pmos.
- **If nothing acts, seed 43 is scored.** `train_queue.py` validates it
  against `SEEDS` and records it complete. `eval_queue.py` `ready()` checks
  only the record status, so the `ed` XL units dispatch on their own once XL
  `tsmc6` pmos completes. The swap must therefore land before then.

**Checkpoints in Git (user, 2026-12-16).** The user chose to push the
bundles to the public repository after being told that the weights are
trained on TSMC modelcards, which stay out of Git, and that the README and
`.gitignore` excluded checkpoints.

- [`released_checkpoints/`](../../released_checkpoints/README.md) holds
  copies, not moves or links, so no campaign path or manifest changes:
  - `v772_r2/`: the 80 V7.7.2 bundles from `results/v771_r2_checkpoints`
    (989 MB).
  - `v780_ed/`: the 29 encoder–decoder bundles complete at 03:30Z (423 MB).
- Only bundles with a completion marker were copied, and every copied file
  matches its marker's SHA-256. Each directory has `SHA256SUMS`.
- `.gitignore` re-includes only `released_checkpoints/` bundle files.
- The seven unfinished `ed` bundles, including the `tsmc16` XL nmos seed
  choice, are added as they complete.

## Restart (2026-12-15) and another GPU 2 fault

- Two reboots, at 08:26Z and 08:58Z; the watchdog relaunched at 09:14Z, and
  five XL jobs resumed from `_resume.pt` after epochs 216–225.
- GPU 2 fell off the bus again by 14:15Z, and every new CUDA process failed
  box-wide. XL `tsmc12` nmos died at epoch 247 (no finished epoch lost). A
  CUDA-fault `interrupted` record sets the supervisor's stop flag, and the
  watchdog's `cuda_ok` probe blocked any relaunch until the reboot.
- **`tsmc6` XL first (user, 15:00Z).** `FIRST` in `tools/train_queue.py`
  sorts XL `tsmc6` pmos, then nmos, ahead of the size order (backup:
  `analysis/queue_tsmc6_first_20261215/`); the next supervisor applied it.
- Another user's vLLM job on GPU 3 slowed its two trainers by 15–25% per
  epoch.

## Restart (2026-12-13) and decisions (2026-12-14)

- **The box crashed** at 2026-12-12 10:42:53Z (no shutdown record) and booted
  at 2026-12-13 10:13Z; about 23.5 h were lost. The six XL jobs resumed from
  `_resume.pt` after epochs 7–21, the resume trainer's first real use.
- **Log birth times are unusable.** The move reset each copied log's birth
  time to the copy time (2026-12-11 about 11:58Z), later than its mtime.
  `analysis/interim.py` measures cell time as birth to mtime, so it would sum
  negative durations; it also points at the `/data2` stub and overwrites
  `interim.json`. Pre-move cell-hours survive only in `interim.json`
  (12-11 05:00Z) and `interim_20261210T0720Z.json`.
- **Skip TSMC7 large and XL** (user, 2026-12-14), because TSMC7 repeats the
  TSMC6 dataset ([Restart 2026-12-12](#restart-2026-12-12)). TSMC7 small and
  medium stay. Training: 40 bundles become 36. `ed` evaluation: 780 cells per
  arm become 702.
  - Wiring (backups in `analysis/skip_tsmc7_20261214/`): `train_queue.py` has
    a `SKIPPED` set; `eval_queue.py` `ready()` ignores TSMC7 at large and XL;
    `watchdog.sh` counts 8 jobs at large and XL; the TSMC7 lines were deleted
    from `job_lists/ed_{large,xl}`. **Rerunning `prep_jobs.py` would restore
    them.**
  - A 4-technology `ed` medium canary probe gave dispatch rc 0 and
    `--require-manifest` collect rc 0, with `source` clean.
- **GPU 2 stays excluded**, even when visible and idle.
- **Retrain `tsmc16` XL nmos with seed 43** (user), nmos only, a deviation
  from the clean recipe for one bundle. Its seed-42 run early-stopped at
  epoch 122 and selected epoch 42 (best val 0.002902). Its four bundle files,
  record and log are parked intact in
  `train_state/superseded/20261214T0710Z_seed42/`, with `SHA256SUMS` and a
  restore note; the pre-crash log part is in
  `train_state/interrupted/20261213T103409Z/`. `train_queue.py` has a `SEEDS`
  map used by both the command and `validate()` (backup:
  `analysis/retrain_tsmc16_xl_nmos_20261214/`). Which bundle is scored is
  decided in [Restart 2026-12-16](#restart-2026-12-16).
- **`tsmc6` XL nmos retrain: ordered, then cancelled** (user, 2026-12-15),
  after its seed-42 run set a new best at epoch 118. No `SEEDS` entry.
- **Interim accuracy report**, regenerated whenever evaluation progresses:
  [`v780-evaluation.md`](../accuracy/v780-evaluation.md), written by
  `analysis/accuracy_report.py` from completed units only. It departs from the
  one-complete-pass rule until C4, and its index row lives in the template
  `scripts/accuracy_doc_templates/README.md.in`.

## Restart (2026-12-12)

- **The shutdown came early** (03:09Z, booted 03:12Z), so `at` job 8 fired
  after the reboot and stopped both new supervisors at 04:00Z. **When a
  shutdown comes before its `at` job, `atrm` the job after the reboot.**
- **`nvidia-smi -L` never detected the fault.** From 12-11 14:13Z to the
  reboot, 39 medium launches died at CUDA init and the CUDA gates used up
  their three no-verdict runs. The watchdog's `cuda_ok` now initializes CUDA,
  as a trainer does, on the three slot A100s by UUID (backup:
  `analysis/restart_20261212/watchdog_before.sh`).
- **CUDA gates 1–3 passed at 06:00Z** (`analysis/trainer_resume/cuda_gate/verdict.json`):
  every case, including three kill cases, ends on the same `_best.pt`, and
  every bundle loads in the frozen runtime. Large and XL then train with
  `--only medium large xl`.
- **TSMC6 and TSMC7 are one dataset.** `tsmc6_dnf_{nmos,pmos}.npz` and
  `tsmc7_dnf_{nmos,pmos}.npz` share 37 of 41 npz members by CRC; only the
  tech name, modelcard hashes, manifest and generator command differ. The ED
  small bundles have bit-identical weights. C4 should treat their rows as one
  measurement, not two.

## Progress report (2026-12-11 05:00Z)

Four interruptions (two shutdowns, a disk saturation and the first GPU 2
fault) cost about 160 trainer-hours before the resume trainer existed. The
fast-arm convergence flips of the units then complete are now in
[`v780-evaluation.md`](../accuracy/v780-evaluation.md); one-knob attribution
of every flip except the opamp `transfer` cell is still pending, a C4 input.

## Project move to `/data3` (2026-12-11)

The user moved the project from `/data2/home/shenshan/PyCircuitSim` to
`/data3/home/shenshan/PyCircuitSim` (copy 11:43–12:40Z) while processes kept
running. Evidence and tool backups: `results/v780_campaign/analysis/move_20261211/`.

- **Two paths stay real at `/data2` until the campaign ends.** Each eval unit's
  manifest records the *resolved* checkpoint directory and OSDI path, and a
  drifted manifest refuses to resume. Both are byte-identical copies:
  - `/data2/.../results/v771_r2_checkpoints`
  - `/data2/.../external_compact_models/bsim_cmg/build`

  `/data2/.../PDKs/TSMC*` link to `/data3`; the manifest stores PDK paths as
  relative keys. Do not put a symlink anywhere in a pinned path's ancestry.
  `/data2/home/shenshan/PyCircuitSim/README.md` marks that tree as
  load-bearing.
- **Manifest gate** (`move_20261211/manifest_gate.txt`): all 24 `r2` manifests
  regenerate byte-identically; the 12 `main`/`ed` small manifests differ only
  in `checkpoint_dir`, and those units are complete and never re-dispatched.
- **Repairs.** `git worktree repair` relinked every moved worktree; `eval.sh`,
  `watchdog.sh`, `pre_shutdown.sh` and the crontab use `/data3`. The main
  checkout shows mode-only changes (100644→100755) from the copy; commit with
  `git -c core.fileMode=false`.

## Trainer resume: implemented 2026-12-11

Branch `feat/v780-trainer-resume`, commit `8bf8d88` (merged at `4f4c67f`),
worktree `results/v780_campaign/trainer_src`.

| Gate | Result |
|---|---|
| 4 (collected CPU test) | `tests/test_trainer_resume.py`, 8 passed; removing the RNG restore or the `_best.pt` restore fails it |
| 1–3 (CUDA) | **PASS 2026-12-12 06:00Z** on the GPU-4 A100, scripted in `analysis/trainer_resume/cuda_gates.py`: control ×2, the frozen `c617d9c` trainer, a SIGKILL mid-epoch, a SIGKILL between a best save and its state write, and both in one run |

Queue wiring (`tools/train_queue.py`): large and XL run from `trainer_src`
with `BSIMAR_LOADER=device`; `validate()` accepts `c617d9c` or `8bf8d88`
against the one dataset commit; an interrupted resumable job keeps its bundle
and relaunches with `--resume`; a trainer that exits with a CUDA-fault
signature is recorded `interrupted`, not `failed`; GPU slots name the A100s by
UUID.

## Trainer resume (user decision 2026-12-11)

Large and XL encoder–decoder jobs train with a full-state resume; the
evaluation runtime stays at `c617d9c`, and each bundle's marker keeps its own
training commit.

- `{prefix}_resume.pt` holds the model, optimizer, scheduler and EMA states,
  the exact `_best.pt` and `_norm.npz` bytes, the selection counters, the
  loader kind and every RNG state. It is written through a temp file and
  `os.replace` after every epoch and deleted after completion.
- A resume refuses a changed commit, dirty flag, seed, dataset SHA-256,
  `split_order_sha256` or training argument, forces the saved loader kind and
  records itself in the completion marker. SWA, epoch snapshots and the
  worst-group loss are refused.
- A `_resume.pt` file is never read by evaluation: `v710_regate_manifest.py`
  hashes only the explicit `_best.pt`, `_norm.npz` and `_best.pt.complete`
  names, and the runtime resolver never globs.

## Progress report (2026-12-10 07:20Z)

C4 inputs that the interim report does not carry:

- **The `r2` large gate collection pass→ERROR rows are one cell** (DirectNet large
  TSMC6 scored `opamp` `transfer`, repeated at OMP 1/2/4). One-knob reruns
  attribute it to **P4 (batched devices)**: the DC solve visits
  `Vbs = −0.906 V` on `Mn1`, outside the certified box (about −0.89 V), and
  P4's float32 batch rounding moved the Newton path there
  (`analysis/knob_attr/L3_blocks/`).
- **The 13.9 pp outlier** is DirectNet large TSMC12 `nn_subckt` AC: NRMSE
  79% off and 93% fast, an already ill-conditioned row. AC reads the
  Jacobian, which P2 perturbs.
- Retrained versus V7.7.2 small bundles differ only in decoder-only TSMC7 and
  TSMC12, the two groups whose retrained weights differ. The encoder–decoder
  small units match every shared October gate row.

### Resume after the shutdown

A shutdown kills both supervisors, every trainer and every running cell.
Nothing completed is lost: validated bundles, `_resume.pt` states, collected
units and finished cell logs stay on disk.

Before the shutdown, stop only the supervisors:

```bash
bash /data3/home/shenshan/PyCircuitSim/results/v780_campaign/tools/pre_shutdown.sh
```

Otherwise a worker that dies before its supervisor gets recorded at
shutdown. Signal deaths (exit −15/−9, 143/137) are already read as
interruptions, not failures.

After the reboot the crontab watchdog relaunches both supervisors within
20 min; its `relaunch` lines in `tools/watchdog.sh` are authoritative. By
hand:

```bash
cd /data3/home/shenshan/PyCircuitSim/results/v780_campaign
git -C source status --porcelain           # must print nothing (frozen c617d9c)
PY=/data2/home/shenshan/.conda/envs/pycircuitsim/bin/python
A100_0=GPU-1a815b7e-3174-7372-912e-2a82ce8fb5ef   # never GPU 1 or 2
A100_3=GPU-bf0ed38b-2594-fde1-cc72-2361a61f9018
A100_4=GPU-2721ea2d-8b4f-4746-5ff0-6100c306357b
setsid nohup $PY -u tools/train_queue.py --slots 1 --gpus $A100_0 $A100_0 $A100_3 $A100_3 $A100_4 $A100_4 --only medium large xl >> logs/train_queue.log 2>&1 < /dev/null &
setsid nohup $PY -u tools/eval_queue.py --par 8 --units 8 >> logs/eval_queue.log 2>&1 < /dev/null &
```

- **Training.** A `running` record whose trainer is gone is checked first. A
  validating bundle is marked complete. A resumable job keeps its bundle and
  relaunches with `--resume`; otherwise its partial outputs are parked under
  `train_state/interrupted/` and the job is requeued.
- **Evaluation.** A `running` or `interrupted` unit with no live process is
  relaunched. `v710_regate.sh` skips every cell whose log already carries
  one valid `V710_DONE` with the same campaign digest.
- **Duplicates.** Each supervisor holds a `flock` on
  `{train,eval}_state/supervisor.lock`; a second copy exits.
- **A remaining `failed` or `needs_review` record** is a real failure, so
  the supervisor refuses to start. Inspect its log. If it records a
  shutdown death, move the record into the matching `interrupted/` folder
  and restart.
- **Status:** `tools/train_queue.py --status`, `tools/eval_queue.py --status`.
  The training status call reloads every complete bundle; reading the record
  JSONs is faster.
- **Watchdog.** `tools/watchdog.sh` runs from the user crontab
  (`13,33,53 * * * *`). It relaunches a dead supervisor only when no
  supervisor process exists, the lock is free, the worktree is clean, no
  record needs diagnosis, CUDA initializes on the slot UUIDs, and work
  remains. It logs to `logs/watchdog.log`. `pre_shutdown.sh` pauses it until
  the next boot. To remove it:
  `crontab -l | grep -v v780_campaign/tools/watchdog.sh | crontab -`.

## Purge

Done 2026-12-09, ahead of the campaign: it touches nothing the campaign
reads, and the V7.7.9 purge was lost once when a session ended. Script:
`results/v780_campaign/tools/purge.sh`; the [changelog](../CHANGELOG.md#v780--encoderdecoder-merge-and-full-re-run)
lists what was deleted. The second purge (2026-12-16) is recorded under
[V7.8.1](../CHANGELOG.md#v781--three-model-cleanup-and-released-bundles).
