# V7.8.0 — encoder–decoder merge, full re-run and speed re-gate

Status: **merged to `main` at `c617d9c`.**
- The project moved to `/data3` on 2026-12-11. Evaluation resumed there at 13:13Z.
- The reboot came at about 2026-12-12 03:10Z. Medium training and evaluation run supervised again from 05:51Z, and the trainer-resume CUDA gates started then; see [Restart](#restart-2026-12-12).
- The trainer resume is at `8bf8d88`, merged to `main` at `4f4c67f`; its CPU gate passes. Its CUDA gates 1–3 passed on 2026-12-12 at 06:00Z, so the watchdog starts large and XL once the medium supervisor exits.
- The box crashed at 2026-12-12 10:42Z and was back at 2026-12-13 10:13Z. The six XL jobs resumed from their saved state. On 2026-12-14 the user skipped TSMC7 large and XL, kept GPU 2 excluded, and ordered a different-seed retrain of `tsmc16` XL nmos; see [Restart and decisions](#restart-2026-12-13-and-decisions-2026-12-14).
- The box rebooted twice on 2026-12-15, at 08:26Z and 08:58Z. GPU 2 fell off the bus again by 14:15Z, and new CUDA processes fail box-wide, so the queued jobs wait for a reboot or a GPU reset; see [Restart 2026-12-15](#restart-2026-12-15-and-another-gpu-2-fault).
- The box rebooted at 2026-12-16 01:49–01:53Z, which cleared the GPU 2 fault. The watchdog relaunched both supervisors at 02:13Z, every interrupted XL job resumed, and the `tsmc6` XL jobs took the first slots. `tsmc16` XL nmos scores whichever seed, 42 or 43, ends with the lower validation loss (user). The completed `ed` and V7.7.2 `r2` bundles are tracked in Git under `released_checkpoints/` (user). See [Restart 2026-12-16](#restart-2026-12-16).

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
| C2 | Train the encoder–decoder: 40 bundles (small to XL) in `checkpoints_ed/`, clean recipe, GPUs 0/3/4 (GPU 2 excluded, user 2026-12-11 and 2026-12-14). TSMC7 large and XL are skipped (user, 2026-12-14), so 36 bundles | **2026-12-16 03:10Z: 29/36 done; six trainers run and one is queued.** Four XL bundles finished before the reboot, each after 300 epochs: `tsmc12` pmos, `tsmc5` nmos and pmos, and `tsmc16` pmos. After the 01:53Z reboot every interrupted job resumed: XL nmos `tsmc6` after epoch 140, `tsmc12` after 247 and `tsmc16` (seed 43) after 96. XL `tsmc6` pmos and large pmos `tsmc12` and `tsmc16` started fresh, and large `tsmc6` pmos waits for a slot. Training should end about 12-17 15:00–19:00Z; see [Restart 2026-12-16](#restart-2026-12-16). *Earlier status:* **2026-12-15 14:30Z: 25/36 done; training is blocked by a GPU 2 fault.** Five XL trainers still run: `tsmc12` pmos at epoch 251, `tsmc16` pmos at 246, `tsmc5` nmos at 252, `tsmc5` pmos at 243, and `tsmc16` nmos (seed 43, restarted 09:14Z) at 21. The fault killed `tsmc12` XL nmos at epoch 247, and the supervisor's stop flag now holds six queued jobs: XL `tsmc12` and `tsmc6` nmos (resumable at epochs 247 and 140), XL `tsmc6` pmos, and large pmos for `tsmc12`, `tsmc16` and `tsmc6`. User, 15:00Z: no reboot until the night, and both `tsmc6` XL jobs go to the head of the queue. With a reboot during the Beijing night (16:00–22:00Z), training should end about 12-17 06:00–21:00Z; see [Restart 2026-12-15](#restart-2026-12-15-and-another-gpu-2-fault). *Earlier status:* **2026-12-15 02:15Z: 25/36 done; no change.** The five older XL jobs are at epochs 180–200 and still setting bests: `tsmc12` nmos 194, `tsmc12` pmos 195, `tsmc5` nmos 190, `tsmc5` pmos 179, `tsmc16` pmos 181. XL `tsmc6` nmos repeats the `tsmc16` nmos pattern: best val 0.00280 at epoch 55, then 0.003–0.017 to epoch 110 while the training loss keeps falling. With no new best it stops at epoch 135, about 07:00Z. Update 03:46Z: it set a new best at epoch 118 (val 0.00279), so it runs to at least epoch 198. Its retrain was cancelled (user). *Earlier status:* **2026-12-14 22:11Z: 25/36 done; nothing finished since 07:20Z.** The five older XL jobs are at epochs 170–183, with their latest bests at 165–183. Patience 80 keeps each running to at least epoch 245–263: about 14–16 h more at 12.3 min per epoch, or up to about 25 h if they reach epoch 300. XL `tsmc6` nmos is at epoch 80 (11.3 min per epoch); its best is at epoch 55, so with no new best it stops at epoch 135. *Earlier status:* **2026-12-14 07:20Z: 25/36 done** (small 10, medium 10, large 5). The seed-42 `tsmc16` XL nmos bundle finished at 07:06Z and was set aside for the seed-43 retrain, so it is not counted. Six XL jobs are running: `tsmc5` and `tsmc12` nmos and pmos, and `tsmc16` pmos, all at epochs 101–114 after resuming from the crash, plus `tsmc6` nmos, started 07:06Z. At about 12.3 min per epoch, the five older jobs need at least 14–16 h more, or up to about 39 h if they run to epoch 300. Five jobs are queued: `tsmc16` XL nmos (seed 43), XL `tsmc6` pmos, then large pmos for `tsmc12`, `tsmc16` and `tsmc6`. Rough estimate: training ends 12-16 to 12-18 if nothing else interrupts it. *Earlier status:* **2026-12-12 05:51Z: 19/40 done** (small 10, large 5, medium 4); 21 remain. The six other medium jobs restarted at 03:13Z and are running. The CUDA gates passed at 06:00Z, so large and XL start once medium finishes; that handoff has not run yet. The 14:05Z line below miscounted by one: its own breakdown gives 19 done and 21 remaining. *Earlier status:* **2026-12-11 14:05Z: 18/40 done**: small 10/10, large 5/10, medium 4/10 (`tsmc6` nmos installed from the [move](#project-move-to-data3-2026-12-11)), and `tsmc12` medium pmos installed at 14:03Z. 22 remain: medium 6, large 5, XL 10. Medium uses the `c617d9c` trainer; large and XL use the resume trainer, after its CUDA gates. *Earlier status:* 15/40 done: small 10/10, large 5/10. No bundle has finished since 2026-12-10 05:54Z; the [2026-12-11 report](#progress-report-2026-12-11-0500z) lists the interruptions. After the reboot, 25 jobs remain: XL 10, large 5, medium 10, longest first (`tools/train_queue.py`). The trainer can only warm-start from weights, so every interrupted job restarts from scratch, with its partial files parked in `train_state/interrupted/`. Restarted jobs repeat their first epochs: in five XL restarts that were checked, the first 2–3 epoch losses match the earlier logs at the printed five decimals. Each ED trainer uses about 2.7 GB of GPU memory. The first start, at 03:22Z on 12-09, put two jobs on GPU 1, because CUDA's default index 0 is the Blackwell. Those jobs were killed after 3 min with nothing written, and slots now pin A100 UUIDs. Retrained small DirectNet and decoder-only (20 bundles) are kept as a cross-check. Seven medium decoder-only jobs were stopped when retraining ended |
| C3 | Evaluate, off and fast arms together: `r2` (DirectNet and decoder-only at all four sizes; 1,560 cells per arm), `ed` (small to XL; 780, now 702 without TSMC7 large and XL) and the `main` small cross-check (390) | **2026-12-14 22:10Z: 21/27 units done; every `r2` unit is complete.** `r2` XL simple-v2 completed with both collects at rc 0. Its fast arm newly fails 12 rows (ok→ERROR) and newly solves 5 (ERROR→ok); one-knob attribution is pending. DN-XL and AR-XL reproduce V7.7.6 at L0, L1, L4 and hierarchy, and their V7.7.2 TSMC6 and TSMC7 weights are identical in both devices. Only the six `ed` large and XL units remain, and they wait for bundles. Report: [`v780-evaluation.md`](../accuracy/v780-evaluation.md). *Earlier status:* **2026-12-14 05:54Z: 20/27 units done.** Finished since 12-12: `ed` medium canary, clean and simple-v2, and `r2` medium simple-v2 and clean. `r2` XL simple-v2 is the only one running: its fast arm is complete and its off arm is at 228/230. The last two cells, tff XL `beta_multiplier` on TSMC5 and TSMC12, took 46.1 h and 34.4 h in V7.7.6 and had run 18.9 h at 05:20Z. The six `ed` large and XL units wait for bundles. Cell logs written since the 12-13 restart show no traceback, timeout or reference-side error; 80 rows are candidate-side `ERROR`s. *Earlier status:* **2026-12-12 05:51Z: 15/27 units done.** `r2` XL clean finished at 02:25Z (off arm 13.2 h). Three `r2` units are left, all on their off arms: medium clean 148/150, medium simple-v2 229/230, and XL simple-v2 14/230. They relaunched at 03:13Z after the reboot and have been adopted by the 05:51Z supervisor. *Earlier status:* **2026-12-11 13:13Z:** relaunched from `/data3`. About 20 in-flight cells were lost to the move. The relaunch skipped exactly the finished cells: medium clean 148/150, medium simple-v2 229/230, XL clean 11/150 and XL simple-v2 4/230, plus every fast-arm cell. *Earlier status:* 14/27 units done (`tools/eval_queue.py`): every small unit, the `r2` canaries at every size, and `r2` large clean and simple-v2. At the second shutdown, four `r2` units were still running their off arms (every fast arm is complete): XL clean 8/150 cells, XL simple-v2 4/230, medium clean 148/150, medium simple-v2 229/230. Nine ED units wait for bundles. A relaunched unit skips exactly its finished cells; this was verified at the first resume. Evaluation runs on CPU, so the GPU fault does not affect it. No cell finished after the first reboot shows an NGSPICE timeout or a reference error |
| C4 | Report: scoreboard, ED versus DO, arm comparison, retrained-versus-V7.7.2 cross-check. In the speed comparison, flag by start time every cell that ran while the data disk (`/dev/sdd`) was saturated after the reboot (about 95% busy from 2026-12-10 12:00Z; still 96% at 17:17Z, under 1% at 19:17Z, so treat 19:17Z as the end). The `r2` small simple-v2 cell-hour ratio is not a speed measurement: 217 of its 230 off-arm cells ran after the reboot, mostly during the saturation, while its fast arm ran before the shutdown. The same holds for `ed` medium clean and simple-v2 and `r2` medium clean and simple-v2: their fast arms ran before the 12-12 crash and their off arms after it, at load about 95. `ed` large and XL cover four technologies against `r2`'s five, so compare families on the common technologies and rescale any total. Do not rerun `analysis/interim.py` as it stands ([Restart and decisions](#restart-2026-12-13-and-decisions-2026-12-14)) | pending |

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

- **Two reboots.** The box shut down at 08:26Z and 08:58Z, and booted at
  08:33Z and 09:05Z (`journalctl --list-boots`, which prints PST). The
  watchdog relaunched both supervisors at 08:54Z and 09:14Z.
  - The 08:54Z supervisor started `tsmc16` XL nmos (seed 43) from scratch.
    The second shutdown killed it before it wrote a resume file, so it
    started over at 09:14Z.
  - The other five XL jobs resumed from `_resume.pt` after epochs 216–225.
  - XL `tsmc6` nmos got no slot. The queue sorts by size and then by
    technology name, so `tsmc12`, `tsmc16` and `tsmc5` take all six slots.
    It waits at epoch 140, a new best (val 0.00259, against 0.00279 at
    epoch 118), so patience keeps it training to at least epoch 220.
- **GPU 2 fell off the bus again by 14:15Z.** `nvidia-smi` prints "Unable
  to determine the device handle for GPU2 … Unknown Error".
  - XL `tsmc12` nmos died at 14:15Z on GPU 0, in a training step, with
    `CUDA error: unknown error`. Its resume state is at epoch 247 (best 245,
    val 0.00278), so no finished epoch is lost.
  - The supervisor recorded it `interrupted` and set its stop flag. No slot
    starts another job, and the supervisor exits only when its five live
    trainers end.
  - The watchdog's `cuda_ok` probe, run by hand at 14:27Z, fails with
    `CUDA unknown error`. The watchdog therefore will not relaunch
    training, and the queued jobs need a reboot or an admin GPU reset.
  - Evaluation runs on CPU. It is idle, because its six remaining `ed` units
    wait for bundles.
- **GPU 3 is shared.** Another user's vLLM job has held 25 GB on it since
  about 11:40Z. Its two trainers average 14.1–14.4 min per epoch, against
  11.3–12.4 on GPUs 0 and 4.

**XL state at 14:30Z**, from the resume files. "Ends at epoch" applies
patience 80 and the 300-epoch cap.

| XL job | State | Epoch | Best epoch (val) | Ends at epoch | Expected end (UTC) |
|---|---|---:|---|---|---|
| `tsmc12` nmos | interrupted, resumable | 247 | 245 (0.00278) | 300 | after a reboot |
| `tsmc12` pmos | running; alone on GPU 0 since 14:15Z | 251 | 229 (0.00153) | 300 | 12-15 20:00Z to 12-16 00:00Z |
| `tsmc16` nmos (seed 43) | running, GPU 3 | 21 | 21 (0.00369) | 101–300 | 12-16 09:00Z to 12-18 |
| `tsmc16` pmos | running, GPU 3 | 246 | 239 (0.00238) | 300 | 12-16 about 03:30Z |
| `tsmc5` nmos | running, GPU 4 | 252 | 238 (0.00480) | 300 | 12-15 about 23:30Z |
| `tsmc5` pmos | running, GPU 4 | 243 | 201 (0.00149) | 281–300 | 12-15 21:30Z to 12-16 01:30Z |
| `tsmc6` nmos | queued, resumable | 140 | 140 (0.00259) | 220–300 | after a reboot |
| `tsmc6` pmos | queued, not started | — | — | up to 300 | after a reboot |

Large: 5/8 are done. `tsmc12`, `tsmc16` and `tsmc6` pmos are queued; the five
finished large jobs took 10.3–16.3 h at two per GPU.

**Estimate.** XL `tsmc6` pmos is the critical path. It needs 280–300 epochs
from scratch, because every XL pmos job so far set a best after epoch 200.
That is about 31 h alone on a GPU, or 58 h paired.

**User decisions, 2026-12-15 15:00Z:**

- **No reboot yet**; wait for the night.
- **The `tsmc6` XL jobs go first**: pmos, then nmos.
  - Without this change, a reboot while the short XL jobs still ran would
    give them the slots first, and XL `tsmc6` pmos would wait up to about
    10 h.
  - `tools/train_queue.py` sorts a `FIRST` list ahead of the size order.
    Backup: `analysis/queue_tsmc6_first_20261215/`.
  - The running supervisor keeps its old order, and since the fault it
    launches nothing. The watchdog's next supervisor, started after the
    reboot, reads the new order.
  - A read-only replay of that queue gives: XL `tsmc6` pmos (fresh start),
    then XL `tsmc6` nmos (`--resume` from epoch 140), both on GPU 0's two
    slots; then the other XL jobs and the large pmos jobs.

A queue simulation with this order
(`results/v780_campaign/analysis/eta_20261215/sim_tsmc6_first.out`) gives
these training end times:

| GPU 2 cleared (reboot), UTC | Beijing | Training ends (UTC) |
|---|---|---|
| 12-15 16:00Z | 12-16 00:00 | 12-17 05:40Z to 15:10Z |
| 12-15 20:00Z | 12-16 04:00 | 12-17 09:40Z to 20:20Z |
| 12-15 22:00Z | 12-16 06:00 | 12-17 11:40Z to 21:10Z |
| 12-16 03:30Z | 12-16 11:30 | 12-17 17:10Z to 12-18 02:40Z |
| 12-16 12:00Z | 12-16 20:00 | 12-18 01:40Z to 11:10Z |

- The ranges span low and high epoch counts, and GPU 3 shared or not.
- They assume no further interruption. Each interruption adds its downtime,
  plus at most one epoch per job.
- A live trainer can still die of the fault, including in its final test
  pass, as a medium job did on 12-11. Such a job resumes straight into its
  final phase (`trainer.py`: a resumed run that had already stopped skips
  the loop), so it completes minutes after the reboot.
- The `ed` large units start once the three large pmos bundles exist, and
  the `ed` XL units start after the last XL bundle. The `ed` small and medium
  units took about 4 h each, so evaluation should end within a day of
  training. This is an extrapolation; `ed` XL cells have not been timed.

## Restart (2026-12-13) and decisions (2026-12-14)

- **The box crashed.** The previous boot's journal ends at 2026-12-12
  10:42:53Z, and `last -x` has no shutdown record. The box booted at
  2026-12-13 10:13Z, and the watchdog relaunched both supervisors at 10:34Z.
  About 23.5 h were lost. (`last`, `stat` and `journalctl` print PST.)
- **The resume trainer's first real use.**
  - The six XL jobs resumed from `_resume.pt` after epochs 7–21.
  - Each first resumed epoch continues the parked log, e.g. `tsmc12` nmos:
    val 0.00422 at epoch 20, then 0.00414 at 21.
  - Bit-identity rests on the CUDA gates; it was not rechecked here.
- **Evaluation** relaunched its interrupted units and skipped finished cells.
- **Log birth times are unusable.**
  - The move reset each copied log's birth time to the copy time (2026-12-11
    about 11:58Z), which is later than its mtime.
  - `analysis/interim.py` measures cell time as birth to mtime, so it would
    silently sum negative durations. It also still points at the `/data2`
    stub and overwrites `interim.json`.
  - Pre-move cell-hours survive only in `interim.json` (12-11 05:00Z) and
    `interim_20261210T0720Z.json`.
- **`tsmc16` XL nmos plateaued.**
  - Its best validation loss is 0.00290 at epoch 42. Later values ranged
    0.0032–0.0069 while the training loss kept falling.
  - Patience 80 stops it at epoch 122. The other five XL jobs had their
    latest bests at epochs 101–111.

**User decisions, 2026-12-14:**

- **Skip TSMC7 large and XL**, because TSMC7 repeats the TSMC6 dataset
  ([Restart 2026-12-12](#restart-2026-12-12)). TSMC7 small and medium bundles
  and units stay.
  - Training: 40 bundles become 36.
  - `ed` evaluation: 780 cells per arm become 702. Large and XL each drop
    39 TSMC7 cells (canary 1, clean 15, simple-v2 23).
  - Wiring (backups in `analysis/skip_tsmc7_20261214/`):
    - `train_queue.py`: a `SKIPPED` set.
    - `eval_queue.py`: `ready()` ignores TSMC7 at large and XL.
    - `watchdog.sh`: counts 8 jobs at large and XL.
    - `job_lists/ed_{large,xl}`: the TSMC7 lines are deleted. Rerunning
      `prep_jobs.py` would restore them.
  - Probe: the 4-technology `ed` medium canary, run with `eval.sh`'s
    environment into `analysis/skip_tsmc7_20261214/probe/`, gave dispatch
    rc 0 and `--require-manifest` collect rc 0. `source` stayed clean.
  - Both supervisors were restarted at 05:53Z. They adopted the 6 live
    trainers and the running eval unit.
- **GPU 2 stays excluded**, although it has been visible and idle since the
  12-13 boot.
- **Retrain `tsmc16` XL nmos with seed 43**, nmos only. This is a deviation
  from the clean recipe for one bundle.
  - The seed-42 run finished and validated at 07:06Z. It early-stopped at
    epoch 122 and selected epoch 42 (best val 0.002902, 721.5 s per epoch).
  - At 07:10Z its four bundle files, record and log were parked intact in
    `train_state/superseded/20261214T0710Z_seed42/`, with `SHA256SUMS` and a
    restore note. The part of its log from before the crash is in
    `train_state/interrupted/20261213T103409Z/`.
  - `train_queue.py` now has a `SEEDS` map, used by both the command and
    `validate()` (backup: `analysis/retrain_tsmc16_xl_nmos_20261214/`).
  - The train supervisor restarted at 07:20Z. It adopted 6 live trainers,
    including XL `tsmc6` nmos, which started at 07:06Z in the freed slot.
  - Seed 43 heads the queue: no `--resume`, trainer `8bf8d88`. It starts
    when the next slot frees.
  - If seed 43 plateaus too, which bundle is scored is still open.
- **`tsmc6` XL nmos retrain: ordered, then cancelled** (user, 2026-12-15
  02:20Z and 03:50Z). At 03:46Z the seed-42 run set a new best at epoch 118
  (val 0.00279, against 0.00280 at epoch 55). Its patience reset, so it runs
  to at least epoch 198 and stays the clean-recipe bundle. No `SEEDS` entry
  was added. The original order follows:
- *(Cancelled)* Retrain `tsmc6` XL nmos at seed 43 as well (user, 2026-12-15 02:20Z).
  - It shows the same pattern: best val 0.00280 at epoch 55, then
    0.003–0.017 while the training loss falls.
  - Same procedure: the seed-42 run finishes (epoch 135, about 07:00Z)
    and is parked in `train_state/superseded/`. A second `SEEDS` entry
    is then added, and the train supervisor restarts.
  - If it sets a new best first and keeps training, ask the user
    before stopping it.
  - Two of the four XL nmos jobs stalled at seed 42, so the seed may
    not be the cause. The seed-43 runs will show whether it is.
- **Interim accuracy report**, regenerated whenever evaluation progresses:
  [`v780-evaluation.md`](../accuracy/v780-evaluation.md), written by
  `analysis/accuracy_report.py`.
  - It reads only completed units' collected `data.json`. A running unit adds
    only its cell count.
  - It departs from the accuracy README's one-complete-pass rule until C4
    replaces it.
  - First output (20/27 units):
    - **TSMC6 against TSMC7.** Rows are 165/165 identical for DN-S, DN-M,
      AR-L, ED-S and ED-M, and 44–46/165 for DN-L, AR-S and AR-M.
    - **Weights.** A direct comparison of the V7.7.2 tensors shows that those
      three models' TSMC6 and TSMC7 nmos weights differ (0 identical tensors),
      while their pmos weights are identical. Every other V7.7.2 pair is
      identical in both devices.
    - **ED-M against October.** Every shared row is identical in status and
      metrics (clean 479, simple-v2 360, canary 30), as for ED-S. So the
      medium bundles trained across the move and the reboots reproduce
      October. ED-M's 48/75 clean cells, against ED-S's 63/75, is the
      recipe's own result.
  - The `docs/accuracy/README.md` index row is also in its template
    (`scripts/accuracy_doc_templates/README.md.in`), so a rebuild keeps it.

## Restart (2026-12-12)

- **The shutdown came early.** The server went down at 03:09Z and booted at
  03:12Z. At 03:13Z the watchdog relaunched both supervisors, and the six
  medium jobs started on GPUs 0/3/4.
- **`at` job 8 then fired after the reboot.** At 04:00Z `pre_shutdown.sh`
  stopped both new supervisors and paused the watchdog for this boot.
  Trainers and cells ran unsupervised until 05:51Z. When a shutdown comes
  before its `at` job, cancel the job with `atrm` after the reboot.
- **The CUDA gates were latched off.** Their three runs on 12-11, at
  14:13–14:53Z, ended without a verdict because CUDA was down box-wide. After
  the third, the watchdog stopped launching them. That log is now
  `analysis/trainer_resume/cuda_gate_run_20261211_noverdict.log`.
- **`nvidia-smi -L` never detected the fault.** From 14:13Z to the reboot, the
  watchdog relaunched the train supervisor every 20 min. Each `tsmc16` medium
  launch died at CUDA init within seconds and was parked: 39 folders
  (20261211T1433Z–20261212T0313Z) under `train_state/interrupted/`, with logs
  and records only.
- **The watchdog's `cuda_ok` now initializes CUDA**, as a trainer does, on the
  three slot A100s by UUID. The gate launch and the train relaunch both use
  it. It passes on the real UUIDs and fails on an unknown one. Backup:
  `analysis/restart_20261212/watchdog_before.sh`.
- **05:51Z (operator):**
  - Removed the pause and ran the watchdog once.
  - The gates launched on GPU 4.
  - The train supervisor adopted the 6 live medium jobs.
  - The eval supervisor adopted its 3 live units.
- **CUDA gates 1–3 passed at 06:00Z** (`cuda_gate/verdict.json`).
  - Every case ends on the same `_best.pt` (`55ce7339…`): control ×2, the
    frozen `c617d9c` trainer, `kill_mid`, `kill_between` and `kill_twice`.
  - The kill cases resumed 1, 1 and 2 times.
  - Every bundle loads in the frozen runtime.
  - Large and XL train from the next supervisor, which the watchdog launches
    with `--only medium large xl` after the medium supervisor exits.
- **TSMC6 and TSMC7 are one dataset.**
  - `tsmc6_dnf_{nmos,pmos}.npz` and `tsmc7_dnf_{nmos,pmos}.npz` share 37 of
    41 npz members by CRC. Only `meta_tech_name`,
    `meta_modelcard_sha256_json`, `meta_manifest_json` and
    `meta_generator_command` differ.
  - The ED small bundles have bit-identical weights (76/76 tensors).
  - The medium training logs match at the printed five decimals.
  - TSMC7 training therefore repeats TSMC6. C4 should treat their rows as one
    measurement, not two independent ones; the gate rows themselves have not
    been compared. Whether the two modelcards are meant to be equivalent is
    open.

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
  case an admin must reset the GPU. (`nvidia-smi -L` missed the fault; since
  2026-12-12 the check is a CUDA init probe. See
  [Restart](#restart-2026-12-12).)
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
| 1–3 (CUDA) | **PASS 2026-12-12 06:00Z** on the GPU-4 A100 ([Restart](#restart-2026-12-12)). Scripted in `analysis/trainer_resume/cuda_gates.py`. The runs are ED small, tsmc5 nmos, the campaign command at 8 epochs and 500k rows, two per GPU. Cases: control ×2, the frozen `c617d9c` trainer, a SIGKILL mid-epoch, an in-process SIGKILL between a best save and its state write (`gate_hook.py`), and both in one run. Each resumed bundle must also load in the frozen `c617d9c` runtime; a resumed CPU bundle does. A CUDA fault, an OOM or a mistimed kill yields no verdict and the gate reruns; after three such runs the watchdog alerts. The watchdog launches the gate on the GPU-4 A100, by UUID, once CUDA works. On PASS it trains `--only medium large xl`; on FAIL it alerts and holds large and XL. The CPU smoke (`--smoke-cpu`, real dataset at 20k rows) passed every case |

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

Superseded by [Restart](#restart-2026-12-12): the shutdown came at 03:10Z, and
`at` job 8 has run.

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
