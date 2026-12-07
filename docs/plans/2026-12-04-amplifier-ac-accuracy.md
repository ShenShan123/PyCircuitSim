# Improving NN accuracy on amplifier AC

Status: **G closed at calibration (2026-12-05).** Open: the 0.4 per-variant
L-gap warning decision and the high-gain convergence track. The release stays
**V7.7.7**. The [attribution report](../accuracy/2026-12-04-amplifier-ac-attribution.md)
owns the diagnosis; earlier arms are in the
[accuracy plan](2026-10-01-nn-accuracy-improvement.md#what-has-been-tried).
This plan's run artifacts, the C seed checkpoints and the frozen pilot
data are still on disk; the V7.7.9 purge that would delete them is pending
([changelog](../CHANGELOG.md#v779--faster-nn-inference-and-stale-artifact-purge)).

## Goal

Pass the Miller open-loop AC gate and improve open-loop and rejection AC
(`opamp_rejection`, LDO PSRR and output impedance) without losing
convergence or any qualification row.

## What the fix must deliver

No simulator or interface defect was found. The error is the NN fit of
saturation gds at 0.2–4 µA per side (NFIN=2, L = 16/20 nm).

- A ≤ 3 dB Miller error needs about ≤ 50–100 µV of input offset. That means
  pair-matched gds within roughly 10–25% at the bench biases. DirectNet
  medium is at 10–100%.
- BSIM-AR shows gds matters more than Id or gm. AR-medium misses Id by up to
  28% and gm by up to 19%, yet passes 4/5 with small, matched pair gds
  errors.
- Retrain noise moves the gate between 0.08 and 11.86 dB on one recipe. A
  per-cell offset cannot resolve an arm at 3–4 seeds (sd 139–383 µV).
  - Screening therefore uses a **per-device gds error over a bias band**,
    averaged over many points and both polarities.
  - Circuit gates confirm; they do not select.

## Decisions (user, 2026-12-04)

1. **Family order:** DirectNet first, then BSIM-AR.
2. **Budget:** approved. A screen is ≥ 3 seeds × 4 bundles × (arms +
   control), on GPUs 0, 2, 3, 4.
3. **Ensembles:** none this round, so Phase 1 is dropped.

## Phase 0 — instruments (CPU, no training)

0.1 **Bias-band gds screen** (primary metric).
- For every bundle, compare NN gm, gds and Id with the labels on a dense
  grid: saturation, |Id| = 0.05–10 µA per fin, bench L and NFIN, 300 K.
- Report median and p90 relative gds error, and pair-matched error (gds
  error difference over a 20–50 mV Vds step).
- Deterministic; seconds per bundle.

0.2 **Circuit replay** (secondary).
- Promote `miller_replay.py` into a tracked diagnostic with a contract test,
  covering the Miller opamp, `opamp_rejection`, LDO and
  `diffpair_active_load`.
- Add a validity guard: mark the result invalid when the predicted |ΔVout|
  exceeds the supply.

0.3 **Calibration without circularity.**
- Fit the screen's pass thresholds on DN cells only, then test them on
  BSIM-AR cells and the C seed cells.
- Run the noise envelope for 0.1 on C seeds 42/7/17/123 and pre-register the
  thresholds.
- Compute the seed count needed to detect a 2× gds improvement at 80% power.

0.4 **Coverage audit.**
- Count training and held-out rows in the 0.1 band per (L, NFIN, T) bin,
  and the held-out gds error there.
- Grid spacing is 30 points per axis (~25 mV), coarse next to the 23–50 mV
  pair Vds differences.
- Flag geometries with no trained bin, e.g. TSMC5/6/7 NMOS at 16 nm, where
  the next trained point (20 nm) is in another PDK L-bin.
- Decide whether runtime should warn on per-variant L gaps.

## Phase 1 — output ensemble (dropped this round)

Not pursued (decision 3). The ensemble replay stays recorded in the report.

## Phase 2 — training arms

DirectNet medium first (TSMC5/12 × NMOS/PMOS, ≥ 3 seeds, A100, matched
controls). Guard ladder: 0.1 screen → 648-point origin → matched-bias Miller
→ 84-job pilot → 92-job qualification.

- **A — amplifier-region data (demoted by 0.4).** The band is already
  ~20% of every dataset, with 2.7k–8.3k rows at each bench geometry at
  sub-mV Vds spacing. Value data is not the gap. Revisit only if G shows
  coverage-limited behavior.
- **G — bounded, band-restricted relative gds loss.**
  - Labels are exact OSDI Jacobians on training rows in the 0.1 band, from
    the existing sidecar generator plus a band selection mode.
  - The loss is a clipped relative error |(gds_pred − gds_label) / gds_label|
    with gds_pred = ∂u/∂v_ds · √(s² + I_label²) / σ_vds. It maps through the
    label current, never the predicted one, so it cannot overflow like J and
    cannot be gamed like E1. It is a clipped ratio, not a log-ratio, because
    a non-positive predicted slope breaks the log.
  - A parity test must show the loss's gds equals the runtime stamp's gds
    when the value is exact.
  - A non-finite gradient is an `ERROR`.
- **F — paired fine-tune (run first).** Fine-tune each existing DN-medium
  seed checkpoint (42/7/17/123) twice, with and without G, at low learning
  rate for a short budget. Shared starting weights cancel most seed variance,
  and each run takes hours, not days.
- **Full retrain with G** only if F clears the 0.1 target.
  - **Outcome:** G was rejected at λ calibration, so F pairs and the retrain
    were not run ([calibration](../accuracy/2026-12-05-band-gds-calibration.md)).

### F registration (2026-12-05, before any G training)

Fixed before launch so that neither λ nor the checkpoint can be picked on the
result.

- **Rows.** Band sidecars over the C dataset
  (`results/nn_accuracy_20261001/pilot/data/control`), all geometries and all
  three temperatures (user decision: the bench-only reading has no TSMC5 NMOS
  rows). Band = forward |Vds| > 5 mV and |Id|/NFIN in 0.05–10 µA; G keeps the
  rows whose label gm/gds ≥ 5. Generator: `--selection band --per-stratum
  1024 --seed 42 --conductance-floor 1e-12`, one NGSPICE AC + two-step DC
  check per stratum.
- **Card binding.** The C dataset's card table names
  `results/v771_build/modelcards`, since deleted; today's cache cards differ
  in bytes (not only the timestamp). `--modelcard-binding parent-currents`
  replaces the hash check: every label's re-evaluated Id/Ig/Ib must
  reproduce its parent row to 1e-15 A + 1e-7 relative, and the loader
  rechecks the stored currents. A single failing row stops G on the C data;
  the tolerance is not widened.
- **Loss.** Smooth cap `3e/(3+e)` on the relative error e; 512 G rows per
  step, cycled in a fixed order in eval mode, so G consumes no RNG and the
  control sees the same shuffles and dropout.
- **Fine-tune.** From each C seed, with that seed: 40 epochs, lr 2e-4, cosine
  over 40, EMA 0.999, batch 2048, `--checkpoint-rule final`,
  `--require-init-normalization`. The control is the same run without G.
- **λ.** Calibrate on seed 42 only, λ ∈ {0.01, 0.03, 0.1, 0.3}, against its
  paired control. Pick the λ with the lowest mean band p90 gds error over the
  four bundles among those that, in every bundle, keep band Id and gm median
  errors ≤ 1.5× and test-set i_d NRMSE ≤ 1.1× the paired control. If none
  qualifies, G is rejected at calibration. Seed 42 is then excluded from the
  acceptance mean; seeds 7/17/123 decide.
- **Pass to the next rung.** The seed-7/17/123 mean meets the registered band
  target (every bundle median ≤ 8 %, p90 ≤ 27 %, mean median ≤ 5 %) and beats
  the paired controls' range.
- **Extension (user-approved 2026-12-05, declared after seeing seed 42).**
  The registered grid failed the value guards at every λ while overshooting
  the gds target by about a decade, so λ ∈ {0.001, 0.003} is added on seed 42
  against the same `control_s42`. Guards, selection rule, target, recipe and
  trainer code are unchanged; seed 42 stays out of the acceptance mean. If
  neither λ qualifies, G is closed with no third round.

## Acceptance

- Convergence and qualification: the approved seed-distribution rule (step
  log). No new negative origin gds.
- The primary 0.1 metric (median and p90 band gds error) reaches the
  BSIM-AR-derived target on the mean of ≥ 3 seeds and beats the control
  seed range.
- Miller and `opamp_rejection`/LDO rows do not worsen in median over seeds.
- Promotion needs one complete campaign pass per AGENTS.md.

## Separate track — high-gain convergence

Not this plan's metric.
- LDO line regulation fails on the PyCircuitSim LEVEL=72 control in four
  techs while NGSPICE converges: a pure solver item.
- float32 and float64 flip NN convergence in both directions.
- Start from the LEVEL=72 control.

## Step log

- 2026-12-04, Phase 0.1: `scripts/screen_amplifier_band.py` plus
  `tests/test_amplifier_band_screen.py` (11 pass).
  - The screen runs on 2,000 saturated points per device in ~6 s (DN).
  - DN-medium TSMC5/12: gds |error| median 5–14%, p90 24–74%; pair offset
    median 39–53 µV, p90 95–268 µV.
- 2026-12-04, Phase 0.3 (DN fit, n = 16 unique cells): band scores track
  the gate across model quality. p90 gds error gives ρ = 0.81, p = 1.5e-4;
  median gds error gives ρ = 0.77.
  - Within one recipe (C seeds, median gds error 9–20%) the gate swings
    0.08–6 dB, which is placement luck.
  - The band metric is quiet: TSMC12 median gds error 9.2–11.9% over 4 seeds.
  - Correction: the DN cells at median ≤ 5.5% / p90 ≤ 30% score 0.35–3.10 dB
    (DN-large TSMC12 fails at 3.10), so that level sits on the threshold.
  - The 40 µV pair-offset median does not bind: failing DN-medium is already
    at 39–53 µV.
  - **Registered target:** BSIM-AR XL quality. On the DN screen bundles
    (TSMC5/12 × NMOS/PMOS, mean of ≥ 3 seeds), every bundle must reach
    median band gds |error| ≤ 8% and p90 ≤ 27% (the AR-XL maxima), with the
    mean of the four medians ≤ 5%. Shipped DN-medium: 11.4% / 46.7% mean.
  - Held-out check (BSIM-AR plus seeds, n = 19): ρ = 0.45, p = 0.055.
- 2026-12-04, existing arm checkpoints, band screen, DN-medium TSMC5/12:
  - J_small (global physical-unit Jacobian loss) matches its control: median
    gds error 7.6–11.3% vs 4.8–13.4%. A physical-unit loss is dominated by
    large-current rows; sub-µA gds (~1e-7 S) contributes almost nothing,
    which is the stated reason for G's relative, band-restricted form.
  - Secants are mixed. N_control is best (4.2–12.2%). None reaches ≤ 5%
    everywhere.
  - TSMC12 PMOS is worst in every model.
- 2026-12-04, retrain-noise envelope of the pilot veto: four DN-medium C
  seeds (42/7/17/123, same recipe) were run as K2 controls.
  - Converged rows range 313–341 of 358.
  - Pairwise, one seed loses 3–33 converged rows against another and gains
    0–2 new qualification failures.
  - **The rule "any lost convergence or new qualification failure vs one
    control rejects" fails a null retrain.** Earlier rejections for ≥ 8 lost
    rows are inside this envelope.
  - **Rule (approved by the user, 2026-12-04):** candidate seeds are judged
    against the control-seed distribution. Mean converged rows must be ≥ the control
    mean; qualification failures ≤ the control maximum; no row may fail in
    every candidate seed while passing in every control seed.
- 2026-12-04, Phase 0.4: coverage is adequate, so the error is a fitting
  objective problem, not a data gap. G becomes the primary arm.

- 2026-12-04: attribution complete. BSIM-AR stamps are cleared. The
  BSIM-AR float32/float64 topology pairs stopped at a 4 h cap and are not
  compared. Git: Phase 0 on a branch, G in a separate worktree (user
  decision).

- 2026-12-05, Phase 2 G built (`5928e8b`, `a234aed`): band sidecar mode,
  the G loss (runtime-stamp parity test, NMOS and PMOS), `--checkpoint-rule
  final` and `--require-init-normalization`. The four C seeds share dataset,
  split, normalization and commit, so their warm starts are compatible.
- 2026-12-05, band sidecars over the C dataset: 829k–908k labels per bundle,
  840–900 strata, every NGSPICE check passed. The first attempt failed on the
  card hashes (F registration, card binding); with `parent-currents` every
  label reproduced its parent row. 65–77 % of the training labels are
  saturated (gm/gds ≥ 5) and enter G.
- 2026-12-05, λ calibration launched on seed 42 (20 runs). G costs ~7× a
  value step (49 s/epoch alone) because its finiteness checks sync every
  step; a calibration stage takes ~2 h on four A100s.
- 2026-12-05, Phase 0.2: `scripts/replay_amplifier_ac.py` replays the Miller
  open loop, `opamp_rejection`, the LDO AC rows and `diffpair_active_load` at
  the NGSPICE operating point: forced-OP AC (NN vs LEVEL=72) and a one-step
  Newton prediction of the NN operating-point move, flagged invalid beyond
  the supply. `tests/test_amplifier_replay.py` (3 pass) checks it on linear
  circuits. It drops the triage script's per-device adjoint attribution and
  Jacobian-swap test.
  - It reproduces the triage Miller replay on TSMC12 (−3.16 dB forced-OP
    gain, −196 mV predicted shift, 419 µV offset), and for BSIM-AR medium
    (−0.655 dB, 99.4 vs 100.0 mV in float64). LEVEL=72 control shifts are
    ≤ 0.012 mV.
  - C seed 42 at TSMC5: the LDO PSRR is 23.8 dB off even at the forced
    reference operating point, so that error is small-signal, not an
    operating-point miss.
- 2026-12-05, λ calibration (seed 42, 20 runs, all exit 0): **no λ
  qualifies under the registered rule, so G as registered is rejected at
  calibration.**
  - G fixes the band gds error by an order of magnitude at every λ: median
    0.3–1.3 %, p90 1.0–4.2 % (paired control 4.8–13.2 % / 22–63 %). Band
    pair offset falls from 35–48 µV to 1–9 µV median.
  - It moves band Id and gm. At λ = 0.01, band Id median error is
    1.1–2.0 % (1.6–5.3× control) and gm 0.45–1.9 % (0.9–3.6×). TSMC12 PMOS
    test i_d NRMSE is 1.56×. Damage grows with λ (λ = 0.3: Id 3.5–18 %).
  - Replay at the NGSPICE OP (diagnostic, seed 42, λ = 0.01 vs control):
    Miller forced-OP gain error −3.41 → −0.49 dB (TSMC5) and −3.09 →
    −0.29 dB (TSMC12); predicted Miller offset −89 → −15 µV and −423 →
    −45 µV. TSMC5 LDO PSRR overshoots (+22.4 → −15.8 dB). λ ≥ 0.1 worsens
    the Miller rows again.
- 2026-12-05, extension (λ 0.001, 0.003; 8 runs, all exit 0): **neither
  qualifies, so G is closed.** λ = 0.001 meets the band target (median
  1.6–3.1 %, p90 4.8–17.3 %) and passes every guard except on TSMC12 PMOS
  (gm 1.506×, test i_d 1.11×). λ = 0.003 fails Id in three bundles.
  - Replay, λ = 0.001 vs control: Miller forced-OP −3.41 → −0.48 dB
    (TSMC5) and −3.09 → −0.70 dB (TSMC12); predicted offset −89 → −17 µV
    and −423 → −72 µV.
  - Next, if pursued: a new registration that constrains band Id/gm
    explicitly (a band value term next to G), not a further λ search.
- 2026-12-05, Phase 0.3 power: on the four C-seed screens, the seed spread of
  log band gds error gives 3 seeds per arm (median) or 2 (p90) to detect a
  2× improvement in the four-bundle mean at 80 % power (two-sample t,
  α = 0.05). Per bundle: 2–6. The spread comes from only four seeds.
- 2026-12-05: G purged at user request: the loss, band sidecar selection,
  `--checkpoint-rule final` and `--require-init-normalization`; `a4ba509`
  is the last commit holding them. Kept: `--modelcard-binding
  parent-currents` and `scripts/replay_amplifier_ac.py`. No successor
  (user decision).
