# Band gds loss (G) calibration (2026-12-05) — rejected

G is the bounded relative gds loss on saturated amplifier-band rows from the
[amplifier plan](../plans/2026-12-04-amplifier-ac-accuracy.md#f-registration-2026-12-05-before-any-g-training).
The plan registered the recipe, λ rule and target before training. It was
calibrated on DirectNet-medium C seed 42 (TSMC5/12 × NMOS/PMOS) as 40-epoch
fine-tunes against a paired control. **No λ qualified, so G is closed and
the paired seed-7/17/123 fine-tunes were not run.** These are screens, not
gate evidence. The release stays V7.7.7.

Runtime: training commits `a234aed` and `843bb27` (identical trainer code),
A100, EMA 0.999, lr 2e-4 cosine. Artifacts are in the gitignored
`results/amplifier_gds_20261204/`.
All 28 bundles are clean warm starts selected at epoch 40 (`final`), and
each refit normalization matches its seed's.

## λ rule outcome

The band columns come from `scripts/screen_amplifier_band.py` at the bench
geometry; ×ctl is the ratio to the paired control, given as a range over the
four bundles. A λ qualifies if, in every bundle, band Id and gm stay
≤ 1.5× and test-set i_d NRMSE stays ≤ 1.1×. λ 0.001 and 0.003 are the
user-approved extension, declared after the registered grid failed.

| λ | gds median % | gds p90 % | band Id ×ctl | band gm ×ctl | test i_d ×ctl | qualifies |
|---|---:|---:|---:|---:|---:|---|
| control | 4.8–13.2 | 22–63 | 1 | 1 | 1 | — |
| 0.001 | 1.6–3.1 | 4.8–17.3 | 0.75–1.33 | 0.91–1.51 | 1.00–1.11 | no |
| 0.003 | 1.1–2.1 | 3.0–10.2 | 1.45–2.75 | 0.83–1.79 | 1.00–1.22 | no |
| 0.01 | 0.7–1.3 | 1.9–4.2 | 1.59–5.31 | 0.87–3.59 | 1.00–1.56 | no |
| 0.03 | 0.6–0.9 | 2.0–2.5 | 2.15–8.35 | 1.54–6.66 | 0.83–1.75 | no |
| 0.1 | 0.3–0.7 | 1.3–2.2 | 3.01–17.72 | 2.08–14.57 | 0.96–1.81 | no |
| 0.3 | 0.3–1.0 | 1.0–4.2 | 8.42–52.92 | 6.42–60.35 | 1.04–2.39 | no |

- On seed 42, every λ meets the band gds target (median ≤ 8 %, p90 ≤ 27 %),
  which is registered on a mean of at least three seeds. The control does not.
- Band Id error grows monotonically with λ in every bundle, and gm error
  grows overall. G buys gds accuracy with value and transconductance accuracy.
- λ = 0.001 fails only on TSMC12 PMOS: gm 1.506× and test i_d 1.11×; the
  NRMSE log has three decimals. Its 1.15 % band gm is above the C-seed range
  of 0.30–0.84 %.
- At λ ≥ 0.003, test i_g and i_b NRMSE also rise, by up to 2× at λ = 0.03.

## Circuit replay at the NGSPICE operating point (diagnostic)

`scripts/replay_amplifier_ac.py`, seed 42. The columns are the forced-OP
low-frequency error in dB, then the predicted Miller input offset.

| Arm | TSMC5 Miller | TSMC5 LDO PSRR | TSMC5 offset µV | TSMC12 Miller | TSMC12 LDO PSRR | TSMC12 offset µV |
|---|---:|---:|---:|---:|---:|---:|
| control | −3.41 | +22.43 | −89 | −3.09 | +6.83 | −423 |
| λ 0.001 | −0.48 | +6.07 | −17 | −0.70 | +5.79 | −72 |
| λ 0.003 | −0.40 | −1.77 | −11 | −0.41 | −2.57 | −55 |
| λ 0.01 | −0.49 | −15.81 | −15 | −0.29 | −0.56 | −45 |

The circuit-level gain is real but single-seed. LDO PSRR at TSMC5 swings
past zero as λ grows, so the band objective alone does not fix that row.

## Lesson

Supervising gds alone moves the value fit inside the same band. A successor
should constrain band Id and gm explicitly, for example a band value term
alongside G, rather than search λ further. The user declined a successor.
G was purged after rejection; `a4ba509` is the last commit holding it.
