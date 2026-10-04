# Earlier-family re-try screen (2026-10-04)

**No survivor.** Seven families the
[accuracy plan](../plans/2026-10-01-nn-accuracy-improvement.md#earlier-families-priors-not-qualification-evidence)
listed as priors were re-tried on the full-terminal stack. All of them were
judged on the retired LEVEL=73/74 stack, two on harness bugs. Every arm that
completed is rejected by the existing value, sign and derivative vetoes. The
three derivative-supervision arms mostly diverge. No origin, Miller or
circuit screen follows. The [retry plan](../plans/2026-10-04-earlier-family-retry.md)
owns the registrations, label rules and execution history.

## Matched runs

DirectNet medium, TSMC5/12 × NMOS/PMOS, seed 42, 200 epochs, each arm and
its control on the preserved C's A100. Arms on C data are matched to a C
retrain; arms on O data are matched to an O retrain at their own commit
(`e091cd3`, `a058120`, `2c59075`). Every control reproduces the preserved C
or O control bit-for-bit (16/16 bundles). Screens run on CPU with one thread.
E6 uses the registered J screen; the others use
`scripts/screen_retry_candidate.py`, which applies the basis screen's vetoes
and accepts only the registered mechanism. Artifacts are in the
`retry/earlier-families` worktree under `results/retry/`.

## Results

Derivative groups are 36 per bundle (two held-out partitions × three
temperatures × six bias regimes). Hot drain is the 398 K `i_d` p95 ratio to
control.

| Arm | Original | Screen | Derivative groups breached | New negative gds | Hot drain p95 × | Registered readout |
|---|---|---|---:|---:|---:|---|
| E1 | id-Sobolev, S10 | ERROR 3/4, REJECTED 1/4 | 34 | 396 | 1.43 | not met; completed bundle's median drain-gds p95 ratio 0.49 |
| E1b | E1 on \|Vds\| > 5 mV | ERROR 3/4, REJECTED 1/4 | 34 | 413 | 1.47 | not met; completed bundle 0.68 |
| E2 | subthreshold loss, S11 | REJECTED 4/4 | 35–36 | 651–1,354 | 0.75–2.08 | **met**: cold/nominal off-current median 0.53–1.20 → 0.09–0.42 decades |
| E3 | µA-band retune, V6.5.1 | REJECTED 4/4 | 36 | 1,029–1,557 | 0.62–1.35 | **met**: → 0.14–0.55 decades |
| E4 | charge-Sobolev, V6.5.2 | REJECTED 4/4 | 35–36 | 389–450 | 0.89–1.53 | **met**: held-out ∂q/∂V p95 2.9–4.7× lower (e.g. 4.2e-17 → 8.8e-18 F/V) |
| E5 | normalization anchoring, V7.6.4 | REJECTED 4/4 | 34–36 | 443–580 | 0.94–1.51 | none |
| E6 | Hermite current-J (J + `hypot`) | ERROR 3/4, REJECTED 1/4 | 34 | 1–12 per group | — | not met: forward overflow at epochs 50–60 |
| E7 | LDS that reweights | REJECTED 4/4 | 34–36 | 751–941 | 0.63–1.21 | none |

E1/E1b ranges are the single completed bundle (TSMC5 NMOS); E6's is TSMC12
NMOS. Not re-tried: V7.6.4's LDO-, trace- and adapter-bound cycles need
infrastructure removed in V7.6.4–V7.6.6, and its 0.1 V Newton cap is
already the solver default.

## Findings

- **Leakage terms work, at the cost of slope.** E2 and E3 remove most
  cold/nominal off-current error without moving the global `s_id`, which
  is N's trade-off. Both add the most new negative gds of any arm. The
  original S11 kill was a harness bug; this rejection is not.
- **Charge-Sobolev works on its target.** E4 cuts held-out
  charge-derivative error 3–5×, but the current-derivative vetoes reject it.
  No measured gate depends on that charge error.
- **Derivative supervision through the predicted current diverges.** E1,
  E1b and E6 map labels through a chain-rule factor built from the
  predicted current. A captured E1 state had one derivative row's i_d
  output at inner 773, beyond float64 `sinh`. A row lowers its loss by
  inflating its predicted current, and the objective (λ-weighted ~0.8 at
  capture) dwarfs the value MAE (~0.01). This likely explains J's original
  divergence too. A first E1 failure from float32 `sinh` overflow was a
  port bug, fixed in `2c59075`; the runaway persists without it.
- **The derivative vetoes may be at retrain-noise level.** E5 changes only
  the fitted normalization, yet breaches as many derivative groups as the
  real mechanisms. Without the open four-seed spread, a breach of the 1.02×
  derivative guards does not separate a mechanism from retraining noise.

## Interpretation

Allowed claim: in matched single-seed fixed-bias screens, none of the
earlier families survives the current vetoes. E2, E3 and E4 meet their own
targets, and derivative supervision through the predicted current is
numerically unstable here. Not claimed: that any family is harmful in
circuits (no circuit was run), or that the derivative rejections exceed
seed noise.

Two follow-ups are open, neither run: a target-current chain-rule factor
for E1/E6, and the four-seed control spread needed to calibrate the
derivative guards.
