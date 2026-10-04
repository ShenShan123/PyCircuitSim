# Re-trying the earlier NN accuracy families

Status: **registered (2026-10-04)**; no candidate trained yet.

This campaign re-tries, on the current full-terminal stack, the families that
the [accuracy plan](2026-10-01-nn-accuracy-improvement.md#earlier-families-priors-not-qualification-evidence)
lists as priors. Their original verdicts came from the retired LEVEL=73/74
stack and, for two families, from harness bugs. It runs on branch
`retry/earlier-families` in a separate worktree and does not change that
plan, its proposals, its jobs or its GPU registrations.

## Protocol

Same as the accuracy plan: DirectNet medium, TSMC5/12 × NMOS/PMOS, seed 42,
200 epochs, EMA 0.999, cosine 200, batch 2048, lr 1e-3. Each arm changes one
mechanism against a control retrained at the same commit on the same A100
(bundle → GPU as in the preserved C). Gates, stopping at the first rejection:
held-out value/sign/full-Jacobian screen → 648-point origin → matched-bias
Miller → 92-job/366-row circuit pilot. The
[acceptance rules](2026-10-01-nn-accuracy-improvement.md#acceptance) apply
unchanged. Thresholds and coefficients below are frozen; none is tuned after
a result.

The retrained C and O controls must reproduce the preserved C and O controls
bit-for-bit, proving the opt-in code leaves the default path unchanged.

## Arms

| Arm | Original | Port | Data / control | Registered readout |
|---|---|---|---|---|
| E1 | id-Sobolev (V6.4.7 S10) | Normalized-asinh-space MAE of autograd ∂i_d/∂{Vd,Vg,Vb} vs OSDI labels; mask \|i_d\| > 1e-12 A, ×4 above 1e-6 A; λ=0.02 (S10's 4-seed config A); 2048 label rows per update | O + current-Jacobian sidecar / O | held-out drain-row derivative p95 falls in every bundle |
| E2 | Subthreshold loss (S11) | `SubthresholdIdLoss`, λ=0.002, s2=1e-9 A, upper=1e-6 A, off floor 1e-10 A, ceiling k=1, w=1 | C / C | cold and nominal off-current median falls in every bundle |
| E3 | µA-band retune (V6.5.1) | Same loss, λ=0.02, s2=1e-7 A, upper=3e-5 A | C / C | as E2 |
| E4 | Charge-Sobolev (V6.5.2) | Normalized-space MAE of autograd ∂{qd,qg}/∂{Vd,Vg} vs OSDI condensed capacitances; mask \|C\| > 1e-19 F; λ=0.05 (original default); 2048 rows per update | O + new charge-Jacobian sidecar / O | held-out charge-derivative p95 falls in every bundle |
| E5 | Normalization anchoring (V7.6.4 cycle 1) | O data with C's frozen normalization (`--normalization-from` the shipped V7.7.2 bundle, O's parent; its stats are bit-identical to C's) | O / O | none beyond the gates |
| E6 | Hermite current-J (V7.6.4 cycle 2) | The J recipe (λ=0.01, 128 rows, cap 10) with the `hypot` repair | O + current-Jacobian sidecar / O | completes without non-finite loss; then as J |
| E7 | LDS weighting | Opt-in LDS that actually reweights: inverse smoothed bin density normalized to unit mean before the [0.01, 100] clip | C / C | none beyond the gates |

E6 trains the same mechanism as the accuracy plan's proposal 5; its result is
reported here and does not reorder that plan.

Charge-Jacobian labels reuse the current sidecar's frozen rows and
partitions. Each label is OSDI's Schur-condensed imaginary admittance at
ω = 1 rad/s and must match a ±0.1 mV central difference of the stored
charges within 1e-3 relative + 1e-21 F + 1e-4 of the matrix's largest
entry; any mismatch fails the bundle. The matrix term was added after a
40-group pilot, before any label was published: two hot, strongly-on TSMC12
PMOS rows had unsupervised ∂q_b/∂V_s entries of ~6e-21 F against ~1e-15 F
maxima, a 1e-5 internal-node-solve residue.

### Not re-tried

- V7.6.4 cycle 3 (LDO pass-current correction), 4 (differentiable LDO
  curves), 6–8 (cold-state residual/step distillation) and 9–15 (local
  current/Jacobian adapters) need the AnalogGym bench, LDO cold-state traces
  or runtime adapter hooks removed in V7.6.4–V7.6.6. Rebuilding them is a
  new mechanism, not a re-try.
- Cycle 5 (0.1 V LEVEL=75 Newton cap) is already the solver default for
  full-terminal NN devices, so every current measurement includes it.

## Progress

- [x] Opt-in code and tests (E1, E2/E3 on DirectNet, E4 loss and labels, E7); 1,452 collected tests pass, none skipped
- [ ] Charge-Jacobian sidecars
- [ ] Training: C, O controls and E1–E7
- [ ] Control reproduction and rejection screens
- [ ] Origin, Miller and pilot gates for survivors
- [ ] Report in `docs/accuracy/`
