# Re-trying the earlier NN accuracy families

Status: **running (2026-10-04)**. E5 and E7 rejected; E1/E1b re-running after a port fix.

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
| E1b | id-Sobolev, S10 data domain | E1 with rows at \|Vds\| ≤ 5 mV removed from derivative supervision | O + current-Jacobian sidecar / O″ | as E1 |
| E2 | Subthreshold loss (S11) | `SubthresholdIdLoss`, λ=0.002, s2=1e-9 A, upper=1e-6 A, off floor 1e-10 A, ceiling k=1, w=1 | C / C | cold and nominal off-current median falls in every bundle |
| E3 | µA-band retune (V6.5.1) | Same loss, λ=0.02, s2=1e-7 A, upper=3e-5 A | C / C | as E2 |
| E4 | Charge-Sobolev (V6.5.2) | Normalized-space MAE of autograd ∂{qd,qg}/∂{Vd,Vg} vs OSDI condensed capacitances; mask \|C\| > 1e-19 F; λ=0.05 (original default); 2048 rows per update | O + new charge-Jacobian sidecar / O | held-out charge-derivative p95 falls in every bundle |
| E5 | Normalization anchoring (V7.6.4 cycle 1) | O data with C's frozen normalization (`--normalization-from` the shipped V7.7.2 bundle, O's parent; its stats are bit-identical to C's) | O / O | none beyond the gates |
| E6 | Hermite current-J (V7.6.4 cycle 2) | The J recipe (λ=0.01, 128 rows, cap 10) with the `hypot` repair | O + current-Jacobian sidecar / O | completes without non-finite loss; then as J |
| E7 | LDS weighting | Opt-in LDS that actually reweights: inverse smoothed bin density normalized to unit mean before the [0.01, 100] clip | C / C | none beyond the gates |

**E1 and E1b first runs: infrastructure ERRORs (port bug), not results.**
Both stopped on the trainer's non-finite-gradient guard before any weight
changed (E1 at epochs 5–8, E1b at 3–4, 4/4 bundles each). A capture run
saved E1b's failing state: one derivative row's i_d output reached inner
126. The port evaluated the chain-rule factor in float32, where `sinh`
overflows above ~89 and `hypot`'s gradient at an infinite current is NaN.
In float64 the same state gives the same loss (5.6301) and finite gradients
(max 7.2), so the port now evaluates the factor in float64 like the J loss.
The earlier explanation, that the origin rows' label scale caused E1's
failure, is retracted. E1b was registered on that wrong explanation; it
still runs as registered and tests whether origin rows matter to S10.
Both re-run at the fixing commit against O″, an O control retrained there.

E1b and E4 train at a later commit than the first batch, so each is screened
against O′, an O control retrained at that commit. O′ must reproduce O
bit-for-bit.

E6 trains the same mechanism as the accuracy plan's proposal 5; its result is
reported here and does not reorder that plan.

Charge-Jacobian labels reuse the current sidecar's frozen rows and
partitions. Each label is OSDI's Schur-condensed imaginary admittance at
ω = 1 rad/s and must match a ±0.1 mV central difference of the stored
charges within 5e-3 relative + 1e-21 F + 1e-4 of the matrix's largest
entry; any mismatch fails the bundle. Rows with |Vds| ≤ 0.1 mV are neither
checked nor supervised.

Label-rule history, all before any E4 training. The first rule (1e-3
relative, no matrix term, all rows) failed a 40-group pilot on two hot,
strongly-on TSMC12 PMOS rows whose unsupervised ∂q_b/∂V_s entries were
~6e-21 F against ~1e-15 F maxima, so the matrix term was added. The full run
then passed both NMOS bundles but failed TSMC5 PMOS (253 rows) and TSMC12
PMOS (4 rows). 211 of those rows sit at |Vds| ≤ 0.1 mV, where OSDI's matrix
and the stored charges disagree by ~0.2% even in ∂q_d/∂V_g. The derivative is
ambiguous at the source/drain symmetry point, so those rows are excluded. The
other 46 are hot C_gg entries off by at most 0.24% of the matrix scale, so the
relative tolerance became 5e-3.

### Not re-tried

- V7.6.4 cycle 3 (LDO pass-current correction), 4 (differentiable LDO
  curves), 6–8 (cold-state residual/step distillation) and 9–15 (local
  current/Jacobian adapters) need the AnalogGym bench, LDO cold-state traces
  or runtime adapter hooks removed in V7.6.4–V7.6.6. Rebuilding them is a
  new mechanism, not a re-try.
- Cycle 5 (0.1 V LEVEL=75 Newton cap) is already the solver default for
  full-terminal NN devices, so every current measurement includes it.

## Progress

- [x] Opt-in code and tests (E1, E2/E3 on DirectNet, E4 loss and labels, E7); 1,452 collected tests pass, none skipped (`e091cd3`)
- [x] Batch 1 at `e091cd3`: C, O, E1–E3, E5–E7 launched; E1 ERROR 4/4
- [x] E1b and the charge-label rule (`a058120`; 1,458 tests pass); charge sidecars published for all four bundles (28–30k supervised rows each)
- [x] Batch 2 at `a058120`: O′, E1b, E4 launched
- [ ] Control reproduction and rejection screens (`results/retry/post_training.py`)
- [ ] Origin, Miller and pilot gates for survivors
- [ ] Report in `docs/accuracy/`
