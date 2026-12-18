# Released checkpoint bundles

These are NN compact-model bundles tracked in Git since V7.8.1 (user decision,
2026-12-16). Every other dataset and checkpoint stays ignored. Each directory
is a complete checkpoint root, so point `BSIMAR_CHECKPOINT_DIR` at one
directory, never at their parent. The encoder–decoder and decoder-only
families both write `tff` stems, so they must not share a root.

| Directory | Bundles | Provenance |
|---|---|---|
| `v780_ed/` | Encoder–decoder BSIM-AR (LEVEL=76, opt-in): all 36 V7.8.0 campaign bundles, 5 technologies × 4 sizes × NMOS/PMOS less TSMC7 large and XL | Dataset source `c617d9c`, seed 42, except TSMC16 XL NMOS (seed 43, user 2026-12-14). The small, medium and first five large bundles were trained at `c617d9c`. XL and the TSMC6, TSMC12 and TSMC16 large pmos bundles use the resume trainer `8bf8d88` |
| `v772_r2/` | V7.7.2 DirectNet (`dnf`, LEVEL=75) and decoder-only BSIM-AR (`tff`, LEVEL=76): 5 technologies × 4 sizes × NMOS/PMOS | Dataset source `6be8334`. This is the `r2` arm of the V7.8.0 evaluation |

A bundle consists of these files:

- `{stem}_best.pt`: the weights.
- `{stem}_norm.npz`: the normalization statistics.
- `{stem}_config.npz`: the architecture sidecar, where the family needs one.
- `{stem}_best.pt.complete`: the completion marker. It records the dataset,
  the training identity and the SHA-256 of the other files.

`SHA256SUMS` in each directory covers every file in that directory. Check it
with `sha256sum -c SHA256SUMS`.

TSMC7 has no large or XL encoder–decoder bundle, because TSMC7 and TSMC6
share one training dataset. Only TSMC technologies are supported.

Status and scores are tracked in the
[V7.8.0 plan](../docs/plans/2026-12-08-v780-encoder-decoder-regate.md).
Per-family accuracy is in [`docs/accuracy/`](../docs/accuracy/README.md).
