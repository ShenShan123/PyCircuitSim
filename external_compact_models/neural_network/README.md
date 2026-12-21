# Neural compact-model package

This package contains the shared data, normalization, model, loss, training,
and evaluation code for PyCircuitSim's two full-terminal compact-model families.

| tag | LEVEL | architecture | output contract |
|---|---:|---|---|
| `dnf` | 75 | DirectNet MLP | full-terminal six-surface |
| `tff` | 76 | BSIM-AR causal Transformer or experimental encoder–decoder | full-terminal six-surface |

The repository [README](../../README.md) owns environment setup, dataset
generation, training commands, checkpoint selection, and the five-stage
verification workflow. Current measurements and qualification decisions live
in [`docs/accuracy/`](../../docs/accuracy/).

The root [`main.py`](../../main.py) provides a shared interface for
independent `data`, `train`, and `evaluate` stages and their combined `flow`.
Start with the [root workflow guide](../../README.md#tutorial-overview)
for isolated run directories, GPU selection and previews. See the
[commercial modelcard paths](../../README.md#commercial-modelcard-paths) and
[results by testcase tier](../../README.md#results-by-testcase-tier).
Generator and trainer argument definitions are shared in
[`../cli_options.py`](../cli_options.py). The root CLI exposes those settings,
named training recipes, and evaluation selection by device suite/circuit name.
The versioned campaign tools continue to own their release inventories.
The [V7.7.5 cleanup](../../docs/CHANGELOG.md#v775--repository-cleanup) removed
unused helpers and retired report scaffolding. It did not retrain or promote
these models; the repository README owns the current package version.

The [V7.7.2 campaign](../../docs/CHANGELOG.md#v772--complete-four-terminal-model-refresh-training-complete-2026-09-11) regenerated the dataset and retrained both
families at all four sizes; training closed on 2026-09-11. Its bundles are
tracked in [`released_checkpoints/v772_r2/`](../../released_checkpoints/README.md).

## Package boundaries

```text
external_compact_models/neural_network/
├── cli/train.py       unified training entry point
├── config.py          technology vocabularies, paths, and size configuration
├── data/              dataset contracts, loading, sampling, normalization, and technology-label sidecars
├── eval/              physical-unit metrics
├── losses/            physical-space training losses
├── models/            DirectNet and BSIM-AR implementations
├── training/          shared training and checkpoint lifecycle
└── checkpoints/       standalone trainer's default runtime bundles (ignored)
```

PyCMG generates source-relative training data from the same BSIM-CMG OSDI
binary used by NGSPICE ground truth. `data/contracts.py` owns the ordered
six-surface schema; `data/normalize.py` owns transforms and persisted
normalization statistics. Runtime model classes own conversion of their full
terminal Jacobians to physical units; the old scalar
`denormalize_derivative()` API was removed. Use `NormStats.load()` to load
statistics and `normalizer_for(stats.mode)` to select the matching transform.

Root workflow runs store datasets, checkpoints, logs, and evidence under their
isolated `results/<run>/` directory. See the root
[artifact policy](../../README.md#performance-and-artifact-policy) before
removing local outputs or reusing a preserved comparison.

## Full-terminal contract

LEVEL=75/76 learn `i_d`, `i_g`, `i_b`, `qd`, `qg`, and `qb`. Source
current and charge are reconstructed analytically to preserve closure. The
canonical dataset and normalization order is
`i_d,i_g,i_b,qd,qg,qb`; BSIM-AR emits the same surfaces in its declared
autoregressive order and records that order in the configuration sidecar.

`models/encoder_decoder.py` reuses the BSIM-AR context tokenizers and heads
with a bidirectional context encoder and a causal cross-attention decoder.
Its four capacities match the existing causal model's total parameter budgets.
The sidecar records architecture, encoder/decoder depths, actual parameter
count, and the matching budget. Missing architecture fields retain the
existing decoder-only interpretation; unknown architecture names fail.
Training and deployment keep the shared terminal order and full input
derivatives. The [root training guide](../../README.md#configure-each-stage-with-arguments)
owns selection and campaign commands.

Every campaign-ready full-terminal bundle is checksum bound to its clean-source
dataset:

- DirectNet: `_best.pt`, `_norm.npz`, `_best.pt.complete`.
- BSIM-AR: `_best.pt`, `_norm.npz`, `_config.npz`, `_best.pt.complete`.

A bare checkpoint is best-so-far output, not a completed model. Training and
inference reject missing, stale, dirty-source, or checksum-mismatched bundles.

## Development checks

The [root test guide](../../tests/README.md) maps runtime, training, and
provenance contracts. The [PyCMG guide](../bsim_cmg/README.md) describes the
separate evaluator suite. LEVEL=73/74 checkpoints and their 13-output
compatibility paths are intentionally unsupported; their reports remain in
Git history at the revision recorded by the cleanup ledger. Named training
recipes are still supported, but the shared report builder publishes only
clean LEVEL=75/76 reports.
