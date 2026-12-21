# PyCircuitSim

PyCircuitSim is a pure-Python, SPICE-like circuit simulator for BSIM-CMG and
neural compact models. NGSPICE running the identical BSIM-CMG OSDI model is
ground truth for every accuracy claim.

Current release: **V7.8.2**.

V7.8.2 adds an [opt-in DirectNet ensemble](#directnet-ensemble) for LEVEL=75.
It combines the released medium, large and XL models for each technology and polarity.
The [comparison](docs/accuracy/v782-ensemble.md) covers improvements, regressions
and convergence. Single-model defaults and the V7.8.0 scores remain in place.

V7.8.0 adds an opt-in encoder–decoder variant of BSIM-AR (LEVEL=76),
parameter-matched to the default decoder-only model. The full re-run of data,
training and evaluation finished on 2026-12-19
([report](docs/accuracy/v780-evaluation.md),
[plan](docs/plans/2026-12-08-v780-encoder-decoder-regate.md)). Published NN
scores now come from that V7.8.0 campaign, which scores the same V7.7.2-trained
bundles on runtime `c617d9c`; it replaced V7.7.6. This release promotes no
checkpoint.

V7.7.9 made NN evaluation faster by default (bit-identical) and added four
opt-in speed knobs: `PYCIRCUITSIM_NN_BATCHED_VJP`,
`PYCIRCUITSIM_NN_LAGGED_JACOBIAN`, `PYCIRCUITSIM_NN_BATCHED_DEVICES` and
`PYCIRCUITSIM_NN_DEVICE_BYPASS`. Each needs a full accuracy re-gate before it
can be enabled. The [changelog](docs/CHANGELOG.md) records the evidence.

## Documentation map

- This file owns setup, commands, netlist use, and the five-stage workflow.
- [`AGENTS.md`](AGENTS.md) owns implementation and debugging contracts.
- [`docs/CHANGELOG.md`](docs/CHANGELOG.md) owns outcomes and dead ends.
- [`docs/accuracy/README.md`](docs/accuracy/README.md) indexes measurements;
  [`docs/accuracy/methodology.md`](docs/accuracy/methodology.md) defines gates.
- [`circuit_templates/README.md`](circuit_templates/README.md) owns templates;
  [`tests/README.md`](tests/README.md) owns test organization.
- [`PyCMG`](external_compact_models/bsim_cmg/README.md) and
  [`neural_network`](external_compact_models/neural_network/README.md) explain
  package APIs and boundaries; [`ASAP7`](PDKs/ASAP7/README.md) indexes the
  tracked reference cards.

## Model levels

| LEVEL | Model | Role |
|---:|---|---|
| 72 | BSIM-CMG through PyCMG/OSDI | Ground-truth reference adapter |
| 75 | DirectNet | Single MLP by default, weighted ensemble opt-in |
| 76 | BSIM-AR | Six-surface autoregressive NN (a Transformer; decoder-only by default, encoder–decoder opt-in) |

Supported analyses are `.op`, `.dc`, `.ac`, and `.tran`. Components include
resistors, capacitors, inductors in DC/AC, independent sources, PULSE sources,
LEVEL=72/75/76 MOSFETs, and flattened subcircuits. The retired LEVEL=73/74
families fail explicitly.

## Tutorial overview

The tutorial takes one technology from ground truth to an evaluated NN
compact model. Each stage is a separate script in the repository root, and
all four share one run directory, `results/tutorial`:

| Stage | Script | What it does | Output under `results/tutorial/` |
|---|---|---|---|
| 0 | — | Set up the environment and build the OSDI model | — |
| 1 | `simulate_reference.py` | Simulate the test circuits in NGSPICE with BSIM-CMG | `reference/` |
| 2 | `generate_data.py` | Sweep BSIM-CMG into NN training datasets | `data/` |
| 3 | `train_models.py` | Train DirectNet and/or BSIM-AR | `checkpoints/` |
| 4 | `evaluate_models.py` | Score the NN models against NGSPICE on the same circuits | `evaluation/` |

The shortest complete run, TSMC5 with the small DirectNet model:

```bash
conda activate pycircuitsim
python simulate_reference.py --tech tsmc5             # ~30 s
python generate_data.py --tech tsmc5 --workers 8      # ~15-20 min
python train_models.py --tech tsmc5 --gpus 0          # ~15-30 min on one GPU
python evaluate_models.py --tech tsmc5                # ~0.4 CPU-hours over 35 jobs
```

Every NN model is trained for one technology, so every stage requires
`--tech`; only the `--list` modes run without it. Every script prints its
options with `--help`. Stages 2–4 accept `--dry-run`,
which prints each command and output path without running or writing
anything. The defaults are `--tech tsmc5`, `--model direct`, `--size small`
and `--run-dir results/tutorial`. Pass the same `--tech`, `--model`, `--size`
and `--run-dir` to every stage you run.

Two rules apply to stages 2–4. They write campaign-grade evidence, so:

- **They require a clean, committed Git worktree.** `git status --porcelain`
  must print nothing; executable-bit (mode) changes count. Datasets record
  their source commit, and training rejects data from a dirty source.
- **They never overwrite artifacts.** Use a new `--run-dir` for a new
  experiment.

Stage 1 writes reference waveforms for inspection and works in any worktree.

## 0. Set up the environment

Requirements: a conda environment named `pycircuitsim`, Python 3.10+, PyTorch,
NGSPICE 45.2+ with OSDI, OpenVAF, and a built
`external_compact_models/bsim_cmg/build/osdi/bsimcmg.osdi`.

```bash
http_proxy=http://127.0.0.1:2080 \
https_proxy=http://127.0.0.1:2080 \
git clone https://github.com/ShenShan123/PyCircuitSim.git
cd PyCircuitSim

conda create -n pycircuitsim --override-channels \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main \
  python=3.10
conda activate pycircuitsim

pip install -r requirements.txt \
  -i https://pypi.tuna.tsinghua.edu.cn/simple

pip install torch -i https://pypi.tuna.tsinghua.edu.cn/simple
```

Build and verify the reference model:

```bash
cd external_compact_models/bsim_cmg
mkdir -p build
cd build
cmake ..
cmake --build . --target osdi
cd ../../..

python tests/single_devices/verify_bsimcmg_op.py
python -m pytest -q tests
```

### Commercial modelcard paths

Place each licensed BSIM-CMG source file at the following **case-sensitive
path relative to the repository root** before running stage 1 or 2. For a
single technology, only its row is needed. The full matrix uses all five.

| `--tech` | Commercial modelcard |
|---|---|
| `tsmc5` | `PDKs/TSMC5/cln5_1d2_sp_v1d2_2p2.l` |
| `tsmc6` | `PDKs/TSMC6/cln6_1d8_sp_v1d0_2p2.l` |
| `tsmc7` | `PDKs/TSMC7/cln7_1d8_sp_v1d2_2p2.l` |
| `tsmc12` | `PDKs/TSMC12/cln12ffcll_1d8_sp_v1d0_2p4.l` |
| `tsmc16` | `PDKs/TSMC16/crn16ffcll_1d8_sp_v1d0_2p1.l` |

The [PyCMG registry](external_compact_models/bsim_cmg/pycmg/tech.py) loads
the main `.l` file. A companion `*_usage.l` file cannot replace it. PyCMG
generates geometry-specific cards in `external_compact_models/bsim_cmg/build/modelcards/`.
Keep the private cards out of Git. The tracked ASAP7 files serve as fixtures
for reference checks only.

`NGSPICE_BIN` selects the reference executable (default
`/usr/local/ngspice-45.2/bin/ngspice`). Standalone PyCMG tests accept
`ASAP7_MODELCARD` as a file or directory override. Record any override with
the evidence. Access Tsinghua's `.cn` package mirrors directly and use the
inline proxy for foreign services such as GitHub.

## 1. Simulate the test circuits with the ground-truth model

The test circuits are small, parameterized topologies chosen for what they
demand of a compact model, not for what they are used for. Each lives once
in [`circuit_templates/`](circuit_templates/README.md), and
`tests/common/simple_circuit_catalog.py` declares its analyses and metrics.
The tiers form a difficulty ladder. Each tier removes one more support the
deck gives the model:

| Tier | The deck still supplies | Circuits (`*` = scored qualification gate) |
|---|---|---|
| L1 primitives | every bias and one passive load | `common_source_nn`, `source_follower`, `common_gate`, `diode_load` |
| L2 stages | every gate rail | `sram_snm`\*, `inverter_energy`, `current_mirror`, `transmission_gate_dc`, `diffpair_ideal`, `diffpair_active`, `cascode_stack`, `nand2`, `nor2` |
| L3 blocks | the supply only | `ring_osc`\*, `opamp`\*, `switchcap`\*, `diffpair_active_load`, `sram6t_modes`, `opamp_rejection`, `bias_tree_fanout_17t`, `beta_multiplier`, `self_biased_cascode`, `self_biased_cascode_pmos` |
| L4 systems | the supply and a reference | `unity_gain_buffer`, `ota_5t_buffer`, `multistage_buffer_12t`, `ldo_regulator` |

L0, a single device biased from ideal sources, is covered by the device
suites in stage 4.

Simulate every circuit for TSMC5 with NGSPICE on BSIM-CMG (LEVEL=72):

```bash
python simulate_reference.py --list          # circuits and their analyses
python simulate_reference.py --tech tsmc5     # all 27 circuits, 73 analyses
python simulate_reference.py --case ring_osc opamp --tech tsmc5 tsmc12
```

| Option | Default | Meaning |
|---|---|---|
| `--case NAME ...` | all | Circuits to simulate |
| `--tech T ...` | required | Any of `tsmc5 tsmc6 tsmc7 tsmc12 tsmc16` |
| `--run-dir DIR` | `results/tutorial` | Output root; must be under `results/` |

Each analysis writes to
`results/tutorial/reference/<tier>/<TECH>/<circuit>/<analysis>/`:

- `reference.sp`: the NGSPICE deck, with the analysis card as a comment
- `trace.csv`: the accepted waveform; AC signals keep real and imaginary
  parts
- `trace.png`: the waveform, or magnitude in dB for AC
- `ngspice/`: the baked modelcard, runner deck and raw NGSPICE output

`reference/summary.json` lists every analysis with status `ok` or `error`. The
script exits 0 only when every analysis completed. It continues past a
failure and exits 1 at the end.

These decks are not a separate copy of the circuits. The script calls the
harness function that every stage-4 circuit gate uses for its reference side,
`run_reference_analysis` in `tests/common/simple_circuit_harness.py`. A
collected test pins the deck it simulates to the frozen render hashes the
gates use. One known inconsistency predates this release. The scored `opamp`
gate rounds its bias and sweep voltages to 1 mV on TSMC5/6/7, while the
catalog renders them at full precision (for example 0.2925 V against
0.293 V). Stage 1 shows the catalog deck.

## 2. Generate the datasets

The NN models learn BSIM-CMG itself. For each technology and polarity,
`generate_data.py` evaluates BSIM-CMG through PyCMG (the same OSDI binary
NGSPICE loads) over:
- every threshold-voltage variant and geometry bin, except unstable NFIN=1
  bins;
- three temperatures: 248.15, 300.15 and 398.15 K;
- a grid of source-relative terminal voltages, densified on the saturation
  plateau, with inverter-trip and subthreshold-off overlays.

```bash
python generate_data.py --tech tsmc5 --dry-run
python generate_data.py --tech tsmc5 --workers 8
python generate_data.py --tech tsmc5 tsmc12 --workers 8
```

| Option | Default | Meaning |
|---|---|---|
| `--tech T ...` | required | Technologies; one NMOS and one PMOS dataset each |
| `--workers N` | `4` | Generator processes per dataset |
| `--run-dir DIR` | `results/tutorial` | Run root; data goes to `<run-dir>/data` |
| `--dry-run` | off | Print commands only |

Each dataset stores six independent surfaces per bias point: terminal currents
`i_d, i_g, i_b` and charges `qd, qg, qb`. Source current and charge follow
from KCL and charge conservation. Outputs per technology:

- `tsmc5_dnf_{nmos,pmos}.npz`: the samples. The V7.7.2 TSMC5 NMOS set has
  5.97 M rows (1.2 GB) and took about 8 minutes.
- `*.npz.complete`: a checksum-bound completion marker. Training refuses a
  dataset without it.
- `*_tech_variant_labels.*`: label sidecars used by training and evaluation.

The `dnf` tag is architecture-neutral; both model families train on these
files. Bias points where PyCMG's internal-node solve fails, or where a current
exceeds 1 A, are rejected and recorded.

## 3. Train the NN compact models

Two model types are available:

- **DirectNet** (`--model direct`, LEVEL=75): an MLP. It maps the four
  source-relative terminal voltages, log2 NFIN, L and temperature, plus a
  learned technology/VT embedding, to all six surfaces in one forward pass.
  It is fast and the default.
- **BSIM-AR** (`--model transformer`, LEVEL=76): a causal Transformer.
  It embeds voltage, geometry and technology as three context tokens, then
  generates the six surfaces autoregressively, each conditioned on the ones
  before it. Training is teacher-forced; validation uses the deployed rollout.
  An encoder–decoder variant (V7.8.0) encodes the three context tokens
  bidirectionally and decodes the six surfaces through cross-attention. Each
  size matches the decoder-only model's trainable parameters within 1%. Select
  it with `python main.py train --tech tsmc5 --model transformer
  --transformer-architecture encoder-decoder`. Both variants write `tff` bundles, so keep them in separate
  `--run-dir`s. The configuration sidecar records the variant; older bundles
  load as decoder-only.

Train each type for TSMC5 on GPU 0:

```bash
python train_models.py --tech tsmc5 --model direct --gpus 0
python train_models.py --tech tsmc5 --model transformer --gpus 0
python train_models.py --tech tsmc5 --model direct transformer --size small medium --gpus 0 2
```

| Option | Default | Meaning |
|---|---|---|
| `--model M ...` | `direct` | `direct` (DirectNet) and/or `transformer` (BSIM-AR) |
| `--size S ...` | `small` | `small medium large xl` size presets |
| `--tech T ...` | required | Technologies with a stage-2 dataset; one model per technology |
| `--gpus ID ...` | CPU | Physical GPU IDs; jobs are spread one per GPU |
| `--epochs N` | preset | Override the epoch budget, e.g. `--epochs 3` for a smoke run |
| `--run-dir DIR` | `results/tutorial` | Run root; bundles go to `<run-dir>/checkpoints` |
| `--dry-run` | off | Print commands only |

Size presets. Parameter counts are for TSMC5. Training times are TSMC5 NMOS
on one A100 from the V7.7.2 campaign; DirectNet stops early, so large can
finish before medium:

| Size | DirectNet | BSIM-AR |
|---|---|---|
| small | 4×128 hidden, 56 k params, ≤80 epochs, 7–16 min | 3 layers, d=128, 0.67 M params, ≤60 epochs, ~45 min |
| medium | 6×256 hidden, 0.34 M params, ≤200 epochs, ~35 min | 4 layers, d=192, 1.9 M params, ≤150 epochs, ~3 h |
| large | 7×384 hidden, 0.90 M params, ≤800 epochs, ~30 min | 6 layers, d=256, 5.0 M params, ≤300 epochs, ~19 h |
| xl | 9×512 hidden, 2.1 M params, ≤800 epochs, ~1 h | 8 layers, d=384, 14.8 M params, ≤300 epochs, ~34 h |

Each training job writes one bundle per polarity, named
`<tech>_<tag>_<size>_<device>` with tag `dnf` (DirectNet) or `tff` (BSIM-AR):

- `tsmc5_dnf_small_nmos_best.pt`: the weights;
- `*_norm.npz`: the input/output normalization and the certified input box;
- `*_best.pt.complete`: the checksum-bound completion marker;
- `*_config.npz`: the architecture (BSIM-AR only).

The runtime rejects an incomplete bundle. Seed 42 and EMA weight averaging are
the defaults (the `clean` recipe). Other recipes and every trainer option are
under [Configure each stage with arguments](#configure-each-stage-with-arguments).

To use a trained model in your own netlist, point the runtime at the bundle
directory and pin the stems:

```bash
export BSIMAR_CHECKPOINT_DIR="$PWD/results/tutorial/checkpoints"
export PYCIRCUITSIM_NN_CHECKPOINT_DNF_NMOS=tsmc5_dnf_small_nmos
export PYCIRCUITSIM_NN_CHECKPOINT_DNF_PMOS=tsmc5_dnf_small_pmos
```

Use `TFF` in the variable names for LEVEL=76. A missing pin target raises an
error. Without pins, the parser searches complete bundles for the selected
technology and polarity in order of `large`, `medium`, `small`, then `xl`.
The runtime rejects biases outside the certified box and untrained temperatures.

### DirectNet ensemble

Build self-contained LEVEL=75 bundles from the [released weights](released_checkpoints/README.md).
No training dataset or GPU is needed. Choose a fresh output directory under
`results/`. The command accepts multiple technologies.

```bash
python scripts/build_directnet_ensemble.py --tech tsmc5 \
  --output-dir results/v782/checkpoints
export BSIMAR_CHECKPOINT_DIR="$PWD/results/v782/checkpoints"
export PYCIRCUITSIM_NN_CHECKPOINT_DNF_NMOS=tsmc5_dnf_ensemble_nmos
export PYCIRCUITSIM_NN_CHECKPOINT_DNF_PMOS=tsmc5_dnf_ensemble_pmos
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYCIRCUITSIM_TORCH_THREADS=1
python tests/simple_circuits/verify_nn_ac.py --tech TSMC5
```

The last command requires the stage 0 reference setup. Use the same pins with
`python main.py simulate circuit.sp -o results/my-circuit` and ordinary
`LEVEL=75 TECH=tsmc5 VT=...` declarations. Change both pins when switching
technologies. The training and evaluation front ends clear inherited pins.
To return to automatic selection, unset both pins and point
`BSIMAR_CHECKPOINT_DIR` at a single-model root.

The packer checks each source bundle and requires identical dataset identity,
normalization and support bounds within each polarity. The runtime combines
each of the six normalized outputs with weights ¼ medium, ½ large and ¼ XL
before the inverse asinh transform. All three networks contribute to the
current and charge Jacobians. Each evaluation runs three networks.

To reproduce the [V7.8.2 screen](docs/accuracy/v782-ensemble.md) from a
clean checkout with the commercial cards installed, run the following in
a fresh shell with all experimental flags off. The job list includes each
single model as a control. The two commit pins identify the original
dataset and the current evaluation runtime.

```bash
run="$PWD/results/v782-screen"
python scripts/build_directnet_ensemble.py --tech tsmc5 tsmc6 tsmc7 tsmc12 tsmc16 \
  --output-dir "$run/checkpoints"
ln -s "$PWD"/released_checkpoints/v772_r2/*_dnf_{medium,large,xl}_* "$run/checkpoints/"
for test in diode_load current_mirror cascode_stack common_gate common_source_nn \
            source_follower transmission_gate_dc; do
  for tech in TSMC12 TSMC7 TSMC5 TSMC6 TSMC16; do
    for variant in medium large xl ensemble; do
      echo "dnf $variant $tech verify_circuit_topologies__${test} 1"
    done
  done
done > "$run/jobs.txt"
V710_DATASET_SOURCE_COMMIT="$(git rev-parse 6be8334)" \
V710_EVALUATION_RUNTIME_COMMIT="$(git rev-parse HEAD)" \
BSIMAR_CHECKPOINT_DIR="$run/checkpoints" V710_OUT="$run" \
V710_SCRATCH="$run/artifacts" JOBS="$run/jobs.txt" PAR=18 \
NN_PY="$(which python)" bash scripts/v710_regate.sh
python scripts/v710_regate_collect.py --root "$run" --require-manifest
```

## 4. Evaluate the models on the same test circuits

`evaluate_models.py` runs, for every selected model, size and technology:
- the 27 stage-1 circuits;
- the device suites (L0 single devices, the CS-amplifier and opamp AC, the
  inverter transient, and the flat-versus-nested subcircuit check);
- the source-frame canary.

That is 35 jobs per model/size/technology. Each job renders the NN deck and
the NGSPICE reference deck from the same template, simulates both and scores
the difference. Circuit jobs first check that both decks describe the same
physical circuit.

```bash
python evaluate_models.py --list                     # case names, groups, tiers
python evaluate_models.py --tech tsmc5 --dry-run
python evaluate_models.py --tech tsmc5               # DirectNet small, TSMC5
python evaluate_models.py --tech tsmc5 --model transformer --case ring_osc opamp nand2
python evaluate_models.py --tech tsmc5 --model direct transformer --size small --parallel 16
```

| Option | Default | Meaning |
|---|---|---|
| `--model M ...` | `direct` | Families to evaluate; their bundles must exist |
| `--size S ...` | `small` | Size presets to evaluate |
| `--tech T ...` | required unless `--list` | Technologies |
| `--case NAME ...` | all | Circuits and device suites (see `--list`) |
| `--parallel N` | `4` | Concurrent jobs; each is pinned to one CPU thread |
| `--data-dir DIR` | `<run-dir>/data` | Dataset root, used for the geometry-coverage guard |
| `--checkpoint-dir DIR` | `<run-dir>/checkpoints` | Bundle root |
| `--run-dir DIR` | `results/tutorial` | Run root; reports go to `<run-dir>/evaluation` |
| `--dry-run` | off | Print commands only |

Scored inference is pinned to the CPU with one OpenMP, MKL and Torch thread,
so results do not depend on the host. The cost comes almost entirely from
BSIM-AR. In V7.7.6, the 35 retained jobs per technology took:

| Size | DirectNet cell-hours | BSIM-AR cell-hours | Longest BSIM-AR job |
|---|---:|---:|---:|
| small | 0.4 | 23 | 21 h |
| medium | 0.6 | 37 | 24 h |
| large | 0.8 | 52 | 20 h |
| xl | 1.7 | 124 | 46 h |

Wall time cannot drop below the longest single job. Select cases with `--case`
when iterating on BSIM-AR.

### Results by testcase tier

Both stages use the [template tiers](circuit_templates/README.md). For example,
a TSMC5 NAND2 reference is under `results/tutorial/reference/L2_stages/TSMC5/nand2/`.
Its evaluation appears in `results/tutorial/evaluation/L2_stages/REPORT.md`.

```text
results/tutorial/evaluation/
├── job_lists/       jobs_<tier>.txt for each selected tier
├── L0_devices/      device DC, integrity and lifted-source checks
├── L1_primitives/   four primitive circuits and common-source AC
├── L2_stages/       nine stages and inverter VTC/transient
├── L3_blocks/       ten blocks and Miller opamp AC
├── L4_systems/      four closed-loop systems
└── subcircuits/     flat and hierarchical netlist equivalence
```

Each selected directory contains `REPORT.md`, `data.json`, the campaign
manifest and collection provenance, logs under `<tag>/<size>/<tech>/`, and
isolated decks and traces under `artifacts/<cell>/`. Standalone gates use
`results/tests/<tier>/`. A tier describes the circuit. The case's role
determines whether it contributes to a qualification score.

In the [V7.8.0 archive](docs/accuracy/v780-evaluation.md#artifacts), each
`results/v780_campaign/eval/<arm>/<family>/<size>/` has the same tier folders.
The original cross-tier collections remain under `evidence/` with their
unchanged hashes. The tier summaries are views of those measurements.

How to read a report:
- **Gates.** The four `*` circuits and the device gates have frozen pass
  thresholds, for example ring-oscillator period within 5% and opamp gain
  within 10%. Diagnostic circuits report NRMSE, MRE, R², maximum error and a
  domain metric (delay, gain, bandwidth, margin) without a threshold.
- **`ERROR` rows.** A solve that did not converge, or left the model's
  certified box, is an `ERROR` row. It keeps its place in the denominator and
  never enters an average. Convergence and accuracy are reported separately.
- **Exit codes.** **0** means every requested job completed with no
  FAIL/ERROR. **1** means evaluation completed with scientific FAIL/ERROR
  rows. **2** means invalid options, missing prerequisites or incomplete
  evidence. **130** means the run was interrupted.

Gate definitions and metric meanings are in
[`docs/accuracy/methodology.md`](docs/accuracy/methodology.md).

`--data-dir` and `--checkpoint-dir` evaluate bundles from another run,
provided they were trained from the current source. The preserved
V7.7.2-trained bundles behind the published scores were not: they come
from source `6be8334`. `evaluate_models.py` accepts an older dataset source
only when every tracked model, runtime and template file is unchanged, and
that stopped being true before V7.7.8. Score those bundles as an explicitly
distinct runtime arm through the low-level dispatcher, as the V7.7.6 and
V7.8.0 campaigns did. This also needs a clean worktree.

```bash
RUN=results/eval_v772_bundles
python scripts/v710_regate_jobs.py $RUN/job_lists --tech TSMC5 --tag dnf tff \
  --size small --omp 1
for jobs in "$RUN"/job_lists/jobs_*.txt; do
  tier=$(basename "$jobs" .txt)
  tier=${tier#jobs_}
  BSIMAR_CHECKPOINT_DIR="$PWD/released_checkpoints/v772_r2" \
  V710_DATASET_SOURCE_COMMIT=6be83348c1f5db6720d7504ed6dcea874a3a7418 \
  V710_EVALUATION_RUNTIME_COMMIT="$(git rev-parse HEAD)" \
  V710_OUT="$PWD/$RUN/$tier" V710_SCRATCH="$PWD/$RUN/$tier/artifacts" \
  JOBS="$PWD/$jobs" PAR=8 NN_PY="$(which python)" \
  bash scripts/v710_regate.sh || break
  python scripts/v710_regate_collect.py --root "$RUN/$tier" --require-manifest || break
done
```

A run reuses completed job logs when the source, selection and bundles still
match its manifest. Change the selection only in a new `--run-dir`.

## Run a netlist directly

```spice
.model nmos_ref NMOS (LEVEL=72 TECH=tsmc5 VT=lvt)
.model nmos_nn  NMOS (LEVEL=75 TECH=tsmc5 VT=lvt)
.model nmos_ar  NMOS (LEVEL=76 TECH=tsmc5 VT=lvt)
M1 out in 0 0 nmos_nn L=16n NFIN=10
.dc Vin 0 0.8 0.01
.end
```

`FAMILY=directnet` or `FAMILY=bsimar` may be supplied as an assertion, but
LEVEL uniquely selects the family. NN declarations require
`TECH` and `VT`; LEVEL=73/74 fail explicitly.

```bash
python main.py simulate path/to/deck.sp --output results/my-run
```

The original `python main.py path/to/deck.sp` invocation is also supported.
Netlist and simulation output paths remain relative to your current directory.

## Advanced reference

The four tutorial scripts are front ends to `main.py`, which exposes every
option. The sections below are for campaign operators and model experiments.

### Combined `main.py` workflow

`main.py` has `data`, `train` and `evaluate` subcommands, which the tutorial
scripts call, plus `flow` (alias `all`), which runs the three in order and
stops at the first failure:

```bash
python main.py flow --tech tsmc5 --run-dir results/my_first_nn --dry-run
python main.py flow --tech tsmc5 --run-dir results/my_first_nn --gpus 0
```

`main.py` defaults differ from the tutorial: run directory
`results/v773_nn`, and evaluation of the four qualification circuits and
eight other suites unless cases, groups or `--tiers` are named. Selections are space-separated; unknown
or duplicate entries fail.

| Option | Applies to | Purpose |
|---|---|---|
| `--run-dir results/NAME` | all stages | Run output root |
| `--tech tsmc5 tsmc7` | all stages (required) | TSMC5/6/7/12/16; data also accepts `all`. An unknown technology, VT variant or device type fails and lists the supported ones |
| `--data-dir PATH` | all stages | Explicit dataset root; default `<run-dir>/data` |
| `--model direct transformer` | train, evaluate, flow | LEVEL=75 and LEVEL=76 families |
| `--size small medium large xl` | train, evaluate, flow | Training size presets |
| `--recipe clean sub` | train, evaluate, flow | Named strategies; use the same selection for training and evaluation |
| `--checkpoint-dir PATH` | train, evaluate, flow | Explicit bundle root; default `<run-dir>/checkpoints` |
| `--device nmos` | data, train | One polarity; `flow` and evaluation require both |
| `--workers 8` | data, flow | Generator processes per dataset |
| `--gpus 0 1 2` | train, flow | Physical GPU IDs, resolved to UUIDs; one job per selected GPU |
| `--epochs 80 --batch-size 2048 --seed 42` | train, flow | Optional training overrides |
| `--tiers L2_stages L3_blocks` | evaluate, flow | Select whole [testcase tiers](#results-by-testcase-tier), including their diagnostics |
| `--device-suite nn_multi_tech_dc` | evaluate, flow | Named single-device suites |
| `--circuit ring_osc current_mirror` | evaluate, flow | Named circuit cases; required tiers are chosen automatically |
| `--evaluation-group single_devices` | evaluate, flow | All cases in a group; also accepts `simple_circuits` |
| `--list-cases` | evaluate, flow | List names, groups, tiers and roles without running |
| `--parallel 4` | evaluate, flow | Concurrent single-thread CPU gate jobs |
| `--ngspice /path/to/ngspice` | evaluate, flow | OSDI-capable reference executable; also reads `NGSPICE_BIN` |
| `--dataset-source-commit FULL_SHA` | evaluate | Older dataset source; the exact source-inventory comparison still applies |
| `--dry-run` | all stages | Print commands, paths and per-job environment changes |

For both families across the full technology and size matrix:

```bash
python main.py flow --run-dir results/full_matrix \
  --tech tsmc5 tsmc6 tsmc7 tsmc12 tsmc16 \
  --model direct transformer --size small medium large xl \
  --gpus 0 1 2 --workers 8 --parallel 8 \
  --tiers L0_devices L1_primitives L2_stages L3_blocks L4_systems subcircuits --dry-run
```

`main.py` resolves workflow paths relative to the repository, even when it is
invoked from another directory. Every child process uses the invoking Python
interpreter, and no conda switch happens implicitly. The workflow clears
inherited checkpoint pins and numerical experiment flags for its children.
The geometry guard runs before evaluation against the selected technologies
and dataset root. Evaluation uses OMP=1 catalog cells only. It is a scoped
result, not the full release campaign with its OMP=2/4 stability probes.

### Configure each stage with arguments

The root CLI and backend CLIs share their argument definitions in
[`external_compact_models/cli_options.py`](external_compact_models/cli_options.py).
All generator and trainer settings are exposed. On `data` and `train`, use
the backend's ordinary option names. The `--data-*` and `--train-*` forms
also work and keep settings separate in a combined `flow`:

```bash
python main.py data --help
python main.py train --help

python main.py flow --run-dir results/custom_nn --tech tsmc5 \
  --data-sampler grid --data-grid-per-axis 30 --data-vbs-levels 5 \
  --data-temperatures 248.15,300.15,398.15 --data-seed 17 \
  --model transformer --size small --recipe clean --gpus 0 \
  --train-subthresh --train-lam-subthresh 0.1 --train-swa-mode ema \
  --train-class-weights subvt_off=3.0 --train-seed 42 \
  --device-suite nn_multi_tech_dc terminal_integrity \
  --circuit ring_osc current_mirror --dry-run
```

Shared identity and path options keep their short names: `--tech`,
`--device`, `--data-dir`, `--checkpoint-dir`, `--model` and `--size`.
`--tech-scope`, `--device-type` and `--n-workers` are accepted aliases;
generation workers use `--workers`. On `flow`, `--seed` controls training and
`--data-seed` controls generation. Explicit arguments override the selected
recipe.

| Generator configuration | Arguments |
|---|---|
| Variants and technology selection | `--variants`, `--exclude-techs` |
| Temperature and repeatability | `--temperatures` (comma-separated Kelvin), `--seed` |
| Sampler and voltage coverage | `--sampler grid\|lhs`, `--n-lhs-samples`, `--voltage-box-factor` |
| Grid and densification | `--grid-per-axis`, `--vbs-levels`, `--hot-per-axis`, `--jitter-sigma-frac` |
| Targeted overlays | `--enable-inv-trip`, `--enable-subvt-off` |
| Experimental overlays (disabled by default) | `--overshoot-per-axis`, `--n-vbs-lhs` (nonnegative counts; 0 disables) |
| Progress output | `--quiet` |
| Evaluation tolerance and geometry sampling | `--dc-solve-tol`, `--max-l-ratio` |
| Output variants | `--version` |
| Rejected samples | `--allow-safety-rejections`, `--allow-rejected-points` |

The root defaults enable both targeted overlays and declared safety
rejections; `--no-data-enable-inv-trip`, `--no-data-enable-subvt-off` and
`--no-data-allow-safety-rejections` disable them. Every NN model is trained
for one TSMC technology. A
diagnostic run with
`--allow-rejected-points` writes artifacts that are not labelled
training-ready.

| Trainer configuration | Arguments |
|---|---|
| Explicit input and split | `--data`, `--max-rows`, `--split-mode combo\|random` |
| Optimizer and stopping | `--epochs`, `--batch-size`, `--lr`, `--patience` |
| Averaging and initialization | `--swa-mode none\|ema\|swa`, `--ema-decay`, `--init-from` |
| Precision and repeatability | `--amp`, `--cuda` (physical GPU 0), `--seed`; use `--gpus` for an explicit GPU list |
| Experimental drain transform | `--id-asinh-scale` (positive constant in amperes; refits drain mean/std on the training partition; train from scratch) |
| Schedule and snapshots | `--cosine-epochs` (horizon ≥ budget), `--save-epoch-snapshots` |
| Technology embeddings | `--num-tech-codes`, `--p-unknown` |
| Transformer architecture | `--transformer-architecture decoder-only\|encoder-decoder` (default decoder-only) |
| Class weighting and training-only overlays | `--class-weights`, `--training-overlay-classes` |
| Autoregressive training rollout | `--autoregressive-training` |
| Subthreshold auxiliary loss | `--subthresh`, `--lam-subthresh`, `--subthresh-s2`, `--subthresh-upper`, `--subthresh-floor`, `--subthresh-off-floor`, `--subthresh-ceiling-k`, `--subthresh-ceiling-w` |
| Experimental W_bounded loss (BSIM-AR) | `--lam-worst-group` with `--worst-group-bound-labels`, `--worst-group-floors`, `--worst-group-min-count`, `--worst-group-weight-cap` |
| Output naming and replacement | `--exp-name`, `--overwrite` |

The base loss is class-weighted BNI-MAE. BSIM-AR also supports the
subthreshold auxiliary term and the opt-in W_bounded term, which was not
promoted. Both Transformer architectures autoregress all six surfaces.

| Recipe | Strategy |
|---|---|
| `clean` | Baseline; seed 42 and EMA |
| `s7`, `s17`, `s123` | Alternative seed |
| `sub` | BSIM-AR with the subthreshold auxiliary loss |
| `corridor` | Prepared trajectory-overlay data and class weighting; standalone training |

```bash
python main.py train --tech tsmc5 --run-dir results/strategy_compare \
  --data-dir results/my_first_nn/data --model transformer \
  --recipe clean sub --size small medium --gpus 0 1 \
  --lr 0.0008 --patience 30 --swa-mode swa --dry-run
```

Recipe bundles use `{tech}_{tag}_{recipe}_{size}_{device}`; `clean` keeps the
`{tech}_{tag}_{size}_{device}` stem. Match `--recipe` when evaluating. Keep
differently configured runs in distinct directories. `--data` requires one
technology and one polarity; `--exp-name` requires one technology, model,
size and recipe. The simulator loads a bundle only when its stem starts with
`{tech}_dnf_` or `{tech}_tff_`, because the stem selects the technology's
embedding vocabulary; a custom `--exp-name` must keep that prefix. `flow` uses the canonical per-technology names. It rejects
versioned and diagnostic datasets, custom names, and corridor
preparation before it starts.

The old one-polarity backend commands remain available:

```bash
PYTHONPATH=external_compact_models python -m neural_network.cli.train \
  --model direct --size large --device-type nmos \
  --tech-scope tsmc5 --swa-mode ema --seed 42 --cuda

python external_compact_models/bsim_cmg/scripts/generate_nn_data.py \
  --device both --tech tsmc5 --enable-inv-trip --enable-subvt-off \
  --allow-safety-rejections --n-workers 8
```

Isolated recipe matrices can also run through the shell drivers:

```bash
BSIMAR_DATA_DIR="$PWD/results/v770_full_data" \
BSIMAR_CHECKPOINT_DIR="$PWD/results/v770_full_checkpoints" \
RECIPE_TRAIN_LOG_DIR="$PWD/results/v770_full_training/direct" \
MODEL=direct RECIPES=clean SIZES="small medium large xl" \
TECHS="tsmc5 tsmc6 tsmc7 tsmc12 tsmc16" GPUS="0 1 2" NSTREAMS=6 \
bash scripts/recipe_train.sh

BSIMAR_DATA_DIR="$PWD/results/v770_full_data" \
BENCHMARK_GEN_LOG_DIR="$PWD/results/v770_full_generation" \
bash scripts/benchmark_gen_data.sh 20
```

Rejected accuracy arms (J, unbounded W, B, SB, K, K2, R/S, N, warp, PDK-bin,
secants and the E1–E7 re-tries) were removed after screening; the
[V7.7.7 accuracy cycle](docs/CHANGELOG.md#v777-accuracy-cycle-2026-10-01-to-2026-12-05--no-promotion) records their outcomes, the band gds loss G
and the commits that hold their code.

### Accuracy screens and diagnostics

These CPU tools rank a candidate before a circuit campaign. Neither is
qualification evidence.

Two diagnostics rank amplifier AC candidates. The band screen scores NN
gm/gds against labels on saturated points at the bench geometry. The replay
linearizes the Miller, `opamp_rejection`, LDO and `diffpair_active_load` AC
cells at the NGSPICE operating point and predicts the NN operating-point move:

```bash
python scripts/screen_amplifier_band.py --level 75 --size medium \
  --checkpoint-dir released_checkpoints/v772_r2 --tech TSMC5,TSMC12 \
  --output results/next_nn/band/dnf_medium.json
python scripts/replay_amplifier_ac.py --level 75 --size medium \
  --checkpoint-dir released_checkpoints/v772_r2 --tech TSMC12 \
  --output results/next_nn/replay/dnf_medium_TSMC12.json
```

### Individual gate scripts

Each evaluation job runs one of these scripts. Pin scored inference first:

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYCIRCUITSIM_TORCH_THREADS=1
export NGSPICE_BIN="${NGSPICE_BIN:-/usr/local/ngspice-45.2/bin/ngspice}"
```

```bash
python tests/single_devices/verify_bsimcmg_op.py
python tests/single_devices/verify_cmg_multiplier.py
python tests/single_devices/verify_nn_dc.py --tech TSMC5
python tests/single_devices/verify_nn_lifted_source_dc.py
python tests/single_devices/verify_nn_multi_tech_dc.py
python tests/single_devices/verify_device_integrity.py \
  --tech TSMC5 --suite output,subthreshold,linear,derivative
python tests/single_devices/verify_terminal_integrity.py \
  --tech TSMC5 --device nmos,pmos --corner nominal,temp_hot,nfin_high

python tests/simple_circuits/verify_nn_inverter.py
python tests/simple_circuits/verify_nn_multi_tech_tran.py
python tests/simple_circuits/verify_nn_ac.py
python tests/simple_circuits/verify_circuit_ring_osc.py
python tests/simple_circuits/verify_circuit_opamp.py
python tests/simple_circuits/verify_circuit_sram_snm.py
python tests/simple_circuits/verify_circuit_switchcap.py
python tests/simple_circuits/verify_circuit_opamp_ac.py
python tests/simple_circuits/verify_nn_subckt.py --tech TSMC5 --analysis dc,tran,ac
```

`PYCIRCUITSIM_NN_FORCE_LEVEL=76` selects BSIM-AR for the circuit gates. The
diagnostic circuits, parameter corners and the PyCircuitSim LEVEL=72
attribution control run through the topology driver:

```bash
python tests/simple_circuits/verify_circuit_topologies.py --list
python tests/simple_circuits/verify_circuit_topologies.py \
  --case current_mirror,nand2 --tech TSMC5 --corner all --level72-control
python tests/simple_circuits/verify_circuit_sweep.py opamp \
  --tech TSMC5 --dimension all
```

### Run the complete checkpoint matrix

For a new campaign, generate one job list per tier. The full matrix contains
1,560 jobs across both families, four model sizes and five technologies.
It includes ring oscillator and opamp repeats at OMP=2 and 4. Use a new run
directory and a complete checkpoint set from the selected source.

```bash
RUN=results/full_matrix/evaluation
python scripts/v710_regate_jobs.py "$RUN/job_lists"
for jobs in "$RUN"/job_lists/jobs_*.txt; do
  tier=$(basename "$jobs" .txt)
  tier=${tier#jobs_}
  BSIMAR_CHECKPOINT_DIR="$PWD/results/full_matrix/checkpoints" \
  V710_OUT="$PWD/$RUN/$tier" JOBS="$PWD/$jobs" PAR=32 \
  NGSPICE_BIN="${NGSPICE_BIN:-/usr/local/ngspice-45.2/bin/ngspice}" \
  NN_PY="$(which python)" bash scripts/v710_regate.sh || break
  python scripts/v710_regate_collect.py --root "$RUN/$tier" --require-manifest || break
done

python scripts/campaign_case_matrix.py --root "$RUN" --title "Full matrix" \
  --out "$RUN/case_matrix.md"
python scripts/campaign_waveform_plots.py --scratch "$RUN/L3_blocks/artifacts" \
  --out "$RUN/waveforms"
```

`v710_regate.sh` requires `NN_PY` to name an executable interpreter with NumPy
and PyTorch. Repeat `--scratch` to include additional tiers in the waveform
index. For the published scores, rebuild from the four original V7.8.0
gate collections. The builder verifies each unit's manifest and collection
digest and checks that all four share a source commit.

```bash
python scripts/v730_docs_build.py --campaign v780_r2
python scripts/v730_docs_build.py --campaign v780_r2 --check
```

### Closed release campaigns

The V7.7.2 regeneration and retraining campaign is closed and recorded in
[the CHANGELOG](docs/CHANGELOG.md#v772--complete-four-terminal-model-refresh-training-complete-2026-09-11). Its supervisor ran
from the clean V7.7.2 worktree; its supervisor script was removed on
2026-12-16. Its regenerated data in `results/v771_r2_data/` remains the shipped
V7.7.2 data, and its bundles are tracked in `released_checkpoints/v772_r2/`.

### V7.7.2 saved-model evaluation

The [2026-09-12 evaluation schedule](docs/CHANGELOG.md#2026-09-12--v772-model-evaluation-scheduled)
is closed, and its supervisor scripts were removed on 2026-12-16. Run a
saved-model arm through `scripts/v710_regate.sh` as shown above. The low-level
manifest option `--evaluation-runtime-commit FULL_HEAD_SHA` (or the dispatcher
environment `V710_EVALUATION_RUNTIME_COMMIT`) creates an explicitly distinct
runtime arm, and only together with `--dataset-source-commit`. It does not
relax the identical-source rule or accept mixed training sources.

## PyCMG reference tools

Run these examples from the repository root in the `pycircuitsim` conda
environment after building OSDI. The
[PyCMG guide](external_compact_models/bsim_cmg/README.md) describes the API and
its current/sign conventions.

```bash
PYTHONPATH=external_compact_models/bsim_cmg python - <<'PY'
from pycmg import Instance, Model

model = Model(
    "external_compact_models/bsim_cmg/build/osdi/bsimcmg.osdi",
    "PDKs/ASAP7/7nm_TT_160803.pm",
    "nmos_rvt",
)
device = Instance(model, params={"L": 30e-9, "NFIN": 2.0}, temperature=300.15)
result = device.eval_dc({"d": 0.7, "g": 0.7, "s": 0.0, "e": 0.0})
print(f"PyCMG terminal id = {result['id']:.6e} A")
PY
```

For a small device-inspection CSV, explicitly place output under `results/`:

```bash
python external_compact_models/bsim_cmg/scripts/generate_training_data.py \
  --osdi external_compact_models/bsim_cmg/build/osdi/bsimcmg.osdi \
  --tech TSMC5 --devices nmos_svt --no-sweep-geometry \
  --temps 27 --vg-points 5 --vd-points 5 \
  --output-dir results/pycmg_csv
```

This CSV does not carry the canonical NN dataset contract or completion
marker; use [stage 2](#2-generate-the-datasets) for LEVEL=75/76 training.
Inspect the sensitivity tool's options with
`python external_compact_models/bsim_cmg/scripts/sensitivity_analysis.py --help`.

The PyCMG suite has its own `tests` package and runs from its package directory:

```bash
cd external_compact_models/bsim_cmg
python -m pytest -q tests/test_api.py tests/test_sweep.py
# Full evaluator/reference suite; requires OSDI, NGSPICE, and the selected PDKs.
python -m pytest -q tests
cd ../..
```

The first command checks API and sweep behavior. The full suite includes
NGSPICE comparisons. Missing model assets can cause skips, and those must be
reported. Standalone PyCMG helpers use the local `build/modelcards/` and
`build/ngspice_eval/` caches. Root circuit gates write evidence under
`results/`.

## Performance and artifact policy

CPU, flags-off inference is the scored contract. These knobs stay opt-in,
and campaign manifests record each one:

| Knob | Why it is opt-in |
|---|---|
| `PYCIRCUITSIM_NN_AR_CACHE=1` | BSIM-AR only; changes float32 summation order |
| `PYCIRCUITSIM_NN_BATCHED_VJP=1` (V7.7.9) | changes Jacobian rounding, which moves AC results and the Newton path |
| `PYCIRCUITSIM_NN_LAGGED_JACOBIAN=1` (V7.7.9) | transient only, and ignored while the NN limiter is on; changes the Newton path |
| `PYCIRCUITSIM_NN_BATCHED_DEVICES=1` (V7.7.9) | ignored while the NN limiter is on; batch rows change float32 rounding of values and Jacobians, so operating points and AC move |
| `PYCIRCUITSIM_NN_DEVICE_BYPASS=1` (V7.7.9) | transient only, and ignored while the NN limiter is on; replaces model values with a tangent plane inside the SPICE voltage window |
| `PYCIRCUITSIM_NN_NR_LIMIT=1` (V7.7.6) | changes the Newton path whenever an NN trial state leaves the certified box |

Each perturbing knob has a focused gate under `tests/perf/`. Training may use
CUDA; scored inference stays CPU-only. The
[inference-speed plan](docs/plans/2026-12-05-nn-inference-speed.md) records
the V7.7.9 measured speedups; the V7.8.0 `fast` arm is the re-gate.

Datasets and checkpoints are ignored by Git, except the released bundles in
[`released_checkpoints/`](released_checkpoints/README.md). Keep comparison jobs in isolated
`BSIMAR_DATA_DIR` and `BSIMAR_CHECKPOINT_DIR` roots. Preserve only artifacts
behind a current score or active comparison, and put materialized simulations
under `results/`.

Disposable scratch paths are not stable inputs. Before removing a result
directory, check campaign manifests, report references and running processes;
the [cleanup ledger](docs/CHANGELOG.md#v775--repository-cleanup) owns the
deletion record. Package versions and frozen campaign identifiers are
separate: updating the package does not finish a campaign or requalify its
checkpoints.

## Repository layout

| Path | Role |
|---|---|
| `simulate_reference.py` | Tutorial stage 1: NGSPICE reference simulation of the test circuits |
| `generate_data.py` | Tutorial stage 2: NN training datasets |
| `train_models.py` | Tutorial stage 3: DirectNet / BSIM-AR training |
| `evaluate_models.py` | Tutorial stage 4: NN evaluation on the test circuits |
| `main.py` | Full CLI: simulate, data, train, evaluate, and flow |
| `pycircuitsim/` | Parser, circuit representation, solvers, runtime device models |
| `external_compact_models/bsim_cmg/` | OSDI evaluation and dataset generation |
| `external_compact_models/neural_network/` | NN data contracts, models, losses, training |
| `PDKs/` | Technology cards; only ASAP7 is tracked, private TSMC cards stay untracked |
| `circuit_templates/` | Single-source parameterized circuit topologies |
| `tests/` | Shared comparison infrastructure, verification gates, unit contracts |
| `scripts/` | Campaign, screen and report tooling |
| `docs/`, `results/` | Maintained documentation and generated run evidence |
