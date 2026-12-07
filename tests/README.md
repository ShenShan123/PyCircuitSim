# Verification tests

`tests/` contains verification intent and reusable harness code. Circuit
topology is owned by the parameterized templates in [`circuit_templates/`](../circuit_templates/README.md),
and every persistent simulator artifact is written below `results/`.

The [V7.7.5 cleanup](../docs/CHANGELOG.md#v775--repository-cleanup) retained
the collected contracts, manual gates, and frozen catalog inventories. Only
uncalled helpers, retired report paths, and disposable output were removed.
Raw evidence referenced by a campaign or historical diagnostic remains protected
by the root [artifact policy](../README.md#performance-and-artifact-policy).

## Layout

Two kinds of test live here and they are collected differently.

**Gate scripts** are `verify_*.py` entry points, grouped by the tier of
circuit they gate. They are run by hand or by a campaign, and most need
NGSPICE, a PDK card, and an NN checkpoint:

- `common/` provides strict template rendering, technology profiles, candidate
  and LEVEL=72 adapters, trace comparison, and campaign result contracts.
- `single_devices/` verifies four-terminal currents and the 4x4 physical
  transcapacitance matrix across the declared corner matrix, geometry
  coverage, lifted-source behavior, compact-model device sweeps, and — through
  `verify_device_integrity.py` — the output characteristic, subthreshold
  decades, triode region, and `gm`/`gds`/`gmb` against ground truth.
- `simple_circuits/` verifies operating point, DC, transient, AC, topology
  parity, parameter corners, and accuracy-campaign tooling.
- `perf/` contains the equivalence gates for the opt-in autoregressive
  cache, batched Jacobian, lagged transient Jacobian and batched device
  evaluation.

**Contract modules** are the `test_*.py` files at this directory's root. They
need no simulator and run in the collected `pytest` suite. Each owns one seam:

| Module | Seam it holds |
|---|---|
| `test_circuit_harness_contracts.py` | the catalog-driven experiment seam: frozen renders, trace/metric validity, physical parity, provenance, collectors, and the gate CLIs |
| `test_metric_profile_contracts.py` | known-trace identity and mutation oracles for every live catalog metric profile |
| `test_gate_cli_contracts.py` | fail-closed empty, duplicate, and unknown gate selections |
| `test_template_tier_contracts.py` | tier resolution and the frozen token defaults |
| `test_deck_engine_compatibility.py` | cards and value syntax both engines must read identically |
| `test_core_device_contracts.py` | the non-compact-model core: `Inductor`, integration method, current-source sign, transient branch currents, temperature rebinding, the NN certified-support bound |
| `test_solver_numerics_contracts.py` | the solver contracts AGENTS.md states, against closed forms: tolerances and physical GMIN, the GMIN ladders, limiter and oscillation acceptance, the integration ladder, breakpoints, opt-in LTE refinement, `.nodeset`, the latch basin, the LEVEL=72 window, no GMIN in the AC stamp |
| `test_transient_piece_contracts.py` | integration startup on accepted pieces and positive spans shorter than the output stride |
| `test_canary_contracts.py` | fresh complete reference/candidate sweeps, both source-frame polarities, current sign, diagnostic errors, and family banners |
| `test_phase_report_contracts.py` | AC phase errors survive current and legacy structured rows into the human report |
| `test_legacy_gate_contracts.py` | retained LEVEL=72 suites reject mixed PASS/ERROR success and unconverged transient initialization |
| `test_technology_registry_contracts.py` | the three technology registries agree, and diverge only where declared |
| `test_entry_point_contracts.py` | `main.py` and the in-process `run_simulation` dispatcher, training reproducibility, and the self-enumerated gate inventory |
| `test_tutorial_scripts.py` | the four root tutorial scripts: stage 1 and stage 4 cover the same circuits, selections reach `main.py` intact, and bad selections or failed reference analyses never exit green |
| `test_nn_workflow.py` | unified `main.py` commands, complete backend option forwarding, loss/recipe selection, named circuit/device inventories, equivalence of separate stages and flow, stage dependencies, artifact protection, and evaluation verdicts |
| `test_subcircuit_harness_contracts.py` | the standalone hierarchy harness |
| `test_full_terminal_solver_boundary.py` | mandatory four-terminal DC/transient/AC solver seam |
| `test_full_terminal_*` | full-terminal dataset, family, and corridor contracts |
| `test_full_terminal_model_contracts.py` | both NN families, closure, multipliers, parser selection and the per-tech local vocabulary, and artifact integrity |
| `test_device_metric_availability.py` | an unavailable candidate slope is a scientific `error` row, never a crash and never a hidden convergence failure |
| `test_dataset_and_campaign_contracts.py` | dataset splits, provenance, and campaign coverage |
| `test_v771_campaign.py` | V7.7.1/V7.7.2 resume, GPU identity, release isolation, and predecessor dependency |
| `test_campaign_source_equivalence.py`, `test_campaign_training_handoff.py` | numerical-source identity and evaluation after successful training |
| `test_release_metadata.py` | package/README release identity |
| `test_campaign_report_tools.py` | the technology × case × model matrix keeps ERROR rows out of its medians |
| `test_hermetic_gate_suites.py` | wiring, not assertions: runs the three simulator-free gate suites |
| `test_amplifier_band_screen.py`, `test_amplifier_replay.py` | the amplifier diagnostics: band-metric pairing, and the replay's Newton step and forced-OP AC on linear circuits |

Three gate scripts need no simulator at all —
`verify_simple_circuit_catalog.py`, `verify_circuit_sweep_canaries.py`, and
`verify_accuracy_campaign_tools.py`. They stay runnable as scripts for a
campaign operator and are also executed by `test_hermetic_gate_suites.py`, so
the collected run covers them. A new simulator-free gate suite belongs in that
list. `verify_data_geometry_coverage.py` needs datasets but no simulator or
checkpoint; the campaign runner executes it once against the campaign dataset
root before any pool is dispatched.
The root NN workflow also runs this guard, scoped to its selected technologies.
Its catalog selection retains OMP=1 cells and keeps qualification and diagnostic
pools separate; the versioned release runners retain their full inventories.

Which gates a campaign executes is decided by `scripts/v710_regate_jobs.py`:
the `clean` pool (device suites and the frozen simple-v1 cases), the
`simple_v2` nominal screen, and the `canary` pool (`verify_nn_lifted_source_dc`
per checkpoint group, with six required NMOS/PMOS source-shift rows). Old
NMOS-only canary cells are incomplete under this contract. The remaining gates are manual: the LEVEL=72
comprehensive and hierarchy gates, the legacy NN device/inverter gates, the
parametric sweep driver, and the AR-cache gate.

Frozen renders: `test_circuit_harness_contracts.py` pins every nominal
simple-v1 deck inline and every nominal simple-v2 deck through
`frozen_simple_v2_renders.py`. A template or harness edit that changes a deck
must regenerate that module in the same commit
(`python -c "import tests.test_circuit_harness_contracts as t; t.write_simple_v2_render_freeze()"`).

## Test contract

- NGSPICE on the identical BSIM-CMG OSDI model at LEVEL=72 is ground truth.
- A test selects a canonical template and supplies technology, VT, geometry,
  P/N ratio, PVT, slew, load, bias, and analysis values through the shared
  renderer.
- Candidate and reference decks must have physical parity—including values,
  waveforms, temperature, ICs, analysis limits, and device bindings—before
  numerical differences are interpreted. PyCircuitSim LEVEL=72 is the
  attribution control, never a replacement reference.
- Qualification gates and diagnostics remain distinct; a diagnostic result is
  not promotion evidence.
- Convergence is reported separately from error. A solve that did not reach a
  physical fixed point is an `ERROR` row that keeps its slot in the
  denominator and is never averaged into an accuracy number; where the numbers
  behind it are recoverable they are filed under a key no scoring path reads.
- Empty, duplicate, or unknown technologies, devices, cases, corners, sweeps,
  or analyses must fail before a campaign starts.
- A partial/nonconverged trace is always an `ERROR`; recovered values live only
  below a non-scoring diagnostic key. Required event metrics must be finite.
- Every structured row records model family/level, explicit checkpoint pins,
  campaign provenance when present, and CPU thread settings.
- Every card and value in a rendered deck must mean the same thing to both
  engines. Deck-to-deck parity cannot see a card one engine honours and the
  other silently drops, so `test_deck_engine_compatibility.py` holds every
  template and rendered deck against the parser's real support surface. Its
  scale-factor table in `common/parser_support.py` was measured on NGSPICE
  45.2, not copied from the parser: a reference the candidate defines is not a
  reference. `Parser.PHYSICAL_DIRECTIVES` warns when a dropped card would have
  changed the circuit.
- A gate that takes no options still answers `--help` and rejects an unknown
  flag (`common/base.py:parse_no_options`, called inside `main(argv)`). A
  silently ignored `--tech` would let an operator read a full-matrix result as
  the subset they asked for. `test_entry_point_contracts.py` enumerates every
  `verify_*` module and checks both answers.
- Comma selections go through `common/base.py:parse_csv_choices`; a gate must
  not reimplement it. The hand-rolled copies dropped an empty field, so
  `--tech "TSMC5,"` ran the valid subset and exited 0.
- Every AC analysis carries `phase_maxerr_deg` as a required aggregate; the
  magnitude NRMSE cannot see a phase-only error.
- Every catalog analysis layout is exercised with a known identical trace and
  a targeted mutation through `compare_traces`; exact polarity and derived-dB
  checks supplement those metamorphic tests. Deck parity alone cannot certify
  a trip-point, period, delay, droop, bandwidth, or rejection-ratio extractor.
- Generated `.sp`, `.cir`, CSV, JSON, logs, plots, and reports belong under
  `results/tests/` or another campaign directory below `results/`, never here.

Minimal malformed strings that test parser rejection are grammar fixtures, not
runnable circuit topologies. They may remain next to their assertions, but any
valid deck sent to a simulator must be rendered from `circuit_templates/`.

The fast catalog contract in
`simple_circuits/verify_simple_circuit_catalog.py` checks the inventory,
declared difficulty tiers, strict rendering, topology parity, corner matrix,
derived-metric names, the cold-start rule for L4 systems, and repository
placement. The versioned simple-circuit entry point is
`simple_circuits/verify_circuit_topologies.py`.

Environment setup, supported commands, and the five-stage workflow are
maintained in the repository [README](../README.md).

The root [setup and verification commands](../README.md#0-set-up-the-environment)
run the collected project suite. The separate
[PyCMG reference suite](../README.md#pycmg-reference-tools) runs from its package
directory because it has a different `tests` package. State skipped tests and
unavailable model assets explicitly; collection alone is not a passing run.

The root `pytest.ini` excludes `results/` so archived campaign worktrees and
materialized decks cannot be collected as live tests.

`v730_docs_build.py` emits clean LEVEL=75/76 reports. The report contracts still
reject incomplete matrices and provenance drift and preserve existing reports
only when their pinned checksums match. Deleting old simulation scratch output
does not authorize regenerating a report from partial evidence.
