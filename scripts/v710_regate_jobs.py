#!/usr/bin/env python3
"""Generate full-terminal re-gate job lists for scripts/v710_regate.sh.

One line per job: ``tag variant TECH suite omp``.

Jobs are grouped by template tier. Hierarchy fixtures stay separate.
A tier can contain both qualification and diagnostic jobs.

Usage: python scripts/v710_regate_jobs.py <outdir>
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.common.simple_circuit_catalog import CIRCUIT_TIERS, cases  # noqa: E402
from external_compact_models.cli_options import TRAINING_RECIPES  # noqa: E402

TECHS = ["TSMC5", "TSMC6", "TSMC7", "TSMC12", "TSMC16"]

RESULT_TIERS = (*CIRCUIT_TIERS, "subcircuits")
# These suites have no individual CircuitCase. Use the tier of the template
# they exercise, including the inverter and the two AC amplifier benches.
SUITE_TIERS = {
    "verify_device_integrity": "L0_devices",
    "verify_terminal_integrity": "L0_devices",
    "verify_nn_subckt": "subcircuits",
    "verify_nn_ac": "L1_primitives",
    "verify_circuit_opamp_ac": "L3_blocks",
    "verify_nn_multi_tech_dc": "L0_devices",
    "verify_nn_multi_tech_tran": "L2_stages",
    "verify_nn_lifted_source_dc": "L0_devices",
}
DEVICE_SUITES = [suite for suite in SUITE_TIERS if suite != "verify_nn_lifted_source_dc"]
SIZES = ["small", "medium", "large", "xl"]


def evaluation_cases() -> dict[str, dict[str, str]]:
    """Expose catalog circuit IDs and campaign suite names with their owners."""
    inventory = {}
    for case in cases():
        inventory[case.case_id] = {
            "group": "simple_circuits", "suite": case.campaign_suite,
            "tier": case.tier,
            "role": case.role, "description": case.label,
        }
    for suite, tier in SUITE_TIERS.items():
        name = suite.removeprefix("verify_")
        group = ("single_devices" if (ROOT / "tests/single_devices" / f"{suite}.py").is_file()
                 else "simple_circuits")
        inventory[name] = {"group": group, "suite": suite,
                           "tier": tier,
                           "role": "suite", "description": suite}
    return dict(sorted(inventory.items(), key=lambda entry: RESULT_TIERS.index(entry[1]["tier"])))


def select_cases(
    tiers: list[str] | None, groups: list[str] | None, names: list[str] | None,
) -> tuple[list[str], list[str]]:
    """Resolve explicit selections without silently dropping a requested case."""
    inventory = evaluation_cases()
    if names:
        unknown = set(names) - inventory.keys()
        if unknown:
            raise ValueError(f"unknown evaluation cases: {sorted(unknown)}")
        if groups and any(inventory[name]["group"] not in groups for name in names):
            raise ValueError("case selection conflicts with --evaluation-group")
        selected = list(names)
    else:
        selected = [name for name, item in inventory.items()
                    if (not groups or item["group"] in groups)
                    and (not tiers or item["tier"] in tiers)]
    if tiers and any(inventory[name]["tier"] not in tiers for name in selected):
        raise ValueError("case selection conflicts with --tiers")
    chosen_tiers = [tier for tier in RESULT_TIERS
                     if any(inventory[name]["tier"] == tier for name in selected)]
    if not selected or (tiers and set(chosen_tiers) != set(tiers)):
        raise ValueError("selection produces an empty evaluation tier")
    return chosen_tiers, selected


def build_tiers() -> dict[str, list[str]]:
    """Partition every measurement once, preserving the catalog's OMP probes."""
    jobs: dict[str, list[str]] = {tier: [] for tier in RESULT_TIERS}
    threads = {case.campaign_suite: case.omp_threads for case in cases()}
    for item in evaluation_cases().values():
        suite = item["suite"]
        jobs[item["tier"]].extend(
            f"{tag} {size} {tech} {suite} {omp}"
            for tag in ("dnf", "tff")
            for size in SIZES
            for tech in TECHS
            for omp in threads.get(suite, (1,))
        )
    return jobs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "outdir", type=Path, help="directory for generated job lists",
    )
    parser.add_argument("--tech", nargs="+", choices=TECHS, default=TECHS)
    parser.add_argument("--tag", nargs="+", choices=("dnf", "tff"), default=["dnf", "tff"])
    parser.add_argument("--size", nargs="+", choices=SIZES, default=SIZES)
    parser.add_argument("--omp", nargs="+", choices=("1", "2", "4"), default=["1", "2", "4"])
    parser.add_argument("--tiers", nargs="+", choices=RESULT_TIERS)
    parser.add_argument("--case", nargs="+", choices=tuple(evaluation_cases()))
    parser.add_argument("--recipe", nargs="+", choices=tuple(TRAINING_RECIPES), default=["clean"])
    args = parser.parse_args(argv)
    for name in ("tech", "tag", "size", "omp", "tiers", "case", "recipe"):
        values = getattr(args, name)
        if values and len(values) != len(set(values)):
            parser.error(f"--{name} must not contain duplicates")
    try:
        selected_tiers, selected_cases = select_cases(args.tiers, None, args.case)
    except ValueError as exc:
        parser.error(str(exc))
    inventory = evaluation_cases()
    suites = {inventory[name]["suite"] for name in selected_cases}
    out: Path = args.outdir
    tiers = build_tiers()
    tiers = {name: [line for line in jobs
                    if line.split()[0] in args.tag and line.split()[1] in args.size
                    and line.split()[2] in args.tech and line.split()[4] in args.omp
                    and line.split()[3] in suites]
             for name, jobs in tiers.items() if name in selected_tiers}
    tiers = {name: [" ".join([parts[0], parts[1] if recipe == "clean" else f"{recipe}_{parts[1]}",
                              *parts[2:]])
                    for recipe in args.recipe for line in jobs for parts in [line.split()]]
             for name, jobs in tiers.items()}
    if any(not jobs for jobs in tiers.values()):
        parser.error("selection produces an empty tier; include --omp 1")
    # A different selection must not rewrite a running/resumable campaign.
    for name, jobs in tiers.items():
        path = out / f"jobs_{name}.txt"
        if path.exists() and path.read_text() != "\n".join(jobs) + "\n":
            parser.error(f"job selection changed: {path}; choose a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    for name, jobs in tiers.items():
        p = out / f"jobs_{name}.txt"
        p.write_text("\n".join(jobs) + "\n")
        print(f"{p}  {len(jobs)} jobs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
