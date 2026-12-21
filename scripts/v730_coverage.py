#!/usr/bin/env python3
"""Map full-terminal accuracy coverage and emit missing campaign jobs.

The tool merges retained LEVEL=75/76 campaign passes with newest-wins
precedence, compares them with the selected denominator, and emits missing
cells in the format consumed by ``scripts/v710_regate.sh``.

    python scripts/v730_coverage.py                      # coverage report
    python scripts/v730_coverage.py --emit-jobs jobs.txt # what is still missing
    python scripts/v730_coverage.py --emit-jobs j.txt --tag tff --set clean

A cell with no checkpoint on disk is reported as NO-CKPT, never as a gap: it is
work that cannot be run, not work that was forgotten.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from typing import Dict, List, Optional, Tuple

if __package__:
    from .v710_regate_collect import (
        STRUCTURED_SUITES,
        campaign_manifest_digest,
        is_verdict,
        log_provenance_error,
        rc_of,
        structured_contract_error,
    )
    from .v710_regate_jobs import DEVICE_SUITES, RESULT_TIERS
else:
    from v710_regate_collect import (  # type: ignore[no-redef]
        STRUCTURED_SUITES,
        campaign_manifest_digest,
        is_verdict,
        log_provenance_error,
        rc_of,
        structured_contract_error,
    )
    from v710_regate_jobs import DEVICE_SUITES, RESULT_TIERS  # type: ignore[no-redef]

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.common.simple_circuit_catalog import (  # noqa: E402
    SIMPLE_V1,
    SIMPLE_V2,
    cases,
)
from tests.common.gate_result import parse_result_markers  # noqa: E402

CKPT = pathlib.Path(os.environ.get(
    "BSIMAR_CHECKPOINT_DIR",
    ROOT / "external_compact_models" / "neural_network" / "checkpoints",
))

TECHS = ["TSMC5", "TSMC6", "TSMC7", "TSMC12", "TSMC16"]
FAM = {
    "dnf": "DirectNet", "tff": "BSIM-AR",
}

# Suites, and the OMP settings each must be measured at. ring_osc and opamp sit
# on multistable fixed points, so their verdict is only bankable if it holds at
# every thread count (methodology.md §3); the rest are deterministic under the
# thread pin and are taken from a single run.
SIMPLE_V1_SUITES: Dict[str, Tuple[str, ...]] = {
    case.campaign_suite: tuple(str(value) for value in case.omp_threads)
    for case in cases(score_version=SIMPLE_V1)
}
SIMPLE_V2_SUITES: Dict[str, Tuple[str, ...]] = {
    case.campaign_suite: ("1",)
    for case in cases(score_version=SIMPLE_V2)
}
# Derived from the job generator so the coverage denominator and the dispatched
# pool cannot name two different device-suite sets (V7.7.2 audit A2).
NON_SIMPLE_SUITES: Dict[str, Tuple[str, ...]] = {
    suite: ("1",) for suite in DEVICE_SUITES
}
# Historical callers import SUITES and expect the qualification denominator.
SUITES: Dict[str, Tuple[str, ...]] = {
    **SIMPLE_V1_SUITES,
    **NON_SIMPLE_SUITES,
}


def suites_for(simple_version: str) -> Dict[str, Tuple[str, ...]]:
    """Select a versioned simple-circuit denominator plus device gates."""
    selected: Dict[str, Tuple[str, ...]] = {}
    if simple_version in (SIMPLE_V1, "both"):
        selected.update(SIMPLE_V1_SUITES)
    if simple_version in (SIMPLE_V2, "both"):
        selected.update(SIMPLE_V2_SUITES)
    selected.update(NON_SIMPLE_SUITES)
    return selected

CLEAN: Dict[str, Dict[str, str]] = {
    "dnf": {"small": "small", "medium": "medium", "large": "large", "xl": "xl"},
    "tff": {"small": "small", "medium": "medium", "large": "large", "xl": "xl"},
}
CLEAN_TECH_OVERRIDE: Dict[Tuple[str, str, str], str] = {}

RECIPES: Dict[str, List[str]] = {
    "dnf": [],
    "tff": [],
}

PASSES = [("v761-full-clean", ROOT / "results" / "v761_full_clean"),
          ("v762-directnet-full", ROOT / "results" /
           "v762_directnet_full_clean"),
          ("v766-full-clean", ROOT / "results" / "v766_full_clean"),
          ("v770-full-clean", ROOT / "results" / "v770_full_clean"),
          ("v771-full-clean", ROOT / "results" / "v771_full_clean"),
          ("v772-full-clean", ROOT / "results" / "v772_full_clean"),
          ("v776-evaluation", ROOT / "results" / "v776_evaluation")]

CellKey = Tuple[str, str, str, str, str]


def load_json_pass(root: pathlib.Path) -> Dict:
    p = root / "data.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def scan_logs(root: pathlib.Path) -> Dict[CellKey, Optional[str]]:
    """Observed raw logs and their optional scientific verdicts.

    data.json is only rewritten when the collector runs; during a campaign the
    logs are ahead of it. Returning invalid and unfinished observations as
    ``None`` lets callers suppress a stale JSON verdict for the same cell.
    """
    out: Dict[CellKey, Optional[str]] = {}
    expected_provenance = campaign_manifest_digest(root)
    # The retained V7.7.6 pass has one manifest over all its tier directories.
    logs = list(root.glob("*/*/*/*.omp*.log"))
    for tier in RESULT_TIERS:
        logs.extend((root / tier).glob("*/*/*/*.omp*.log"))
    for log in logs:
        suite, _, omp = log.name[:-4].partition(".omp")
        key = (log.parent.parent.parent.name, log.parent.parent.name,
               log.parent.name.upper(), suite, omp)
        try:
            txt = log.read_text(errors="replace")
        except OSError:
            out[key] = None
            continue
        if log_provenance_error(txt, expected_provenance):
            out[key] = None
            continue
        rc = rc_of(txt)
        structured = parse_result_markers(txt)
        tag, variant, tech, _suite, raw_omp = key
        if suite in STRUCTURED_SUITES and not structured:
            out[key] = None
            continue
        if structured and structured_contract_error(
            suite,
            log.parent.name,
            structured,
            expected_provenance=expected_provenance,
            completion_rc=rc,
            campaign_tag=tag,
            campaign_variant=variant,
            expected_omp=int(raw_omp) if raw_omp.isdigit() else None,
        ):
            out[key] = None
            continue
        out[key] = rc if is_verdict({"rc": rc}) else None
    return out


def build_index(
    only: Optional[List[str]] = None,
) -> Dict[CellKey, str]:
    """(tag, variant, TECH, suite, omp) -> which pass measured it.

    ``only`` restricts which passes count as coverage. A rebuild campaign
    needs that: its cells were all measured by an EARLIER pass, so merging
    every pass would report full coverage and emit zero jobs. Default
    (``None``) merges everything, newest last, as before.
    """
    idx: Dict[CellKey, str] = {}
    for name, root in PASSES:
        if only is not None and name not in only:
            continue
        pass_idx: Dict[CellKey, str] = {}
        data = load_json_pass(root)
        expected_provenance = campaign_manifest_digest(root)
        for tag, variants in data.items():
            for variant, suites in variants.items():
                for suite, techs in suites.items():
                    for tech, omps in techs.items():
                        for omp in omps:
                            if not omp.startswith("omp"):
                                continue
                            entry = omps[omp]
                            if not is_verdict(entry):
                                continue
                            if suite in STRUCTURED_SUITES:
                                results = entry.get("results")
                                raw_omp = omp[3:]
                                if entry.get("result_complete") is not True \
                                        or not isinstance(results, list) \
                                        or not results \
                                        or structured_contract_error(
                                            suite,
                                            tech,
                                            results,
                                            expected_provenance=(
                                                expected_provenance
                                            ),
                                            completion_rc=str(entry.get("rc")),
                                            campaign_tag=tag,
                                            campaign_variant=variant,
                                            expected_omp=(
                                                int(raw_omp)
                                                if raw_omp.isdigit() else None
                                            ),
                                        ):
                                    continue
                            pass_idx[(tag, variant, tech, suite, omp[3:])] = name
        for key, rc in scan_logs(root).items():
            pass_idx.pop(key, None)
            if rc is not None:
                pass_idx[key] = name
        idx.update(pass_idx)
    return idx


def ckpt_exists(tag: str, variant: str, tech: str,
                require_complete: bool = False) -> bool:
    """Both models present. `require_complete` also demands ready artifacts.

    A bare `_best.pt` may be a run that was killed mid-training — the trainer
    writes it at every val improvement — so gating one silently produces a
    number for a checkpoint nobody finished. A campaign-ready checkpoint also
    needs its normalization data and, for BSIM-AR, its architecture
    sidecar. This stricter contract is opt-in because historical checkpoints
    predate the completion marker.
    """
    t = tech.lower()
    for device in ("nmos", "pmos"):
        stem = CKPT / f"{t}_{tag}_{variant}_{device}"
        if not (stem.with_name(stem.name + "_best.pt")).exists():
            return False
        if require_complete:
            if not (stem.with_name(stem.name + "_norm.npz")).exists():
                return False
            if not (stem.with_name(stem.name + "_best.pt.complete")).exists():
                return False
            if tag == "tff" and not (
                stem.with_name(stem.name + "_config.npz")
            ).exists():
                return False
    return True


def variant_for(tag: str, group: str, tech: str, is_clean: bool) -> str:
    if not is_clean:
        return group
    return CLEAN_TECH_OVERRIDE.get((tag, group, tech), CLEAN[tag][group])


def groups(tag: str, which: str) -> List[Tuple[str, bool]]:
    out: List[Tuple[str, bool]] = []
    if which in ("clean", "all"):
        out += [(g, True) for g in CLEAN[tag]]
    if which in ("recipes", "all"):
        out += [(g, False) for g in RECIPES[tag]]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Full-terminal accuracy coverage map")
    ap.add_argument("--emit-jobs", type=pathlib.Path, default=None,
                    help="Write missing cells as a v710_regate.sh job file")
    ap.add_argument("--tag", default=None, choices=sorted(FAM),
                    help="Restrict to one family")
    ap.add_argument("--set", default="all", choices=["clean", "recipes", "all"])
    ap.add_argument("--techs", default=None,
                    help="Comma list, e.g. TSMC5,TSMC7 (default: all five)")
    ap.add_argument("--passes", default=None,
                    help="Comma list of pass names that count as coverage "
                         "(default: all of "
                         + ",".join(n for n, _ in PASSES) + "). A rebuild "
                         "campaign passes its OWN name so cells measured by "
                         "an earlier pass are re-gated rather than inherited.")
    ap.add_argument("--require-complete", action="store_true",
                    help="Only count checkpoints with model, normalization, "
                         "completion marker, and required architecture sidecar")
    ap.add_argument("--fail-on-gaps", action="store_true",
                    help="Exit nonzero when a requested measurement is "
                         "missing or a requested checkpoint group is "
                         "unavailable")
    ap.add_argument(
        "--simple-version", default=SIMPLE_V1,
        choices=[SIMPLE_V1, SIMPLE_V2, "both"],
        help="simple-circuit denominator (default preserves historical score)",
    )
    args = ap.parse_args()

    techs = ([t.strip().upper() for t in args.techs.split(",")]
             if args.techs else TECHS)
    if not techs:
        ap.error("--techs must select at least one technology")
    unknown_techs = [tech for tech in techs if tech not in TECHS]
    if unknown_techs:
        ap.error(
            f"unknown technologies {unknown_techs}; available: {TECHS}"
        )
    if len(set(techs)) != len(techs):
        ap.error(f"--techs contains duplicates: {techs}")
    tags = [args.tag] if args.tag else ["dnf", "tff"]
    only = ([p.strip() for p in args.passes.split(",")]
            if args.passes else None)
    if only is not None:
        known = {n for n, _ in PASSES}
        bad = [p for p in only if p not in known]
        if bad:
            raise SystemExit(
                f"--passes: unknown pass name(s) {bad}; known: {sorted(known)}")
    idx = build_index(only)
    selected_suites = suites_for(args.simple_version)

    jobs: List[str] = []
    print(f"{'group':30s} {'tech':7s} {'measured':>9s} {'missing':>8s}  by")
    print("-" * 72)
    tot_have = tot_miss = tot_nockpt = 0
    for tag in tags:
        for group, is_clean in groups(tag, args.set):
            label = f"{tag}/{group}"
            for tech in techs:
                variant = variant_for(tag, group, tech, is_clean)
                if not ckpt_exists(tag, variant, tech, args.require_complete):
                    tot_nockpt += 1
                    print(f"{label:30s} {tech:7s} {'':>9s} {'':>8s}  NO-CKPT")
                    continue
                have, miss, by = 0, [], set()
                for suite, omps in selected_suites.items():
                    for omp in omps:
                        src = idx.get((tag, variant, tech, suite, omp))
                        if src:
                            have += 1
                            by.add(src)
                        else:
                            miss.append((suite, omp))
                            jobs.append(f"{tag} {variant} {tech} {suite} {omp}")
                tot_have += have
                tot_miss += len(miss)
                flag = "" if not miss else "  <-- gap"
                print(f"{label:30s} {tech:7s} {have:>9d} {len(miss):>8d}  "
                      f"{','.join(sorted(by)) or '-'}{flag}")

    n_expect = sum(len(v) for v in selected_suites.values())
    print("-" * 72)
    print(f"cells measured {tot_have}, missing {tot_miss}, "
          f"no-checkpoint groups {tot_nockpt}  ({n_expect} runs per group-tech)")

    if args.emit_jobs:
        args.emit_jobs.write_text("".join(j + "\n" for j in jobs))
        print(f"wrote {len(jobs)} jobs -> {args.emit_jobs}")
    if args.fail_on_gaps and (tot_miss or tot_nockpt):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
