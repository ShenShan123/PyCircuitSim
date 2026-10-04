#!/usr/bin/env python3
"""Prepare isolated, frozen-partition NFIN coverage; never interpolate labels."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / 'external_compact_models',
                  ROOT / 'external_compact_models/bsim_cmg'):
    sys.path.insert(0, str(directory))

from neural_network.config import CODE_TO_TECH_VARIANT
from neural_network.data.contracts import (
    CANONICAL_SAFETY_REJECTION_REASONS, FULL_TERMINAL_OUTPUT_COLUMN_ORDER,
)
from neural_network.data.dataset import validate_canonical_dataset
from neural_network.data.sampling import _groups, persisted_split_indices
from neural_network.eval.loo_labels import get_or_build_tech_variant_labels, write_sidecar_meta
from pycmg.nn_config import TECH_CONFIGS
from pycmg.nn_generate import OSDI_PATH, _create_model_and_instance, _eval_single_point_with_reason
from pycmg.parser import _find_length_variant, parse_modelcard

GENERATOR_RELEASE = 'V7.7.8'  # Dataset generator metadata, not package release.


@dataclass(frozen=True)
class Addition:
    code: int
    nfin: float
    length: float
    temperature: float
    bin_id: int
    indices: np.ndarray


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_reference_cards(
    donor: Path, target: Path, model: str, parent_hashes: dict[str, str],
    parent_card_dir: Path | None = None,
) -> dict[Path, str]:
    """Bind new labels to the complete parent card, not its 12-feature summary."""
    donor_hash = sha256(donor)
    evidence = {donor: donor_hash, target: sha256(target)}
    old = parse_modelcard(str(donor), model)
    if donor_hash not in parent_hashes.values():
        if parent_card_dir is None:
            raise ValueError('donor modelcard differs from preserved parent hashes')
        recovered = (parent_card_dir / donor.name).resolve()
        recovered_hash = sha256(recovered)
        if recovered_hash not in parent_hashes.values():
            raise ValueError('recovered donor modelcard differs from preserved parent hashes')
        if parse_modelcard(str(recovered), model).params != old.params:
            raise ValueError('current donor physics differs from verified recovered parent')
        evidence[recovered] = recovered_hash
    new = parse_modelcard(str(target), model)
    if old.params != new.params:
        raise ValueError('same-bin target modelcard differs from verified donor parameters')
    return evidence


def validate_frozen(arrays: dict[str, np.ndarray], labels: np.ndarray) -> None:
    if not {'row_ids', 'split_partition', 'split_rank'} <= arrays.keys():
        raise ValueError('coverage requires frozen parent row identities and partitions')
    identities = arrays['row_ids']
    if (identities.shape != (len(labels),) or identities.dtype.kind not in 'iu'
            or np.any(identities < 0) or len(np.unique(identities)) != len(labels)):
        raise ValueError('invalid parent row identities')
    strata = np.column_stack([labels, arrays['geometry'][:, :3]])
    persisted_split_indices(strata, arrays['split_partition'], arrays['split_rank'])


def plan_additions(
    arrays: dict[str, np.ndarray], labels: np.ndarray,
    resolve_bin: Callable[[int, float, float], int], rows_per_group: int,
) -> tuple[list[Addition], list[dict[str, object]]]:
    """Copy voltage queries only from a training group in the same PDK bin.

    Existing target groups are left intact, including held-out ones. New
    geometries require an eligible donor at exactly the same variant/L/T.
    NFIN 8/16 are never generated: they remain confirmation geometries.
    """
    validate_frozen(arrays, labels)
    if rows_per_group <= 0:
        raise ValueError('rows-per-group must be positive')
    geometry = arrays['geometry']
    groups = _groups(np.column_stack([labels, geometry[:, :3]]))
    lookup = {tuple([int(labels[g[0]]), *geometry[g[0], :3]]): g for g in groups}
    contexts = sorted({(int(labels[g[0]]), float(geometry[g[0], 1]),
                        float(geometry[g[0], 2])) for g in groups})
    jobs: list[Addition] = []
    inventory: list[dict[str, object]] = []
    for code, length, temperature in contexts:
        for nfin in (5.0, 10.0):
            entry: dict[str, object] = dict(code=code, L=length, temperature_k=temperature,
                                            NFIN=nfin)
            inventory.append(entry)
            try:
                target_bin = resolve_bin(code, length, nfin)
            except RuntimeError:
                entry['status'] = 'outside_pdk'
                continue
            entry['bin_id'] = target_bin
            existing = lookup.get((code, nfin, length, temperature))
            if existing is not None:
                partition = int(arrays['split_partition'][existing[0]])
                entry.update(status='existing_train' if partition == 0 else 'existing_holdout',
                             partition=partition)
                continue
            donors = [group for (c, nf, l, t), group in lookup.items()
                      if (c, l, t) == (code, length, temperature)
                      and arrays['split_partition'][group[0]] == 0
                      and resolve_bin(code, length, nf) == target_bin]
            if not donors:
                entry['status'] = 'no_training_donor'
                continue
            donor = min(donors, key=lambda group: (
                abs(float(geometry[group[0], 0]) - nfin), float(geometry[group[0], 0])))
            _, unique = np.unique(arrays['inputs'][donor], axis=0, return_index=True)
            candidates = donor[np.sort(unique)]
            # Evenly spaced original row positions preserve broad voltage coverage.
            selected = candidates[np.linspace(0, len(candidates) - 1,
                                   min(rows_per_group, len(candidates)), dtype=int)]
            entry.update(status='planned', rows=len(selected),
                         donor_nfin=float(geometry[donor[0], 0]))
            jobs.append(Addition(code, nfin, length, temperature, target_bin, selected))
    return jobs, inventory


def append_rows(
    arrays: dict[str, np.ndarray], labels: np.ndarray,
    additions: dict[str, np.ndarray], added_labels: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    validate_frozen(arrays, labels)
    count = len(added_labels)
    result = dict(arrays)
    for name in ('inputs', 'outputs', 'geometry', 'sample_class'):
        result[name] = np.concatenate([arrays[name], additions[name]])
    start = int(np.max(arrays['row_ids'])) + 1
    result['row_ids'] = np.concatenate([arrays['row_ids'], np.arange(start, start + count)])
    result['split_partition'] = np.concatenate([arrays['split_partition'], np.zeros(count, dtype=np.int8)])
    rank = int(np.max(arrays['split_rank'][arrays['split_partition'] == 0])) + 1
    result['split_rank'] = np.concatenate([arrays['split_rank'], np.arange(rank, rank + count)])
    result_labels = np.concatenate([labels, added_labels])
    validate_frozen(result, result_labels)
    return result, result_labels


def evaluate_rows(
    instance: Any, inputs: np.ndarray, parent_row_ids: np.ndarray,
    allow_safety_rejections: bool, rejection_path: Path,
    context: dict[str, object] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, object]]]:
    """Exclude only declared unsafe new labels, retaining a durable audit."""
    kept: list[int] = []
    outputs: list[list[float]] = []
    rejected: list[dict[str, object]] = []
    for index, (vd, vg, vs, vb) in enumerate(inputs):
        result, reason = _eval_single_point_with_reason(instance, vd=float(vd), vg=float(vg),
            vs=float(vs), vb=float(vb), _silent=True)
        if result is None:
            record = dict(context or {}, query_index=index, parent_row_id=int(parent_row_ids[index]),
                          voltages_dgsb=[float(vd), float(vg), float(vs), float(vb)], reason=reason)
            rejected.append(record)
            rejection_path.parent.mkdir(parents=True, exist_ok=True)
            with rejection_path.open('a') as stream:
                stream.write(json.dumps(record, sort_keys=True) + '\n')
            if not allow_safety_rejections or reason not in CANONICAL_SAFETY_REJECTION_REASONS:
                raise RuntimeError(f'coverage label rejected: {reason}')
            continue
        kept.append(index)
        outputs.append([result[key] for key in FULL_TERMINAL_OUTPUT_COLUMN_ORDER])
    if not kept:
        raise RuntimeError('entire coverage group rejected; cannot drop a registered group')
    return np.asarray(kept, dtype=np.int64), np.asarray(outputs, dtype=np.float64), rejected


def prepare(args: argparse.Namespace) -> None:
    parent = args.parent.resolve()
    output_root = args.output_root.resolve()
    if not output_root.is_relative_to(ROOT / 'results'):
        raise ValueError('output-root must be under results/')
    if args.max_groups < 0:
        raise ValueError('max-groups must be nonnegative')
    validate_canonical_dataset(parent)
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip())
    if dirty and not (args.diagnostic or args.dry_run):
        raise RuntimeError('canonical coverage preparation requires a clean committed tree')
    with np.load(parent, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    allow_safety_rejections = getattr(args, 'allow_safety_rejections', False)
    if allow_safety_rejections and not bool(arrays.get('meta_allow_safety_rejections', False)):
        raise ValueError('parent must allow the canonical safety-rejection policy')
    sidecar = parent.with_name(parent.stem + '_tech_variant_labels.npy')
    if not sidecar.is_file():
        raise ValueError('parent must already have a validated label sidecar')
    labels = get_or_build_tech_variant_labels(str(parent), args.device)
    if any(CODE_TO_TECH_VARIANT[int(code)][0] != args.tech for code in np.unique(labels)):
        raise ValueError('parent labels do not match selected technology')
    if tuple(arrays['meta_output_columns']) != FULL_TERMINAL_OUTPUT_COLUMN_ORDER:
        raise ValueError('parent is not the full-terminal output contract')
    allowed_rows = {'inputs', 'outputs', 'geometry', 'sample_class', 'row_ids',
                    'split_partition', 'split_rank'}
    if any(not key.startswith('meta_') and key not in allowed_rows for key in arrays):
        raise ValueError('unsupported parent row arrays; cannot safely append')
    config = TECH_CONFIGS[args.tech]
    pdk = Path(config.pycmg_tech.pdk_path).resolve()
    pdk_hash = sha256(pdk)
    osdi_hash = sha256(Path(OSDI_PATH))
    if osdi_hash != str(arrays['meta_osdi_sha256']):
        raise ValueError('parent and new labels must use the identical OSDI binary')

    @lru_cache(maxsize=None)
    def resolve_bin(code: int, length: float, nfin: float) -> int:
        variant = CODE_TO_TECH_VARIANT[code][1]
        device = config.pycmg_tech.get_device(f'{args.device}_{variant}')
        return _find_length_variant(str(pdk), device.pdk_device, length, nfin)

    jobs, inventory = plan_additions(arrays, labels, resolve_bin, args.rows_per_group)
    if args.max_groups:
        for row in [row for row in inventory if row['status'] == 'planned'][args.max_groups:]:
            row['status'] = 'budget_deferred'
        jobs = jobs[:args.max_groups]
    registration = dict(schema='bin-coverage-v1', source_commit=source, source_dirty=dirty,
                        parent_sha256=sha256(parent), pdk_sha256=pdk_hash,
                        osdi_sha256=osdi_hash, reserved_nfin=[8, 16],
                        rows_per_group=args.rows_per_group, max_groups=args.max_groups,
                        allow_safety_rejections=allow_safety_rejections,
                        parent_card_dir=str(args.parent_card_dir.resolve()) if args.parent_card_dir else None,
                        requested=sum(len(job.indices) for job in jobs), groups=len(jobs),
                        inventory=inventory, normalization='reuse control normalization',
                        temperature_arm='blocked: independent PDK fidelity audit incomplete')
    if args.dry_run:
        print(json.dumps(registration, indent=2, sort_keys=True))
        return
    if not jobs:
        raise ValueError('no eligible new geometry groups')
    if output_root.exists():
        raise FileExistsError('output root exists; choose an isolated new path')
    output_root.mkdir(parents=True)
    (output_root / 'registration.json').write_text(json.dumps(registration, indent=2, sort_keys=True))
    added: dict[str, list[np.ndarray]] = {key: [] for key in ('inputs', 'outputs', 'geometry', 'sample_class')}
    added_labels: list[np.ndarray] = []
    manifest = json.loads(str(arrays['meta_manifest_json']))
    cards = json.loads(str(arrays['meta_modelcard_sha256_json']))
    parent_cards = dict(cards)
    evaluated_cards: dict[Path, str] = {}
    added_rejected = 0
    train_geometry = arrays['geometry'][arrays['split_partition'] == 0]
    lower_geometry, upper_geometry = train_geometry.min(axis=0), train_geometry.max(axis=0)
    del train_geometry
    for group_index, job in enumerate(jobs):
        variant = CODE_TO_TECH_VARIANT[job.code][1]
        donor_geometry = arrays['geometry'][job.indices[0]]
        donor = Path(config.resolve_modelcard(args.device, variant, job.length,
                                              float(donor_geometry[0]))).resolve()
        card = Path(config.resolve_modelcard(args.device, variant, job.length, job.nfin)).resolve()
        card_evidence = validate_reference_cards(
            donor, card, config.get_model_name(args.device, variant), parent_cards,
            args.parent_card_dir)
        evaluated_cards.update(card_evidence)
        built = _create_model_and_instance(config, args.device, variant, job.length,
                                           job.nfin, job.temperature)
        if built is None:
            raise RuntimeError(f'OSDI instance rejected {job}')
        _, instance, process = built
        geometry = np.array([job.nfin, job.length, job.temperature, *process.as_array()])
        if not np.allclose(geometry[3:], donor_geometry[3:], rtol=1e-12, atol=0):
            raise ValueError('same-bin process fingerprint disagrees with parent')
        if np.any(geometry < lower_geometry) or np.any(geometry > upper_geometry):
            raise ValueError('coverage would widen frozen training support')
        inputs = arrays['inputs'][job.indices]
        rejection_path = output_root / 'rejections' / f'group_{group_index}.jsonl'
        kept, outputs, rejected = evaluate_rows(instance, inputs, arrays['row_ids'][job.indices],
            allow_safety_rejections, rejection_path, dict(tech=args.tech, device=args.device,
                variant=variant, L=job.length, NFIN=job.nfin, temperature_k=job.temperature))
        count = len(kept)
        added_rejected += len(rejected)
        added['inputs'].append(inputs[kept])
        added['outputs'].append(outputs)
        added['geometry'].append(np.tile(geometry, (count, 1)))
        added['sample_class'].append(arrays['sample_class'][job.indices[kept]])
        added_labels.append(np.full(count, job.code, dtype=labels.dtype))
        if any(sha256(path) != digest for path, digest in card_evidence.items()):
            raise RuntimeError('modelcard changed during label generation')
        cards.update({str(path): digest for path, digest in card_evidence.items()})
        manifest.append(dict(tech=args.tech, device=args.device, variant=variant,
            L=job.length, NFIN=job.nfin, temperature_k=job.temperature, pdk_bin=job.bin_id,
            modelcard_evidence={str(path): digest for path, digest in card_evidence.items()},
            status='complete', requested=len(inputs), kept=count, rejected=len(rejected),
            failure_reason_counts=dict(Counter(str(row['reason']) for row in rejected)),
            failed_coordinates=[row['voltages_dgsb'] for row in rejected],
            safety_rejection_artifact=str(rejection_path.relative_to(output_root)) if rejected else None))
    result, result_labels = append_rows(arrays, labels,
        {key: np.concatenate(parts) for key, parts in added.items()}, np.concatenate(added_labels))
    count = len(result_labels) - len(labels)
    result.update(meta_source_commit=np.array(source), meta_source_dirty=np.array(dirty),
        meta_generator_release=np.array(GENERATOR_RELEASE),
        meta_parent_dataset_sha256=np.array(sha256(parent)),
        meta_parent_source_commit=arrays['meta_source_commit'],
        meta_bin_coverage_registration_json=np.array(json.dumps(registration, sort_keys=True)),
        meta_generator_command=np.array(' '.join(sys.argv)),
        meta_dataset_variant=np.array(str(arrays['meta_dataset_variant']) + '_bin_coverage_v1'),
        meta_manifest_json=np.array(json.dumps(manifest, sort_keys=True)),
        meta_modelcard_sha256_json=np.array(json.dumps(cards, sort_keys=True)),
        meta_allow_rejected_points=np.array(bool(args.diagnostic)))
    result['meta_requested_rows'] = np.array(int(arrays['meta_requested_rows']) + count + added_rejected)
    result['meta_kept_rows'] = np.array(int(arrays['meta_kept_rows']) + count)
    result['meta_rejected_rows'] = np.array(int(arrays['meta_rejected_rows']) + added_rejected)
    if count + added_rejected != registration['requested']:
        raise RuntimeError('new row counts do not match the registered request')
    if sha256(pdk) != pdk_hash or sha256(Path(OSDI_PATH)) != osdi_hash:
        raise RuntimeError('reference source changed during generation')
    if any(sha256(path) != digest for path, digest in evaluated_cards.items()):
        raise RuntimeError('modelcard changed during generation')
    if not args.diagnostic and (subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
        text=True).strip() != source or subprocess.check_output(['git', 'status', '--porcelain'],
        cwd=ROOT, text=True).strip()):
        raise RuntimeError('source changed during generation')
    control = output_root / 'control'
    control.mkdir()
    for path in (parent, parent.with_suffix('.npz.complete'), sidecar,
                 parent.with_name(parent.stem + '_tech_variant_labels.meta.npz')):
        if path.is_file():
            shutil.copy2(path, control / path.name)
    target = output_root / 'coverage' / parent.name
    target.parent.mkdir()
    np.savez_compressed(target, **result)
    np.save(target.with_name(target.stem + '_tech_variant_labels.npy'), result_labels)
    write_sidecar_meta(target, result['geometry'], result_labels)
    if not args.diagnostic:
        target.with_suffix('.npz.complete').write_text(json.dumps(dict(dataset=target.name,
            dataset_sha256=sha256(target), rows=len(result_labels), source_commit=source,
            generator_release=GENERATOR_RELEASE, source_dirty=False), indent=2, sort_keys=True))
        validate_canonical_dataset(target)
    print(f'{count} OSDI rows added, {added_rejected} safety rejections in {len(jobs)} training groups: {target}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--tech', choices=('tsmc5', 'tsmc6', 'tsmc7', 'tsmc12', 'tsmc16'), required=True)
    parser.add_argument('--device', choices=('nmos', 'pmos'), required=True)
    parser.add_argument('--rows-per-group', type=int, default=64)
    parser.add_argument('--parent-card-dir', type=Path,
                        help='archived/recovered donor cards; exact parent hashes required')
    parser.add_argument('--max-groups', type=int, default=0, help='0 includes all eligible groups')
    parser.add_argument('--allow-safety-rejections', action='store_true',
                        help='exclude and audit only the parent canonical safety-rejection reasons')
    parser.add_argument('--dry-run', action='store_true', help='print registration without generating labels')
    parser.add_argument('--diagnostic', action='store_true', help='allow dirty source; never write a training-ready marker')
    prepare(parser.parse_args())


if __name__ == '__main__':
    main()
