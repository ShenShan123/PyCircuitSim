#!/usr/bin/env python3
"""Reject a frozen B geometry candidate before device-DC and circuit gates."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

if __name__ == '__main__':
    for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'PYCIRCUITSIM_TORCH_THREADS'):
        os.environ[variable] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'external_compact_models'))
sys.path.insert(0, str(ROOT))

from neural_network.data.current_jacobian import bias_regimes, load_current_jacobian
from neural_network.data.dataset import _sha256, validate_canonical_dataset
from neural_network.data.normalize import NormStats
from neural_network.data.sampling import persisted_split_indices, stratified_sample_indices
from pycircuitsim.models.mosfet_directnet_full import _load_artifacts
from scripts.screen_current_jacobian_candidate import (
    MATCHED_TRAINING_FIELDS, compare_values as compare_value_tails, predict, validate_heldout_scope,
)
from scripts.screen_worst_group_candidate import (
    SUBSET_SEED, TAIL_FACTOR, _codes, compare_derivative_guards, validate_original_rows,
)
from scripts.v777_select_checkpoint import physical_score


def validate_coverage_rows(
    control: dict[str, np.ndarray], candidate: dict[str, np.ndarray],
    control_codes: np.ndarray, candidate_codes: np.ndarray, control_sha: str,
) -> None:
    """Prove exact C prefix identity and no additions to held-out partitions."""
    if str(candidate.get('meta_parent_dataset_sha256', '')) != control_sha:
        raise ValueError('B parent dataset hash does not identify C')
    count, total = len(control['row_ids']), len(candidate['row_ids'])
    if total <= count or control_codes.shape != (count,) or candidate_codes.shape != (total,):
        raise ValueError('B must append rows with aligned global codes')
    for field in ('inputs', 'geometry', 'outputs', 'sample_class', 'row_ids', 'split_partition', 'split_rank'):
        if (control[field].dtype != candidate[field].dtype
                or not np.array_equal(control[field], candidate[field][:count])):
            raise ValueError(f'B changed original C {field}')
    if control['outputs'].dtype != np.float64:
        raise ValueError('B screen requires raw float64 reference values')
    if not np.array_equal(control_codes, candidate_codes[:count]):
        raise ValueError('B changed original C global codes')
    if not np.isin(candidate_codes[count:], np.unique(control_codes)).all():
        raise ValueError('B added codes outside the original technology vocabulary')
    if np.any(candidate['split_partition'][count:] != 0):
        raise ValueError('B may append only training rows')
    for name, data, codes in (('C', control, control_codes), ('B', candidate, candidate_codes)):
        ids = data['row_ids']
        if ids.dtype.kind not in 'iu' or len(np.unique(ids)) != len(ids):
            raise ValueError(f'{name} row identities are invalid')
        persisted_split_indices(np.column_stack([codes, data['geometry'][:, :3]]),
                                data['split_partition'], data['split_rank'])
    if (np.any(candidate['row_ids'][count:] <= control['row_ids'].max())
            or np.any(candidate['split_rank'][count:] <= control['split_rank'][control['split_partition'] == 0].max())):
        raise ValueError('B additions must extend training identities and ranks')


def validate_matched_markers(
    control: dict[str, Any], candidate: dict[str, Any], control_sha: str,
    candidate_sha: str, control_marker_sha: str, tech: str, device: str, train_rows: int,
) -> None:
    """Coverage and frozen-stat lineage are the only permitted recipe differences."""
    for name, marker, digest in (('C', control, control_sha), ('B', candidate, candidate_sha)):
        if marker.get('family') != 'directnet-full' or marker.get('dataset_sha256') != digest:
            raise ValueError(f'{name} bundle has the wrong family or dataset')
        if not str(marker.get('checkpoint', '')).endswith(f'_{device}_best.pt'):
            raise ValueError(f'{name} checkpoint polarity differs')
        training = marker.get('training', {})
        if training.get('tech_scope') != tech or any(field not in training for field in MATCHED_TRAINING_FIELDS):
            raise ValueError(f'{name} matched training metadata is incomplete')
        if (training.get('training_dirty') is not False or training['amp'] is not False
                or not re.fullmatch(r'[0-9a-f]{40}', str(training['training_commit']))
                or training['split_mode'] != 'combo' or training['init_from'] is not None
                or training['id_asinh_scale'] is not None
                or any(training.get(key) for key in ('worst_group', 'current_jacobian', 'selection', 'subthresh'))):
            raise ValueError(f'{name} is not a clean, from-scratch, value-only B comparison')
    for field in set(MATCHED_TRAINING_FIELDS) - {'split_order_sha256', 'normalization_rule'}:
        if control['training'][field] != candidate['training'][field]:
            raise ValueError(f'B matched training field differs: {field}')
    base, trial = control['training'], candidate['training']
    if base['normalization_rule'] != 'asinh-geomean-v1' or trial['normalization_rule'] != 'frozen-control-v1':
        raise ValueError('B normalization rules differ from the registered control')
    lineage = trial.get('normalization_from', {})
    if (not control.get('normalization_sha256')
            or candidate.get('normalization_sha256') != control['normalization_sha256']
            or lineage.get('sha256') != control['normalization_sha256']
            or lineage.get('control_marker_sha256') != control_marker_sha):
        raise ValueError('B normalization/control marker lineage differs')
    batch_size = base['config'].get('batch_size', 0)
    if not isinstance(batch_size, int) or batch_size < 1 or train_rows < 1:
        raise ValueError('invalid C full-pass batch size or training row count')
    steps = (train_rows + batch_size - 1) // batch_size
    if (base['epochs_run'] != 200 or base['steps_per_epoch'] != steps
            or base['optimizer_steps'] != 200 * steps or base['ema_updates'] != 200 * steps
            or base['swa_mode'] != 'ema' or base['config'].get('max_epochs') != 200
            or base['config'].get('patience', 0) < 201):
        raise ValueError('B must match all 200 C full-pass update and EMA counts')


def validate_normalization(control: NormStats, candidate: NormStats) -> None:
    for field, value in vars(control).items():
        if not np.array_equal(value, getattr(candidate, field)):
            raise ValueError(f'B normalization differs from C: {field}')


def compare_values(control: np.ndarray, candidate: np.ndarray, truth: np.ndarray,
                   inputs: np.ndarray, temperature: np.ndarray, polarity: float) -> tuple[dict[str, Any], list[str]]:
    """Keep eight-terminal tails/signs and relative leakage guards, without a leakage target."""
    if truth.dtype != np.float64 or any(value.shape != truth.shape or not np.isfinite(value).all()
                                        for value in (control, candidate, truth)):
        raise ValueError('B values require aligned finite raw float64 references')
    report, rejected = compare_value_tails(control, candidate, truth, inputs, temperature, polarity, TAIL_FACTOR)
    leakage = []
    for temp in np.unique(temperature):
        mask = temperature == temp
        _, base = physical_score(control[mask], truth[mask], inputs[mask], temperature[mask], polarity)
        _, trial = physical_score(candidate[mask], truth[mask], inputs[mask], temperature[mask], polarity)
        if not np.isfinite(trial).all():
            rejected.append(f'validation/{temp:g}K: unresolved off-current log error')
        else:
            for index, metric in enumerate(('median', 'p95')):
                if trial[index] > base[index]:
                    rejected.append(f'validation/{temp:g}K: off-current {metric} exceeds control')
        leakage.append(dict(temperature_k=float(temp),
            control=[float(value) if np.isfinite(value) else None for value in base],
            candidate=[float(value) if np.isfinite(value) else None for value in trial]))
    report['off_current_by_temperature'] = leakage
    return report, rejected


def _read_data(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        names = ('inputs', 'geometry', 'outputs', 'sample_class', 'row_ids', 'split_partition',
                 'split_rank', 'meta_parent_dataset_sha256', 'meta_parent_split_sha256')
        return {name: data[name] for name in names}


def screen(args: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(1)
    for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'PYCIRCUITSIM_TORCH_THREADS'):
        os.environ[variable] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    paths = [args.data, args.candidate_data, args.jacobian_data, args.current_jacobian,
             Path(str(args.current_jacobian)+'.complete'), Path(__file__)]
    markers = [json.loads(Path(str(path)+'.complete').read_text()) for path in (args.control, args.candidate)]
    for dataset, marker in zip((args.data, args.candidate_data), markers):
        validate_canonical_dataset(dataset)
        completion = dataset.with_suffix('.npz.complete')
        parent_marker = json.loads(completion.read_text())
        if (marker.get('dataset_source_commit') != parent_marker['source_commit']
                or marker.get('dataset_completion_marker_sha256') != _sha256(completion)):
            raise ValueError('B/C checkpoint dataset completion provenance differs')
    codes_paths = [path.with_name(path.stem+'_tech_variant_labels.npy')
                   for path in (args.data, args.candidate_data, args.jacobian_data)]
    paths.extend(codes_paths)
    paths.extend(path.with_suffix('.npz.complete') for path in (args.data, args.candidate_data, args.jacobian_data))
    for path, marker in zip((args.control, args.candidate), markers):
        paths.extend((path, Path(str(path)+'.complete'), path.parent/marker['normalization']))
    # Bind reused numerical helpers as well as all data/model artifacts.
    paths.extend(ROOT/path for path in ('scripts/screen_current_jacobian_candidate.py',
        'scripts/screen_worst_group_candidate.py', 'scripts/v777_select_checkpoint.py',
        'external_compact_models/neural_network/data/current_jacobian.py',
        'external_compact_models/neural_network/data/normalize.py',
        'external_compact_models/neural_network/losses/current_jacobian.py',
        'pycircuitsim/models/mosfet_directnet_full.py'))
    initial_hashes = {str(path.resolve()): _sha256(path) for path in paths}
    data, expanded = _read_data(args.data), _read_data(args.candidate_data)
    codes, expanded_codes = (np.load(path, allow_pickle=False) for path in codes_paths[:2])
    validate_coverage_rows(data, expanded, codes, expanded_codes, _sha256(args.data))
    validate_matched_markers(*markers, _sha256(args.data), _sha256(args.candidate_data),
        _sha256(Path(str(args.control)+'.complete')), args.tech, args.device,
        int(np.count_nonzero(data['split_partition'] == 0)))
    del expanded, expanded_codes
    labels = load_current_jacobian(args.current_jacobian, args.jacobian_data)
    if labels.metadata.get('tech') != args.tech or labels.metadata.get('device') != args.device:
        raise ValueError('O derivative sidecar technology/polarity differs')
    origin = _read_data(args.jacobian_data)
    origin_codes = np.load(codes_paths[2], allow_pickle=False)
    validate_original_rows(data, origin, codes, origin_codes)
    heldout = labels.partition != 0
    order = np.argsort(origin['row_ids'])
    positions = np.searchsorted(origin['row_ids'][order], labels.row_ids[heldout])
    if np.any(positions >= len(order)) or not np.array_equal(origin['row_ids'][order[positions]], labels.row_ids[heldout]):
        raise ValueError('O held-out derivative identities are missing')
    di = order[positions]
    dx, dg, dy = (origin[name][di] for name in ('inputs', 'geometry', 'outputs'))
    regimes = bias_regimes(dx, dy, args.device)
    validate_heldout_scope(origin['split_partition'], origin['geometry'][:, 2],
        bias_regimes(origin['inputs'], origin['outputs'], args.device), labels.partition[heldout], dg[:, 2], regimes)
    derivative_codes = _codes(origin_codes[di], args.tech)
    validation = np.flatnonzero(data['split_partition'] == 1)
    selected = stratified_sample_indices(np.column_stack([codes[validation], data['geometry'][validation, :3]]),
        min(args.value_rows, len(validation)), SUBSET_SEED)
    vi = validation[selected]
    x, geometry, truth = (data[name][vi] for name in ('inputs', 'geometry', 'outputs'))
    value_codes = _codes(codes[vi], args.tech)
    arrays = dict(value_row_ids=data['row_ids'][vi], reference_values=truth,
        derivative_row_ids=labels.row_ids[heldout], derivative_partition=labels.partition[heldout],
        reference_jacobian=labels.jacobian[heldout], derivative_scales=labels.scales)
    predictions, matrices = [], []
    control_stats = None
    for name, path in zip(('control', 'candidate'), (args.control, args.candidate)):
        cached, stats, _, _ = _load_artifacts(path)
        if control_stats is None:
            control_stats = stats
        validate_normalization(control_stats, stats)
        model = copy.deepcopy(cached).cpu().eval()
        values, _ = predict(model, stats, x, geometry, value_codes, labels.scales, False, args.batch_size)
        _, matrix = predict(model, stats, dx, dg, derivative_codes, labels.scales, True, args.batch_size)
        predictions.append(values)
        matrices.append(matrix)
        arrays.update({name+'_values': values, name+'_jacobian': matrix})
    values, rejected = compare_values(*predictions, truth, x, geometry[:, 2], 1. if args.device == 'nmos' else -1.)
    derivatives, derivative_rejections = compare_derivative_guards(*matrices,
        labels.jacobian[heldout], labels.scales, labels.partition[heldout], dg[:, 2], regimes)
    rejected.extend(derivative_rejections)
    if any(_sha256(Path(path)) != digest for path, digest in initial_hashes.items()):
        raise ValueError('B screen artifact changed during evaluation')
    predictions_path = args.output.with_suffix('.npz')
    np.savez_compressed(predictions_path, **arrays)
    return dict(status='REJECTED' if rejected else 'SCREEN_PASS', rejection_reasons=rejected,
        qualification_passed=False, device_dc_primary_passed=False,
        convergence='NOT_APPLICABLE: fixed-bias evaluation; no circuit solve',
        tech=args.tech, device=args.device, value_metrics=values, derivative_metrics=derivatives,
        rules=dict(value_rows=args.value_rows, subset_seed=SUBSET_SEED, tail_factor=TAIL_FACTOR,
                   off_log_guard='median and p95 no worse than C; no absolute leakage target'),
        next_requirement='Device-DC primary must improve >=5% per technology, then complete the full circuit pilot.',
        inference=dict(device='cpu', torch_threads=1, omp_threads=1, mkl_threads=1),
        provenance=dict(artifacts_sha256=initial_hashes, rows_and_predictions_sha256=_sha256(predictions_path)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('control', 'candidate', 'data', 'candidate-data', 'jacobian-data', 'current-jacobian', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--tech', choices=('tsmc5', 'tsmc12'), required=True)
    parser.add_argument('--device', choices=('nmos', 'pmos'), required=True)
    parser.add_argument('--value-rows', type=int, default=50000)
    parser.add_argument('--batch-size', type=int, default=1024)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if (not args.output.is_relative_to(ROOT/'results') or args.output.suffix != '.json'
            or not 1 <= args.value_rows <= 50000 or args.batch_size < 1):
        parser.error('invalid frozen settings or output (must be a results/ JSON path)')
    if args.output.exists() or args.output.with_suffix('.npz').exists():
        raise FileExistsError('use a new isolated B screening output path')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = screen(args)
    except Exception as exc:
        report = dict(status='ERROR', qualification_passed=False, device_dc_primary_passed=False,
            convergence='NOT_APPLICABLE: no circuit solve', tech=args.tech, device=args.device,
            rejection_reasons=[str(exc)], error_type=type(exc).__name__)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+'\n')
    print(json.dumps(dict(status=report['status'], report=str(args.output), rejection_reasons=report['rejection_reasons'])))
    return {'SCREEN_PASS': 0, 'REJECTED': 1, 'ERROR': 2}[report['status']]


if __name__ == '__main__':
    raise SystemExit(main())
