"""B changes geometry coverage, never heldout identity, compute or normalization."""
from __future__ import annotations

import copy
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from scripts import screen_bin_coverage_candidate as screen_module
from scripts.screen_bin_coverage_candidate import (
    MATCHED_TRAINING_FIELDS, compare_values, validate_coverage_rows,
    validate_matched_markers, validate_normalization,
)
from neural_network.data.normalize import NormStats


def arrays() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    control = dict(inputs=np.zeros((3, 4)), outputs=np.ones((3, 6)),
        geometry=np.array([[4, 16e-9, 300.15], [6, 16e-9, 300.15], [6, 20e-9, 300.15]]),
        sample_class=np.zeros(3, dtype=np.int8), row_ids=np.array([11, 13, 17]),
        split_partition=np.array([0, 1, 2]), split_rank=np.array([0, 0, 0]))
    candidate = {key: np.concatenate([value, value[:1]]) for key, value in control.items()}
    candidate['row_ids'][-1] = 19
    candidate['split_rank'][-1] = 1
    candidate['geometry'][-1, 0] = 5
    candidate['meta_parent_dataset_sha256'] = np.array('c'*64)
    return control, candidate


@pytest.mark.parametrize('field', ['outputs', 'inputs', 'geometry', 'sample_class',
                                  'row_ids', 'split_partition', 'split_rank'])
def test_b_rejects_changed_original_rows_even_with_matching_parent_hash(field: str) -> None:
    control, candidate = arrays()
    validate_coverage_rows(control, candidate, np.zeros(3, dtype=int), np.zeros(4, dtype=int), 'c'*64)
    candidate[field].flat[0] += 1
    with pytest.raises(ValueError):
        validate_coverage_rows(control, candidate, np.zeros(3, dtype=int), np.zeros(4, dtype=int), 'c'*64)


def test_b_rejects_swapped_parent_and_added_holdout_or_changed_codes() -> None:
    control, candidate = arrays()
    with pytest.raises(ValueError, match='parent'):
        validate_coverage_rows(control, candidate, np.zeros(3, dtype=int), np.zeros(4, dtype=int), 'x'*64)
    candidate['split_partition'][-1] = 1
    with pytest.raises(ValueError, match='training'):
        validate_coverage_rows(control, candidate, np.zeros(3, dtype=int), np.zeros(4, dtype=int), 'c'*64)
    candidate['split_partition'][-1] = 0
    with pytest.raises(ValueError, match='codes'):
        validate_coverage_rows(control, candidate, np.zeros(3, dtype=int), np.ones(4, dtype=int), 'c'*64)


def markers() -> tuple[dict[str, Any], dict[str, Any]]:
    training = {field: None for field in MATCHED_TRAINING_FIELDS}
    training.update(training_dirty=False, training_commit='a'*40, tech_scope='tsmc5',
        amp=False, init_from=None, split_mode='combo', seed=42, normalization_rule='asinh-geomean-v1',
        epochs_run=200, steps_per_epoch=2, optimizer_steps=400, ema_updates=400,
        swa_mode='ema', config={'batch_size': 2, 'max_epochs': 200, 'patience': 201})
    control = dict(family='directnet-full', checkpoint='tsmc5_dnf_medium_nmos_best.pt',
        dataset_sha256='c'*64, normalization_sha256='n'*64, training=training)
    candidate = copy.deepcopy(control)
    candidate['dataset_sha256'] = 'b'*64
    candidate['training'].update(normalization_rule='frozen-control-v1',
        normalization_from={'sha256': 'n'*64, 'control_marker_sha256': 'm'*64})
    return control, candidate


@pytest.mark.parametrize('field,value', [('epochs_run', 199), ('steps_per_epoch', 3),
    ('optimizer_steps', 401), ('ema_updates', 399), ('normalization_rule', 'asinh-geomean-v1'),
    ('worst_group', {'coefficient': .1}), ('current_jacobian', {'coefficient': .1}),
    ('id_asinh_scale', 1e-10), ('selection', {'test': True})])
def test_b_rejects_changed_schedule_transform_and_auxiliary_objectives(field: str, value: Any) -> None:
    control, candidate = markers()
    validate_matched_markers(control, candidate, 'c'*64, 'b'*64, 'm'*64, 'tsmc5', 'nmos', 4)
    candidate['training'][field] = value
    with pytest.raises(ValueError):
        validate_matched_markers(control, candidate, 'c'*64, 'b'*64, 'm'*64, 'tsmc5', 'nmos', 4)


def test_b_requires_correct_norm_and_control_marker_lineage() -> None:
    control, candidate = markers()
    candidate['training']['normalization_from']['control_marker_sha256'] = 'other'
    with pytest.raises(ValueError, match='lineage'):
        validate_matched_markers(control, candidate, 'c'*64, 'b'*64, 'm'*64, 'tsmc5', 'nmos', 4)
    stats = NormStats(mode='asinh', input_mean=np.zeros(7), input_std=np.ones(7),
        input_min=-np.ones(7), input_max=np.ones(7), output_mean=np.zeros(6),
        output_std=np.ones(6), asinh_scale=np.ones(6))
    changed = copy.deepcopy(stats)
    changed.output_mean[0] = 1
    with pytest.raises(ValueError, match='normalization'):
        validate_normalization(stats, changed)


def test_b_value_guards_have_no_absolute_leakage_target_but_reject_regressions() -> None:
    truth = np.tile([1e-5, 1e-8, 1e-8, 1e-16, 1e-16, 1e-16], (40, 1))
    control = truth * 10
    candidate = truth * 5  # Above 0.5 decades, but better than control.
    inputs = np.tile([.5, 0., 0., 0.], (40, 1))
    temperatures = np.repeat([300.15, 398.15], 20)
    records, rejected = compare_values(control, candidate, truth, inputs, temperatures, 1.)
    assert not rejected and len(records['off_current_by_temperature']) == 2
    candidate[20:, 0] = truth[20:, 0] * 11
    _, rejected = compare_values(control, candidate, truth, inputs, temperatures, 1.)
    assert any('398.15K' in reason and 'off-current' in reason for reason in rejected)
    candidate = control.copy()
    candidate[:, 4] += 1e-12
    _, rejected = compare_values(control, candidate, truth, inputs, temperatures, 1.)
    assert any('tail regression' in reason for reason in rejected)


def test_complete_b_screen_keeps_dc_primary_and_qualification_unclaimed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    control_data, expanded = arrays()
    for data in (control_data, expanded):
        data['inputs'][:, 0] = .5
        data['outputs'][:] = [1e-5, 1e-8, 1e-8, 1e-16, 1e-16, 1e-16]
        data['meta_parent_split_sha256'] = np.array('original-split')
    control_data['meta_parent_dataset_sha256'] = np.array('original-parent')
    cpath, bpath, opath = (tmp_path/name for name in ('C.npz', 'B.npz', 'O.npz'))
    np.savez(cpath, **control_data)
    expanded['meta_parent_dataset_sha256'] = np.array(screen_module._sha256(cpath))
    np.savez(bpath, **expanded)
    np.savez(opath, **control_data)
    for path, count in ((cpath, 3), (bpath, 4), (opath, 3)):
        path.with_suffix('.npz.complete').write_text(json.dumps({'source_commit': 'a'*40}))
        np.save(path.with_name(path.stem+'_tech_variant_labels.npy'), np.zeros(count, dtype=int))
    stats = NormStats(mode='asinh', input_mean=np.zeros(7), input_std=np.ones(7),
        input_min=-np.ones(7), input_max=np.ones(7), output_mean=np.zeros(6),
        output_std=np.ones(6), asinh_scale=np.ones(6))
    marker_c, marker_b = markers()
    checkpoints = []
    for arm, marker, path in (('C', marker_c, cpath), ('B', marker_b, bpath)):
        directory = tmp_path/arm
        directory.mkdir()
        checkpoint = directory/marker['checkpoint']
        checkpoint.write_bytes(b'test checkpoint')
        norm = directory/'tsmc5_dnf_medium_nmos_norm.npz'
        stats.save(str(norm))
        marker.update(dataset_sha256=screen_module._sha256(path), dataset_source_commit='a'*40,
            dataset_completion_marker_sha256=screen_module._sha256(path.with_suffix('.npz.complete')),
            normalization=norm.name, normalization_sha256=screen_module._sha256(norm))
        marker['training'].update(steps_per_epoch=1, optimizer_steps=200, ema_updates=200)
        if arm == 'B':
            marker['training']['normalization_from'].update(sha256=screen_module._sha256(norm),
                control_marker_sha256=screen_module._sha256(Path(str(checkpoints[0])+'.complete')))
        Path(str(checkpoint)+'.complete').write_text(json.dumps(marker))
        checkpoints.append(checkpoint)
    jacobian_path = tmp_path/'labels.npz'
    jacobian_path.write_bytes(b'test derivative sidecar')
    Path(str(jacobian_path)+'.complete').write_text('{}')
    matrix = np.zeros((4, 4))
    matrix[0, 0] = matrix[2, 2] = 1.
    matrix[0, 2] = matrix[2, 0] = -1.
    labels = SimpleNamespace(metadata={'tech': 'tsmc5', 'device': 'nmos'},
        row_ids=np.array([13, 17]), partition=np.array([1, 2]),
        jacobian=np.tile(matrix, (2, 1, 1)), scales=np.ones((4, 4)))
    monkeypatch.setattr(screen_module, 'validate_canonical_dataset', lambda path: None)
    monkeypatch.setattr(screen_module, 'load_current_jacobian', lambda *args: labels)
    monkeypatch.setattr(screen_module, '_load_artifacts', lambda path: (torch.nn.Identity(), stats, None, None))
    def prediction(model: Any, norm: Any, inputs: np.ndarray, geometry: np.ndarray,
                   codes: np.ndarray, scales: np.ndarray, derivatives: bool,
                   batch_size: int) -> tuple[np.ndarray, np.ndarray | None]:
        return (np.tile(control_data['outputs'][0], (len(inputs), 1)),
                np.tile(matrix, (len(inputs), 1, 1)) if derivatives else None)
    monkeypatch.setattr(screen_module, 'predict', prediction)
    args = argparse.Namespace(control=checkpoints[0], candidate=checkpoints[1], data=cpath,
        candidate_data=bpath, jacobian_data=opath, current_jacobian=jacobian_path,
        tech='tsmc5', device='nmos', output=tmp_path/'report.json', value_rows=10, batch_size=4)
    report = screen_module.screen(args)
    assert report['status'] == 'SCREEN_PASS'
    assert report['device_dc_primary_passed'] is False
    assert report['qualification_passed'] is False
    with np.load(args.output.with_suffix('.npz')) as evidence:
        np.testing.assert_array_equal(evidence['value_row_ids'], [13])
        np.testing.assert_array_equal(evidence['derivative_row_ids'], [13, 17])
