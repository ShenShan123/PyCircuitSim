"""Geometry additions must not turn inspected holdouts into training data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import prepare_bin_coverage_data as coverage
from scripts.prepare_bin_coverage_data import append_rows, plan_additions


def parent_arrays() -> tuple[dict[str, np.ndarray], np.ndarray]:
    geometry = np.array([[4, 16e-9, 300.15], [6, 16e-9, 300.15],
                         [10, 16e-9, 300.15], [4, 20e-9, 300.15],
                         [6, 20e-9, 300.15]], dtype=float)
    arrays = dict(geometry=geometry, inputs=np.zeros((5, 4)),
                  outputs=np.zeros((5, 6)), sample_class=np.zeros(5, dtype=np.int8),
                  row_ids=np.array([11, 15, 19, 22, 29]),
                  split_partition=np.array([0, 0, 2, 1, 0]),
                  split_rank=np.array([2, 0, 0, 0, 1]))
    return arrays, np.zeros(5, dtype=np.int64)


def bin_id(code: int, length: float, nfin: float) -> int:
    return 1 if nfin <= 5 else 2


def test_preserves_existing_holdout_and_requires_same_bin_training_donor() -> None:
    arrays, labels = parent_arrays()
    jobs, inventory = plan_additions(arrays, labels, bin_id, 8)
    assert [(job.nfin, job.length) for job in jobs] == [(5, 16e-9), (10, 20e-9)]
    assert any(row['status'] == 'existing_holdout' for row in inventory)
    assert any(row['status'] == 'no_training_donor' for row in inventory)
    assert all(job.nfin not in (8, 16) for job in jobs)


def test_does_not_copy_across_parameter_bins() -> None:
    arrays, labels = parent_arrays()
    jobs, _ = plan_additions(arrays, labels, lambda code, length, nfin: int(nfin), 8)
    assert jobs == []


def test_append_preserves_row_identity_rank_and_labels() -> None:
    arrays, labels = parent_arrays()
    additions = dict(inputs=np.ones((2, 4)), outputs=np.ones((2, 6)),
                     geometry=np.array([[5, 16e-9, 300.15]] * 2),
                     sample_class=np.array([1, 2], dtype=np.int8))
    result, result_labels = append_rows(arrays, labels, additions, np.zeros(2, dtype=int))
    for key, old in arrays.items():
        np.testing.assert_array_equal(result[key][:len(labels)], old)
    np.testing.assert_array_equal(result_labels[:len(labels)], labels)
    np.testing.assert_array_equal(result['row_ids'][-2:], [30, 31])
    np.testing.assert_array_equal(result['split_partition'][-2:], [0, 0])
    np.testing.assert_array_equal(result['split_rank'][-2:], [3, 4])


def test_rejects_missing_frozen_identity_and_duplicate_identity() -> None:
    arrays, labels = parent_arrays()
    arrays['row_ids'][1] = arrays['row_ids'][0]
    with pytest.raises(ValueError, match='row identities'):
        plan_additions(arrays, labels, bin_id, 8)
    del arrays['split_rank']
    with pytest.raises(ValueError, match='frozen'):
        plan_additions(arrays, labels, bin_id, 8)


def test_voltage_selection_is_deduplicated_and_bounded() -> None:
    arrays, labels = parent_arrays()
    jobs, _ = plan_additions(arrays, labels, bin_id, 1)
    assert all(len(job.indices) == 1 for job in jobs)
    with pytest.raises(ValueError, match='positive'):
        plan_additions(arrays, labels, bin_id, 0)


@pytest.mark.parametrize('diagnostic', [False, True])
@pytest.mark.parametrize('safety', [False, True])
def test_preparation_publishes_only_clean_canonical_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, diagnostic: bool, safety: bool,
) -> None:
    arrays, labels = parent_arrays()
    arrays['geometry'][1, 0] = 20
    if safety:
        arrays = {key: np.concatenate([value, value[:1]]) for key, value in arrays.items()}
        arrays['row_ids'][-1], arrays['split_rank'][-1] = 30, 3
        arrays['inputs'][-1, 0] = .1
        labels = np.concatenate([labels, labels[:1]])
    parent_count = len(labels)
    pdk = tmp_path / 'card.l'
    pdk.write_text('.model nch bsimcmg (level=72 tox=1n)\n')
    source = 'a' * 40
    arrays.update(meta_allow_rejected_points=np.array(False),
                  meta_allow_safety_rejections=np.array(safety),
                  meta_dataset_variant=np.array('test'), meta_dropped_bins=np.array(0),
                  meta_generator_release=np.array('V7.7.7'), meta_kept_rows=np.array(parent_count),
                  meta_requested_rows=np.array(parent_count), meta_rejected_rows=np.array(0),
                  meta_source_commit=np.array(source), meta_source_dirty=np.array(False),
                  meta_osdi_sha256=np.array(coverage.sha256(pdk)),
                  meta_modelcard_sha256_json=np.array(json.dumps({str(pdk): coverage.sha256(pdk)})),
                  meta_manifest_json=np.array(json.dumps([{'kept': parent_count}])),
                  meta_output_columns=np.array(coverage.FULL_TERMINAL_OUTPUT_COLUMN_ORDER))
    parent = tmp_path / 'tsmc5_dnf_nmos.npz'
    np.savez(parent, **arrays)
    np.save(parent.with_name(parent.stem + '_tech_variant_labels.npy'), labels)
    parent.with_suffix('.npz.complete').write_text(json.dumps(dict(dataset=parent.name,
        dataset_sha256=coverage.sha256(parent), rows=parent_count, source_commit=source,
        generator_release='V7.7.7')))
    monkeypatch.setattr(coverage, 'ROOT', tmp_path)
    monkeypatch.setattr(coverage, 'OSDI_PATH', str(pdk))
    monkeypatch.setattr(coverage, 'CODE_TO_TECH_VARIANT', {0: ('tsmc5', 'svt')})
    monkeypatch.setattr(coverage, 'get_or_build_tech_variant_labels', lambda *args: labels)
    monkeypatch.setattr(coverage, '_find_length_variant', lambda path, name, length, nfin: bin_id(0, length, nfin))
    monkeypatch.setattr(coverage.subprocess, 'check_output',
        lambda command, **kwargs: source if command[1] == 'rev-parse' else (' M file' if diagnostic else ''))
    config = SimpleNamespace(pycmg_tech=SimpleNamespace(pdk_path=pdk,
        get_device=lambda name: SimpleNamespace(pdk_device='nch')),
        resolve_modelcard=lambda *args: str(pdk), get_model_name=lambda *args: 'nch')
    monkeypatch.setattr(coverage, 'TECH_CONFIGS', {'tsmc5': config})
    monkeypatch.setattr(coverage, '_create_model_and_instance',
        lambda *args: (None, object(), SimpleNamespace(as_array=lambda: [])))
    monkeypatch.setattr(coverage, '_eval_single_point_with_reason',
        lambda *args, **kwargs: (None, 'terminal_current_over_1A') if safety and kwargs['vd'] == 0
        else ({key: 0.0 for key in coverage.FULL_TERMINAL_OUTPUT_COLUMN_ORDER}, None))
    output = tmp_path / 'results' / 'coverage'
    args = argparse.Namespace(parent=parent, output_root=output, device='nmos', tech='tsmc5',
        diagnostic=diagnostic, dry_run=False, rows_per_group=2, max_groups=1, parent_card_dir=None,
        allow_safety_rejections=safety)
    coverage.prepare(args)
    candidate = output / 'coverage' / parent.name
    assert (output / 'control' / parent.name).read_bytes() == parent.read_bytes()
    assert candidate.with_suffix('.npz.complete').exists() is not diagnostic
    if diagnostic:
        with pytest.raises(ValueError, match='completion marker'):
            coverage.validate_canonical_dataset(candidate)
    else:
        coverage.validate_canonical_dataset(candidate)
    with np.load(candidate) as result:
        assert len(result['outputs']) == parent_count + 1
        assert int(result['meta_rejected_rows']) == int(safety)
        assert int(result['meta_requested_rows']) == parent_count + 1 + int(safety)
        for key in ('row_ids', 'split_partition', 'split_rank', 'outputs'):
            np.testing.assert_array_equal(result[key][:parent_count], arrays[key])
        group = json.loads(str(result['meta_manifest_json']))[-1]
        assert (group['requested'], group['kept'], group['rejected']) == (1 + int(safety), 1, int(safety))
        if safety:
            assert group['failure_reason_counts'] == {'terminal_current_over_1A': 1}
            assert (output / group['safety_rejection_artifact']).is_file()
    with pytest.raises(FileExistsError):
        coverage.prepare(args)


def test_cards_must_match_full_parent_reference_not_only_features(tmp_path: Path) -> None:
    donor, target = tmp_path / 'donor.l', tmp_path / 'target.l'
    donor.write_text('.model nch bsimcmg (level=72 tox=1n unknown_parameter=3)\n')
    target.write_text('* Different generated header\n' + donor.read_text())
    hashes = {str(donor): coverage.sha256(donor)}
    coverage.validate_reference_cards(donor, target, 'nch', hashes)
    target.write_text('.model nch bsimcmg (level=72 tox=1n unknown_parameter=4)\n')
    with pytest.raises(ValueError, match='target modelcard differs'):
        coverage.validate_reference_cards(donor, target, 'nch', hashes)
    donor.write_text(donor.read_text() + '* donor changed\n')
    with pytest.raises(ValueError, match='preserved parent hashes'):
        coverage.validate_reference_cards(donor, target, 'nch', hashes)


def test_recovered_card_requires_exact_parent_hash_and_complete_physics(tmp_path: Path) -> None:
    donor, target = tmp_path / 'donor.l', tmp_path / 'target.l'
    archive = tmp_path / 'recovered'
    archive.mkdir()
    recovered = archive / donor.name
    recovered.write_text('* old header\n.model nch bsimcmg (level=72 unseen_parameter=3)\n')
    hashes = {str(recovered): coverage.sha256(recovered)}
    donor.write_text('* current header\n.model nch bsimcmg (level=72 unseen_parameter=3)\n')
    target.write_text(donor.read_text())
    evidence = coverage.validate_reference_cards(donor, target, 'nch', hashes, archive)
    assert set(evidence) == {donor, target, recovered}
    donor.write_text(donor.read_text().replace('parameter=3', 'parameter=4'))
    with pytest.raises(ValueError, match='current donor physics'):
        coverage.validate_reference_cards(donor, target, 'nch', hashes, archive)
    recovered.write_text(recovered.read_text() + '* modified archive\n')
    with pytest.raises(ValueError, match='recovered donor modelcard'):
        coverage.validate_reference_cards(donor, target, 'nch', hashes, archive)


@pytest.mark.parametrize('allow,reason,all_rejected,expected', [
    (False, 'terminal_current_over_1A', False, 'coverage label rejected'),
    (True, 'terminal_current_over_1A', False, None),
    (True, 'non_finite_output', True, 'entire coverage group'),
    (True, 'eval_exception:TypeError', False, 'coverage label rejected'),
])
def test_safety_exclusions_are_explicit_and_never_remove_a_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, allow: bool,
    reason: str, all_rejected: bool, expected: str | None,
) -> None:
    inputs = np.array([[0., 0., 0., 0.], [0.1, 0.2, 0., 0.]])
    def evaluate(*args: object, **kwargs: float) -> tuple[dict[str, float] | None, str]:
        if all_rejected or kwargs['vd'] == 0:
            return None, reason
        return {key: 0.0 for key in coverage.FULL_TERMINAL_OUTPUT_COLUMN_ORDER}, ''
    monkeypatch.setattr(coverage, '_eval_single_point_with_reason', evaluate)
    artifact = tmp_path / 'rejections.jsonl'
    if expected:
        with pytest.raises(RuntimeError, match=expected):
            coverage.evaluate_rows(object(), inputs, np.array([11, 12]), allow, artifact)
    else:
        kept, outputs, rejected = coverage.evaluate_rows(
            object(), inputs, np.array([11, 12]), allow, artifact)
        np.testing.assert_array_equal(kept, [1])
        assert outputs.shape == (1, 6)
        assert len(rejected) == 1
    rows = [json.loads(line) for line in artifact.read_text().splitlines()]
    assert rows[0]['parent_row_id'] == 11
    assert rows[0]['voltages_dgsb'] == inputs[0].tolist()
    assert rows[0]['reason'] == reason
