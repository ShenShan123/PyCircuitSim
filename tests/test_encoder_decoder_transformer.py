"""Encoder–decoder contracts independent of trained-model accuracy."""

from __future__ import annotations

import sys
import json
import hashlib
from pathlib import Path

import torch
import pytest
import numpy as np
from dataclasses import asdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external_compact_models"))

from neural_network.models.encoder_decoder import TransformerEncoderDecoderModel
from neural_network.models.encoder_decoder import parameter_matched_config
from neural_network.models.transformer import TransformerEncoderModel
from neural_network.config import TransformerConfig, tech_scope_vocab_size
from neural_network.cli.train import SIZE_PRESETS


def _tiny_model() -> TransformerEncoderDecoderModel:
    torch.manual_seed(42)
    return TransformerEncoderDecoderModel(
        d_model=8, nhead=2, num_layers=2, num_encoder_layers=1,
        num_decoder_layers=1, dim_feedforward=16, dropout=0.0,
        num_tech_codes=2,
    ).eval()


def test_spine_saves_and_reloads_real_encoder_decoder(tmp_path: Path) -> None:
    model = _tiny_model()
    x = torch.randn(2, 7)
    codes = torch.tensor([0, 1])
    target = model(x, vt_codes=codes)
    path = tmp_path / "encoder_decoder.pt"
    torch.save(model.state_dict(), path)
    restored = _tiny_model()
    restored.load_state_dict(torch.load(path, weights_only=True))
    torch.testing.assert_close(restored(x, vt_codes=codes), target, rtol=0, atol=0)
    assert target.shape == (2, 6)
    assert torch.isfinite(target).all()
    # Feeding the deployed sequence back as labels must recover the same
    # causal predictions; a shifted label or leaking future target breaks this.
    torch.testing.assert_close(model(x, target, vt_codes=codes), target)
    assert any("multihead_attn" in name for name in model.state_dict())


@pytest.mark.parametrize("size", ("small", "medium", "large", "xl"))
@pytest.mark.parametrize("tech", ("tsmc5", "tsmc6", "tsmc7", "tsmc12", "tsmc16"))
def test_all_scales_match_actual_total_parameters(size: str, tech: str) -> None:
    baseline = TransformerConfig(**SIZE_PRESETS[("transformer", size)])
    vocab = tech_scope_vocab_size(tech)
    before = torch.random.get_rng_state()
    config = parameter_matched_config(baseline, vocab)
    assert torch.equal(before, torch.random.get_rng_state())
    common = dict(
        d_model=baseline.d_model, nhead=baseline.nhead,
        num_layers=baseline.num_layers, num_tech_codes=vocab,
        dropout=baseline.dropout,
    )
    reference = TransformerEncoderModel(
        **common, dim_feedforward=baseline.dim_feedforward,
    )
    candidate = TransformerEncoderDecoderModel(
        **common, dim_feedforward=config.dim_feedforward,
        num_encoder_layers=config.num_encoder_layers,
        num_decoder_layers=config.num_decoder_layers,
    )
    actual = sum(p.numel() for p in candidate.parameters() if p.requires_grad)
    target = sum(p.numel() for p in reference.parameters() if p.requires_grad)
    assert abs(actual - target) / target <= 0.01
    assert candidate.num_encoder_layers > 0 and candidate.num_decoder_layers > 0
    assert asdict(config)["architecture"] == "encoder-decoder"


def test_teacher_forcing_cannot_read_current_or_future_targets() -> None:
    model = _tiny_model()
    x, labels = torch.randn(2, 7), torch.randn(2, 6)
    codes = torch.tensor([0, 1])
    original = model(x, labels, vt_codes=codes)
    changed = labels.clone()
    changed[:, 2:] += 100
    mutated = model(x, changed, vt_codes=codes)
    torch.testing.assert_close(mutated[:, :3], original[:, :3], rtol=0, atol=0)
    assert not torch.allclose(mutated[:, 3:], original[:, 3:])


def test_rollout_jacobian_includes_previous_prediction_gradients() -> None:
    model = _tiny_model().double()
    codes = torch.tensor([0])
    x = torch.randn(1, 7, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda inputs: model(inputs, vt_codes=codes), (x,),
        eps=1e-6, atol=1e-5, rtol=1e-3,
    )
    model.zero_grad()
    # The final target depends on the first target's prediction, not only on
    # the input memory. Detaching rollout scalars makes this gradient vanish.
    model(x, vt_codes=codes)[:, -1].sum().backward()
    grad = model.output_heads[0].weight.grad
    assert grad is not None and grad.abs().sum() > 0
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_ar_cache_knob_is_inert_for_encoder_decoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """V7.8.0 re-gate arms enable PYCIRCUITSIM_NN_AR_CACHE for every family.

    The cached path re-implements the decoder-only encoder stack, so it must
    never run on an encoder-decoder module: an encoder-decoder arm with the
    knob on must equal the stock rollout bit for bit. If this fails, the fast
    arm's encoder-decoder rows no longer mean "every knob except P3".
    """
    import neural_network.models.transformer as transformer_module

    model = _tiny_model()
    x, codes = torch.randn(3, 7), torch.tensor([0, 1, 0])
    monkeypatch.setattr(transformer_module, "_AR_CACHE", False)
    stock = model(x, vt_codes=codes)
    monkeypatch.setattr(transformer_module, "_AR_CACHE", True)
    called = []
    monkeypatch.setattr(
        TransformerEncoderModel, "_ar_generate_cached",
        lambda self, *args: called.append(True),
    )
    cached = model(x, vt_codes=codes)
    assert not called
    torch.testing.assert_close(cached, stock, rtol=0, atol=0)


def _runtime_bundle(root: Path) -> Path:
    """Reuse the existing full-terminal normalization/marker fixture."""
    from tests.test_full_terminal_model_contracts import _write_checkpoint, BSIMAR
    checkpoint = _write_checkpoint(root, BSIMAR)
    model = _tiny_model()
    torch.save(model.state_dict(), checkpoint)
    config_path = root / "full_config.npz"
    with np.load(config_path) as old:
        config = {name: old[name] for name in old.files}
    config.update(
        architecture="encoder-decoder", num_layers=2,
        num_encoder_layers=1, num_decoder_layers=1,
        num_tech_codes=model.num_tech_codes,
    )
    np.savez(config_path, **config)
    marker_path = Path(str(checkpoint) + ".complete")
    marker = json.loads(marker_path.read_text())
    marker.update(
        architecture="encoder-decoder",
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        configuration_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
    )
    marker_path.write_text(json.dumps(marker))
    return checkpoint


@pytest.mark.parametrize("polarity", ("nmos", "pmos"))
def test_runtime_closure_and_source_shift_for_both_polarities(
    tmp_path: Path, polarity: str,
) -> None:
    from pycircuitsim.models.mosfet_bsimar import NMOS_TFF, PMOS_TFF
    path = _runtime_bundle(tmp_path)
    cls = NMOS_TFF if polarity == "nmos" else PMOS_TFF
    device = cls(
        "M1", ["d", "g", "s", "b"], model_path=str(path),
        L=16e-9, NFIN=2, vt_code=0,
    )
    device._caps_required = True
    bias = {"d": 0.2, "g": 0.3, "s": 0.05, "b": 0.1}
    currents, conductance, charges, capacitance = device._eval(bias)
    assert capacitance is not None
    for vector in (currents, charges):
        assert abs(vector.sum()) < 1e-12
    for matrix in (conductance, capacitance):
        np.testing.assert_allclose(matrix.sum(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(matrix.sum(axis=1), 0, atol=1e-12)
    shifted = device._eval({name: value + 0.4 for name, value in bias.items()})
    for original, translated in zip((currents, conductance, charges, capacitance), shifted):
        np.testing.assert_allclose(original, translated, rtol=1e-6, atol=1e-8)


def test_missing_decoder_depth_is_rejected_before_loading_weights(tmp_path: Path) -> None:
    from pycircuitsim.models.mosfet_bsimar import _load_artifacts
    path = _runtime_bundle(tmp_path)
    config_path = tmp_path / "full_config.npz"
    with np.load(config_path) as old:
        config = {name: old[name] for name in old.files if name != "num_decoder_layers"}
    np.savez(config_path, **config)
    marker_path = Path(str(path) + ".complete")
    marker = json.loads(marker_path.read_text())
    marker["configuration_sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    marker_path.write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="num_decoder_layers"):
        _load_artifacts(path)
