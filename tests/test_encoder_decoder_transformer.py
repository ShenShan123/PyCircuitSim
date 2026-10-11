"""Encoder–decoder contracts independent of trained-model accuracy."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external_compact_models"))

from neural_network.models.encoder_decoder import TransformerEncoderDecoderModel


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
    target = model(x, tech_codes=codes)
    path = tmp_path / "encoder_decoder.pt"
    torch.save(model.state_dict(), path)
    restored = _tiny_model()
    restored.load_state_dict(torch.load(path, weights_only=True))
    torch.testing.assert_close(restored(x, tech_codes=codes), target, rtol=0, atol=0)
    assert target.shape == (2, 6)
    assert torch.isfinite(target).all()
    # Feeding the deployed sequence back as labels must recover the same
    # causal predictions; a shifted label or leaking future target breaks this.
    torch.testing.assert_close(model(x, target, tech_codes=codes), target)
    assert any("multihead_attn" in name for name in model.state_dict())
