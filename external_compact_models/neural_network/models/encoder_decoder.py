"""Full-terminal Transformer with bidirectional context and causal decoding."""

from __future__ import annotations

import math
from dataclasses import replace

import torch
from torch import nn

from neural_network.models.transformer import TransformerEncoderModel
from neural_network.config import TransformerConfig


class TransformerEncoderDecoderModel(TransformerEncoderModel):
    """Encode the three physical context tokens, then cross-attend to them.

    Reuse BSIM-AR tokenizers, target ordering, and heads. Context is encoded
    once per forward call and never contains target labels. Every generated
    scalar stays attached to autograd so circuit Jacobians include the entire
    autoregressive chain. No prefix-cache optimization is used.
    """

    def __init__(
        self,
        input_dim: int = 7,
        target_dim: int = 6,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 340,
        dropout: float = 0.1,
        *,
        num_encoder_layers: int = 1,
        num_decoder_layers: int = 2,
        num_tech_codes: int = 5,
        tech_embed_dropout: float = 0.0,
        unknown_code_id: int | None = None,
        ar_target_dim: int = 6,
    ) -> None:
        if num_encoder_layers < 1 or num_decoder_layers < 1:
            raise ValueError("encoder and decoder must each have at least one layer")
        if num_layers != num_encoder_layers + num_decoder_layers:
            raise ValueError("num_layers must equal encoder plus decoder depth")
        super().__init__(
            input_dim=input_dim, target_dim=target_dim, d_model=d_model,
            nhead=nhead, num_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward, dropout=dropout,
            num_tech_codes=num_tech_codes,
            tech_embed_dropout=tech_embed_dropout,
            unknown_code_id=unknown_code_id, ar_target_dim=ar_target_dim,
        )
        self.num_layers = num_layers
        self.num_encoder_layers = num_encoder_layers
        self.num_decoder_layers = num_decoder_layers
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=True,
            activation="gelu",
        )
        self.transformer_decoder = nn.TransformerDecoder(
            layer, num_layers=num_decoder_layers, norm=nn.LayerNorm(d_model),
        )
        self._reset_parameters()
        scale = 1.0 / math.sqrt(2 * num_layers)
        for decoder in self.transformer_decoder.layers:
            nn.init.xavier_uniform_(decoder.self_attn.out_proj.weight, gain=scale)
            nn.init.xavier_uniform_(decoder.multihead_attn.out_proj.weight, gain=scale)
            nn.init.xavier_uniform_(decoder.linear2.weight, gain=scale)

    def _decode(
        self, scalars: torch.Tensor, memory: torch.Tensor,
    ) -> torch.Tensor:
        """Decode a label-free start token followed by previous targets only."""
        ids = torch.arange(
            self.input_dim, self.input_dim + scalars.size(1),
            device=scalars.device,
        )
        tokens = self._embed_ar_scalars(scalars)
        tokens = tokens + self.token_type_emb(ids).unsqueeze(0)
        mask = torch.triu(torch.ones(
            scalars.size(1), scalars.size(1), dtype=torch.bool,
            device=scalars.device,
        ), diagonal=1)
        return self.transformer_decoder(tokens, memory, tgt_mask=mask)

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor | None = None,
        *,
        tech_codes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if tech_codes is None:
            raise ValueError("tech_codes is required")
        context = self._add_token_type(self._embed_context(x, tech_codes))
        memory = self.transformer_encoder(context)
        start = x.new_zeros((x.size(0), 1))
        if y is not None:
            if y.shape != (x.size(0), self.target_dim):
                raise ValueError("teacher targets must have shape (batch, target_dim)")
            scalars = torch.cat([start, y[:, :self.ar_target_dim - 1]], dim=1)
            hidden = self._decode(scalars, memory)
            predictions = self._project_outputs(hidden, start_idx=0)
        else:
            scalars = start
            outputs = []
            for index in range(self.ar_target_dim):
                hidden = self._decode(scalars, memory)
                prediction = self.output_heads[index](hidden[:, -1]).squeeze(-1)
                outputs.append(prediction)
                if index + 1 < self.ar_target_dim:
                    scalars = torch.cat([scalars, prediction[:, None]], dim=1)
            predictions = torch.stack(outputs, dim=1)
        tail = self._parallel_tail_head(hidden[:, -1])
        return torch.cat([predictions, tail], dim=1)


def parameter_matched_config(
    baseline: TransformerConfig, num_tech_codes: int,
) -> TransformerConfig:
    """Match the existing six-target model by solving its integer FF width.

    Keep hidden width, heads, and total attention-block count. A one-unit
    change in shared FF width adds ``layers * (2 * d_model + 1)`` weights.
    Measure the intercept with real modules so embeddings, extra norms, and
    cross-attention all enter the budget. Preserve the caller's random state;
    measuring capacity must not change the subsequent seeded initialization.
    """
    if baseline.architecture != "decoder-only" or baseline.num_layers < 2:
        raise ValueError("matching requires a decoder-only baseline with >=2 layers")
    encoder_layers = baseline.num_layers // 2
    decoder_layers = baseline.num_layers - encoder_layers
    common = dict(
        d_model=baseline.d_model, nhead=baseline.nhead,
        num_layers=baseline.num_layers, dropout=baseline.dropout,
        num_tech_codes=num_tech_codes, target_dim=6, ar_target_dim=6,
    )
    with torch.random.fork_rng(devices=[]):
        reference = TransformerEncoderModel(
            **common, dim_feedforward=baseline.dim_feedforward,
        )
        budget = sum(p.numel() for p in reference.parameters() if p.requires_grad)
        probe = TransformerEncoderDecoderModel(
            **common, dim_feedforward=1,
            num_encoder_layers=encoder_layers, num_decoder_layers=decoder_layers,
        )
        intercept = sum(p.numel() for p in probe.parameters() if p.requires_grad)
    slope = baseline.num_layers * (2 * baseline.d_model + 1)
    width = max(1, round((budget - intercept) / slope + 1))
    matched = intercept + (width - 1) * slope
    if abs(matched - budget) / budget > 0.01:
        raise ValueError("no encoder-decoder FF width matches the parameter budget")
    return replace(
        baseline, architecture="encoder-decoder", dim_feedforward=width,
        num_encoder_layers=encoder_layers, num_decoder_layers=decoder_layers,
        parameter_budget=budget,
    )
