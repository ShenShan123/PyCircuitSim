"""DirectNet MLP for six-surface full-terminal compact modeling."""

from __future__ import annotations

import torch
from torch import nn


class DirectNet(nn.Module):
    """MLP with a discrete technology embedding.

    The six outputs are ``i_d, i_g, i_b, qd, qg, qb`` in the canonical
    full-terminal order. Source current and charge are reconstructed by the
    runtime so every terminal stamp closes exactly.
    """

    def __init__(
        self,
        input_dim: int = 7,
        hidden_dim: int = 384,
        n_layers: int = 6,
        output_dim: int = 6,
        num_tech_codes: int = 18,
        tech_embed_dim: int = 32,
        tech_embed_dropout: float = 0.1,
        unknown_code_id: int = 17,
    ) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.num_tech_codes = num_tech_codes
        self.tech_embed_dim = tech_embed_dim
        self._tech_embed_dropout = tech_embed_dropout
        self._unknown_code_id = unknown_code_id

        self.tech_embedding = nn.Embedding(num_tech_codes, tech_embed_dim)
        layers: list[nn.Module] = []
        layer_input = input_dim + tech_embed_dim
        for _ in range(n_layers):
            layers.extend((nn.Linear(layer_input, hidden_dim), nn.SiLU()))
            layer_input = hidden_dim
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.net.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        x: torch.Tensor,
        tech_codes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if tech_codes is None:
            raise ValueError("DirectNet requires tech_codes")
        return self.net(torch.cat((x, self.embed(tech_codes)), dim=-1))

    def embed(self, tech_codes: torch.Tensor) -> torch.Tensor:
        """Technology embedding, with UNKNOWN dropout while training."""
        if self.training and self._tech_embed_dropout > 0.0:
            mask = (
                torch.rand(tech_codes.size(0), device=tech_codes.device)
                < self._tech_embed_dropout
            )
            tech_codes = tech_codes.clone()
            tech_codes[mask] = self._unknown_code_id
        return self.tech_embedding(tech_codes)

    def count_parameters(self) -> int:
        """Return the number of trainable parameters."""
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )


class DirectNetSplit(nn.Module):
    """Six-surface DirectNet plus an independent source-current network.

    Learning ``i_s`` through the shared trunk corrupts the drain slope at hot
    Vds ~ 0 (K diagnostic, 2026-10-04). Here ``main`` is exactly the default
    six-output DirectNet and ``source`` is a separate MLP fed the same inputs
    and a *detached* copy of ``main``'s technology embedding, so the source
    loss cannot reach any drain feature. ``source`` is initialized under a
    forked CPU generator, leaving ``main``'s initialization and every later
    random draw identical to a default DirectNet. Outputs follow
    ``KCL_CLOSURE_OUTPUT_COLUMN_ORDER``: (i_d, i_g, i_b, i_s, qd, qg, qb).
    """

    def __init__(
        self,
        input_dim: int = 7,
        hidden_dim: int = 384,
        n_layers: int = 6,
        num_tech_codes: int = 18,
        tech_embed_dim: int = 32,
        tech_embed_dropout: float = 0.1,
        unknown_code_id: int = 17,
        source_hidden_dim: int = 128,
        source_seed: int = 20261004,
    ) -> None:
        super().__init__()
        self.main = DirectNet(
            input_dim=input_dim, hidden_dim=hidden_dim, n_layers=n_layers,
            output_dim=6, num_tech_codes=num_tech_codes,
            tech_embed_dim=tech_embed_dim, tech_embed_dropout=tech_embed_dropout,
            unknown_code_id=unknown_code_id,
        )
        self.output_dim = 7
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(source_seed)
            layers: list[nn.Module] = []
            layer_input = input_dim + tech_embed_dim
            for _ in range(n_layers):
                layers.extend((nn.Linear(layer_input, source_hidden_dim), nn.SiLU()))
                layer_input = source_hidden_dim
            layers.append(nn.Linear(source_hidden_dim, 1))
            self.source = nn.Sequential(*layers)
            for module in self.source.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        x: torch.Tensor,
        tech_codes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if tech_codes is None:
            raise ValueError("DirectNetSplit requires tech_codes")
        embedding = self.main.embed(tech_codes)
        main = self.main.net(torch.cat((x, embedding), dim=-1))
        source = self.source(torch.cat((x, embedding.detach()), dim=-1))
        return torch.cat((main[:, :3], source, main[:, 3:]), dim=-1)

    def count_parameters(self) -> int:
        """Return the number of trainable parameters."""
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )


__all__ = ["DirectNet", "DirectNetSplit"]
