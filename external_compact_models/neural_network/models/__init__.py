"""Full-terminal compact-model architectures.

- `DirectNet` — MLP predicting six independent terminal surfaces.
- `TransformerEncoderModel` — autoregressive six-surface Transformer.
"""

from neural_network.models.direct_net import DirectNet, DirectNetEnsemble
from neural_network.models.transformer import TransformerEncoderModel
from neural_network.models.encoder_decoder import TransformerEncoderDecoderModel

__all__ = [
    "DirectNet", "DirectNetEnsemble", "TransformerEncoderModel",
    "TransformerEncoderDecoderModel",
]
