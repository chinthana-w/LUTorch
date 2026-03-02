import torch
import torch.nn as nn


class MemReLU(nn.ReLU):
    """A ReLU activation that clamps output to ``[0, 1]``.

    Using this layer instead of ``torch.nn.ReLU`` prevents overflow when values
    must remain within the memristor operating range.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, 0, 1)
