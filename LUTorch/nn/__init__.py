"""LUTorch neural network layers for memristor crossbar simulation."""

from LUTorch.nn.mem_linear import MemLinear, MemLinearFunction
from LUTorch.nn.mem_conv2d import MemConv2d, MemConv2dFunction
from LUTorch.nn.mem_relu import MemReLU

# Backward-compatible aliases (deprecated names)
memLinear = MemLinear
memConv2d = MemConv2d
memReLu = MemReLU
memConv2dFunc = MemConv2dFunction

__all__ = [
    "MemLinear",
    "MemLinearFunction",
    "MemConv2d",
    "MemConv2dFunction",
    "MemReLU",
    # Backward-compatible aliases
    "memLinear",
    "memConv2d",
    "memReLu",
    "memConv2dFunc",
]
