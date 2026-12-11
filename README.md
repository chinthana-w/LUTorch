# LUTorch

[![CI](https://github.com/chinthana-w/LUTorch/actions/workflows/ci.yml/badge.svg)](https://github.com/chinthana-w/LUTorch/actions/workflows/ci.yml)

LUTorch is a PyTorch library for simulating memristor crossbar array networks. Lookup-table layers stand in for `torch.nn.Linear` and `torch.nn.Conv2d`, so a normal PyTorch forward and backward pass can run on a precomputed conductance/voltage model of a crossbar.

## Installation

```bash
git clone https://github.com/chinthana-w/LUTorch.git
cd LUTorch
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

`requirements.txt` pins the CPU build of PyTorch used in CI. `install_requires` allows any `torch>=2.2` if you install the package into an environment that already has PyTorch. The editable install reads `data/mapped_lut.pkl` from this checkout; that file is not bundled in the wheel.

## Quick example

From the repository (or any working directory after the editable install):

```python
import torch
from LUTorch import MemLinear, MemReLU, load_lut

lookup_table = torch.tensor(load_lut(), dtype=torch.float32)
layer = MemLinear(4, 2, lookup_table)
activation = MemReLU()

# Crossbar inputs are quantized over [-1, 1]. MemReLU then clamps to [0, 1].
inputs = torch.tensor([[0.2, -0.4, 0.0, 0.8]], dtype=torch.float32)
print(activation(layer(inputs)))
```

A LeNet-style network built from the same layers is in `networks/LeNetMem.py`. Run this from the repository root:

```python
import torch
from networks.LeNetMem import LeNetMem
from LUTorch import load_lut

lookup_table = torch.tensor(load_lut(), dtype=torch.float32)
model = LeNetMem(lookup_table)
images = torch.rand(2, 1, 28, 28)
print(model(images).shape)  # torch.Size([2, 10])
```

Layers can also be imported from the subpackage:

```python
from LUTorch.nn import MemConv2d, MemLinear, MemReLU
```

## Features

- Simulate memristor crossbar arrays using a precomputed conductance/voltage lookup table
- Drop-in style replacements for `torch.nn.Linear` and `torch.nn.Conv2d`
- Backward passes use the standard PyTorch linear and convolution gradients

## Note

Use `MemReLU` instead of `torch.nn.ReLU` in memristor models. `MemReLU` clamps to **[0, 1]**. Weights and crossbar inputs outside **[-1, 1]** are quantized to the edge of the lookup table, so they no longer match an ideal dense or convolution layer.

## Contributors

Git history lists two GitHub accounts:

- [chinthana-w](https://github.com/chinthana-w) — memristor layers, lookup-table tooling, tests, CI, and the convolution backpropagation change. Those commits are authored as `chinthanaw <cwimalasuriya@gmail.com>` and as `Jester-2-6`. The `Jester-2-6` email is GitHub user id 33711287, the same account as `chinthana-w`.
- [claude](https://github.com/claude) — one commit (`c45c822`, author `Claude <noreply@anthropic.com>`) that split the neural-network layers into the `LUTorch.nn` package.

## Contributing

Contributions are welcome. Fork the repository and open a pull request.

## License

This repository has no `LICENSE` file. Add one before redistributing the code. An earlier README called the project MIT, but the license text was never added.
