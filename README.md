# LUTorch

Python library to simulate memristor crossbar array networks, built on PyTorch.

## Installation

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/Jester-2-6/LUTorch.git
cd LUTorch
pip install -r requirements.txt
```

## Usage

Here is a minimal example using a LeNet-style model:

```python
import torch
from LUTorch import MemConv2d, MemLinear, MemReLU, load_lut


class LeNetMem(torch.nn.Module):
    def __init__(self, lut):
        super().__init__()
        self.conv1 = MemConv2d(1, 6, 5, lut)
        self.relu = MemReLU()
        self.pool = torch.nn.MaxPool2d(2, 2)
        self.conv2 = MemConv2d(6, 16, 5, lut)
        self.fc1 = MemLinear(16 * 4 * 4, 120, lut)
        self.fc2 = MemLinear(120, 84, lut)
        self.fc3 = MemLinear(84, 10, lut)
        self.softmax = torch.nn.Softmax(dim=1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.reshape(-1, 16 * 4 * 4)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        x = self.softmax(x)
        return x


lut = torch.tensor(load_lut())
model = LeNetMem(lut)
```

You can also import individual layers directly:

```python
from LUTorch.nn import MemConv2d, MemLinear, MemReLU
```

## Features

- Simulate memristor crossbar arrays using precomputed conductance/voltage lookup tables
- Drop-in replacements for `torch.nn.Linear` and `torch.nn.Conv2d`
- Compatible with standard PyTorch training loops

## Note

Always use `MemReLU` instead of `torch.nn.ReLU` when building memristor-based models.
All activations must remain in the range **[0, 1]** to avoid overflow in the lookup table.

## Contributing

Contributions are welcome! Please fork the repository and submit a pull request.

## License

This project is licensed under the MIT License.
