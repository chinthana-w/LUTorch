import torch

from LUTorch.nn import MemConv2d, MemLinear, MemReLU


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
