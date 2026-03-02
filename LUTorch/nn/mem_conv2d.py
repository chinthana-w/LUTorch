import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from LUTorch.ref.memristor import G_STEPS, V_STEPS
from LUTorch.utils.map import map_table_index, map_weight_index


class MemConv2dFunction(Function):
    @staticmethod
    def forward(ctx, x, weight, bias, lookup_table, stride, padding, steps, table_size):
        ctx.save_for_backward(x, weight, bias, lookup_table)
        ctx.steps = steps
        ctx.table_size = table_size
        ctx.stride = stride
        ctx.padding = padding

        # Unfold input into patches: (B, C*kH*kW, num_patches)
        x_unfold = F.unfold(
            x, kernel_size=weight.shape[2], stride=stride, padding=padding
        )
        batch_size, num_features, num_patches = x_unfold.shape
        patch_size = weight.shape[2] * weight.shape[3]

        x_unfold = x_unfold.view(
            batch_size, num_features // patch_size, patch_size, num_patches
        )

        # Quantize weights and inputs
        quantized_weights = map_weight_index(weight, steps)
        quantized_weights = quantized_weights.view(
            1, weight.shape[0], weight.shape[1], patch_size
        )
        quantized_weights = quantized_weights.expand(batch_size, -1, -1, -1)
        quantized_weights = quantized_weights.clamp(0, lookup_table.size(0) - 1).long()

        quantized_inputs = map_table_index(x_unfold, table_size)
        quantized_inputs = quantized_inputs.clamp(0, lookup_table.size(1) - 1).long()

        # Vectorized lookup and reduce
        weight_indices = quantized_weights.unsqueeze(-1)  # (B, O, I, P, 1)
        input_indices = quantized_inputs.unsqueeze(1)     # (B, 1, I, P, N)

        table_values = lookup_table[weight_indices, input_indices]
        output = table_values.sum(dim=(2, 3))  # sum over I and P → (B, O, N)

        out_frame_size = (x.size(2) + 2 * padding - weight.shape[2]) // stride + 1
        output = output.view(batch_size, weight.shape[0], out_frame_size, out_frame_size)
        output += bias.view(1, -1, 1, 1)

        return output

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, bias, _ = ctx.saved_tensors
        stride = ctx.stride
        padding = ctx.padding
        grad_input = grad_weight = grad_bias = None

        if ctx.needs_input_grad[0]:
            grad_input = torch.nn.grad.conv2d_input(
                x.shape, weight, grad_output, stride, padding
            )
        if ctx.needs_input_grad[1]:
            grad_weight = torch.nn.grad.conv2d_weight(
                x, weight.shape, grad_output, stride, padding
            )
        if ctx.needs_input_grad[2]:
            grad_bias = grad_output.sum((0, 2, 3))

        return grad_input, grad_weight, grad_bias, None, None, None, None, None


class MemConv2d(nn.Conv2d):
    """A 2-D convolutional layer that uses a lookup table to simulate memristor crossbar
    behaviour.

    Args:
        in_channels: Number of channels in the input image.
        out_channels: Number of channels produced by the convolution.
        kernel_size: Size of the convolving kernel.
        lookup_table: Precomputed conductance/voltage lookup table.
        stride: Stride of the convolution. Defaults to ``1``.
        padding: Zero-padding added to both sides of the input. Defaults to ``0``.
        steps: Number of conductance quantisation steps. Defaults to ``G_STEPS``.
        table_size: Number of voltage quantisation steps. Defaults to ``V_STEPS``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        lookup_table: torch.Tensor,
        stride: int = 1,
        padding: int = 0,
        steps: int = G_STEPS,
        table_size: int = V_STEPS,
    ):
        super().__init__(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding
        )
        self.steps = steps
        self.table_size = table_size
        self.lookup_table = lookup_table.detach()
        self.lookup_table.requires_grad = False

        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size)
        )
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return MemConv2dFunction.apply(
            x,
            self.weight,
            self.bias,
            self.lookup_table,
            self.stride[0],
            self.padding[0],
            self.steps,
            self.table_size,
        )
