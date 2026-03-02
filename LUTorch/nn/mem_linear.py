import torch
import torch.nn as nn
from torch.autograd import Function

from LUTorch.ref.memristor import G_STEPS, V_STEPS


class MemLinearFunction(Function):
    @staticmethod
    def forward(ctx, x, weight, bias, lookup_table, steps, table_size):
        ctx.save_for_backward(x, weight, bias, lookup_table)
        ctx.steps = steps
        ctx.table_size = table_size

        # Quantize weights and inputs
        quantized_weights = torch.round((weight + 1) * (steps - 1) / 2).long()
        quantized_weights = torch.clamp(quantized_weights, 0, steps - 1)

        quantized_inputs = torch.round((x + 1) * (table_size - 1) / 2).long()
        quantized_inputs = torch.clamp(quantized_inputs, 0, table_size - 1)

        # Vectorized lookup table access
        weight_expanded = quantized_weights.unsqueeze(0).expand(x.size(0), -1, -1)
        input_expanded = quantized_inputs.unsqueeze(1).expand(-1, weight.size(0), -1)

        table_values = lookup_table[weight_expanded, input_expanded]
        output = table_values.sum(dim=2)

        if bias is not None:
            output += bias

        return output

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, bias, lookup_table = ctx.saved_tensors

        grad_x = grad_output @ weight
        grad_weight = grad_output.t() @ x
        grad_bias = grad_output.sum(0)
        grad_lookup_table = None

        return grad_x, grad_weight, grad_bias, grad_lookup_table, None, None


class MemLinear(nn.Linear):
    """A linear layer that uses a lookup table to simulate memristor crossbar behaviour.

    Args:
        in_features: Size of each input sample.
        out_features: Size of each output sample.
        lookup_table: Precomputed conductance/voltage lookup table.
        steps: Number of conductance quantisation steps. Defaults to ``G_STEPS``.
        table_size: Number of voltage quantisation steps. Defaults to ``V_STEPS``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        lookup_table: torch.Tensor,
        steps: int = G_STEPS,
        table_size: int = V_STEPS,
    ):
        super().__init__(in_features, out_features)
        self.steps = steps
        self.table_size = table_size
        self.lookup_table = lookup_table.detach()
        self.lookup_table.requires_grad = False

        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return MemLinearFunction.apply(
            x, self.weight, self.bias, self.lookup_table, self.steps, self.table_size
        )
