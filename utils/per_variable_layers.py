"""Vectorized independent affine maps indexed by natural variable ID."""
import math
import torch
from torch import nn


class VariableWiseLinear(nn.Module):
    def __init__(self, num_variables, in_features, out_features):
        super().__init__()
        if min(num_variables, in_features, out_features) < 1:
            raise ValueError("VariableWiseLinear dimensions must be positive")
        self.num_variables = num_variables
        self.in_features, self.out_features = in_features, out_features
        self.weight = nn.Parameter(torch.empty(num_variables, in_features, out_features))
        self.bias = nn.Parameter(torch.empty(num_variables, out_features))
        self.reset_parameters()

    def reset_parameters(self):
        # Same per-slice bound as nn.Linear; the target axis is NOT fan-in.
        bound = 1 / math.sqrt(self.in_features)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward_step(self, x, variable):
        if x.ndim != 2 or x.shape[-1] != self.in_features or variable.shape != x.shape[:1]:
            raise ValueError("Expected x [B,in_features] and variable [B]")
        if variable.dtype != torch.long or not ((variable >= 0) & (variable < self.num_variables)).all():
            raise ValueError("Target variable IDs must be long indices in range")
        return torch.bmm(x.unsqueeze(1), self.weight[variable]).squeeze(1) + self.bias[variable]

    def forward_all(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.num_variables, self.in_features):
            raise ValueError("Expected x [B,n,in_features] in natural target order")
        return torch.einsum("bni,nio->bno", x, self.weight) + self.bias
