"""Target-conditioned MLPs with explicit visibility masks."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class PerVariableLinear(nn.Module):
    def __init__(self, dimension, in_features, out_features):
        super().__init__()
        bound = 1/math.sqrt(in_features)
        self.weight = nn.Parameter(torch.empty(dimension,out_features,in_features).uniform_(-bound,bound))
        self.bias = nn.Parameter(torch.empty(dimension,out_features).uniform_(-bound,bound))

    def forward(self, values, variable):
        if values.ndim==3:
            # Teacher forcing scores all targets in natural column order.
            projected = torch.bmm(values.transpose(0,1),self.weight.transpose(1,2))
            return projected.transpose(0,1)+self.bias
        # One fixed-order rollout step scores the same variable in every row.
        weight = self.weight.index_select(0,variable[:1]).squeeze(0)
        bias = self.bias.index_select(0,variable[:1]).squeeze(0)
        return F.linear(values,weight,bias)


class MaskedConditionalNetwork(nn.Module):
    def __init__(self, dimension, alphabet_size, hidden, layers, embedding_dim, *, per_variable=False):
        super().__init__()
        self.dimension, self.alphabet_size = dimension, alphabet_size
        self.variable_embedding = nn.Embedding(dimension, embedding_dim)
        self.per_variable = per_variable
        width = dimension * (alphabet_size + 1) + embedding_dim
        blocks = []
        for _ in range(layers):
            linear = PerVariableLinear(dimension,width,hidden) if per_variable else nn.Linear(width,hidden)
            blocks += [linear, nn.Tanh()]
            width = hidden
        output = PerVariableLinear(dimension,width,alphabet_size) if per_variable else nn.Linear(width,alphabet_size)
        self.net = nn.Sequential(*blocks,output)

    def forward(self, X, visibility, variable, *, return_hidden=False):
        values = F.one_hot(X.long(), self.alphabet_size).to(self.variable_embedding.weight.dtype)
        if visibility.ndim == 3:
            values = values[:, None]
        masked_values = values * visibility.unsqueeze(-1)
        features = torch.cat([masked_values.flatten(-2), visibility.to(values.dtype), self.variable_embedding(variable)], -1)
        if self.per_variable:
            hidden = features
            for index in range(len(self.net)-1):
                layer = self.net[index]
                hidden = layer(hidden,variable) if isinstance(layer,PerVariableLinear) else layer(hidden)
            logits = self.net[-1](hidden,variable)
            return (logits,hidden) if return_hidden else logits
        if not return_hidden:
            return self.net(features)
        hidden = features
        for index in range(len(self.net)-1):
            hidden = self.net[index](hidden)
        return self.net[-1](hidden),hidden
