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

    def forward(self, values, variable_index=None):
        if values.ndim==3:
            projected = torch.bmm(values.transpose(0,1),self.weight.transpose(1,2))
            return projected.transpose(0,1)+self.bias
        if isinstance(variable_index,torch.Tensor):
            weight = self.weight[variable_index]
            return torch.bmm(weight,values.unsqueeze(-1)).squeeze(-1)+self.bias[variable_index]
        return F.linear(values,self.weight[variable_index],self.bias[variable_index])


class MaskedConditionalNetwork(nn.Module):
    def __init__(self, dimension, alphabet_size, hidden, layers, embedding_dim):
        super().__init__()
        self.dimension, self.alphabet_size = dimension, alphabet_size
        self.variable_embedding = nn.Embedding(dimension, embedding_dim)
        width = dimension * (alphabet_size + 1) + embedding_dim
        blocks = []
        for _ in range(layers):
            blocks += [PerVariableLinear(dimension,width,hidden),nn.Tanh()]
            width = hidden
        self.net = nn.Sequential(*blocks,PerVariableLinear(dimension,width,alphabet_size))

    def forward(self, X, visibility, variable, *, variable_index=None, first_layer_offset=None):
        """first_layer_offset is added to the first per-variable linear output before its
        activation (a conditional low-rank adapter); None leaves the network unchanged."""
        values = F.one_hot(X.long(), self.alphabet_size).to(self.variable_embedding.weight.dtype)
        if visibility.ndim == 3:
            values = values[:, None]
        masked_values = values * visibility.unsqueeze(-1)
        features = torch.cat([masked_values.flatten(-2), visibility.to(values.dtype), self.variable_embedding(variable)], -1)
        hidden = features
        for index in range(len(self.net)-1):
            layer = self.net[index]
            hidden = layer(hidden,variable_index) if isinstance(layer,PerVariableLinear) else layer(hidden)
            if index==0 and first_layer_offset is not None:
                hidden = hidden+first_layer_offset
        if len(self.net)==1 and first_layer_offset is not None:
            raise ValueError('A first-layer offset needs at least one hidden layer')
        return self.net[-1](hidden,variable_index)
