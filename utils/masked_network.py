"""Shared target-conditioned MLP with explicit visibility masks."""
import torch
from torch import nn
from torch.nn import functional as F


class MaskedConditionalNetwork(nn.Module):
    def __init__(self, dimension, alphabet_size, hidden, layers, embedding_dim, *, output_size=None):
        super().__init__()
        self.dimension, self.alphabet_size = dimension, alphabet_size
        self.variable_embedding = nn.Embedding(dimension, embedding_dim)
        width = dimension * (alphabet_size + 1) + embedding_dim
        blocks = []
        for _ in range(layers):
            blocks += [nn.Linear(width, hidden), nn.Tanh()]
            width = hidden
        self.net = nn.Sequential(*blocks, nn.Linear(width,alphabet_size if output_size is None else output_size))

    def input_features(self, X, visibility, variable):
        values = F.one_hot(X.long(), self.alphabet_size).to(self.variable_embedding.weight.dtype)
        if visibility.ndim == 3:
            values = values[:, None]
        masked_values = values * visibility.unsqueeze(-1)
        return torch.cat([masked_values.flatten(-2),visibility.to(values.dtype),self.variable_embedding(variable)],-1)

    def forward(self, X, visibility, variable, *, return_hidden=False):
        features = self.input_features(X,visibility,variable)
        if not return_hidden:
            return self.net(features)
        hidden = features
        for index in range(len(self.net)-1):
            hidden = self.net[index](hidden)
        return self.net[-1](hidden),hidden
