"""Shared autoregressive MLP using explicit visible partial assignments."""
import torch
from torch import nn
from torch.nn import functional as F


class ConditionalAutoregressivePolicy(nn.Module):
    def __init__(self, dimension, alphabet_size, latent_distribution, hidden=64, layers=2,
                 embedding_dim=16, dropout=0.0):
        super().__init__()
        if dropout != 0:
            raise ValueError("dropout must be zero for sample/log_prob consistency")
        self.dimension, self.alphabet_size = dimension, alphabet_size
        self.latent_distribution = latent_distribution
        kind = latent_distribution.kind
        self.conditioner = None
        if kind == "categorical":
            self.conditioner = nn.Embedding(latent_distribution.num_latents, embedding_dim)
        elif kind == "continuous":
            self.conditioner = nn.Linear(latent_distribution.latent_dim, embedding_dim)
        elif latent_distribution.is_permutation:
            self.conditioner = nn.Linear(dimension, embedding_dim)
        inputs = dimension * (alphabet_size + 2) + embedding_dim
        blocks = []
        for _ in range(layers):
            blocks.extend([nn.Linear(inputs, hidden), nn.Tanh()])
            inputs = hidden
        self.net = nn.Sequential(*blocks, nn.Linear(hidden, alphabet_size))
        self.embedding_dim = embedding_dim

    def _condition(self, U):
        if self.conditioner is None:
            return torch.zeros(len(U), self.embedding_dim, device=U.device, dtype=next(self.parameters()).dtype)
        if self.latent_distribution.is_permutation:
            return self.conditioner(U.to(next(self.parameters()).dtype) / max(1, self.dimension - 1))
        if self.latent_distribution.kind == "continuous":
            U = U.to(next(self.parameters()).dtype)
        return self.conditioner(U)

    def _order(self, U):
        if self.latent_distribution.is_permutation:
            return U.long()
        return torch.arange(self.dimension, device=U.device).expand(len(U), -1)

    def next_logits(self, X, visible, variable, U):
        dtype = next(self.parameters()).dtype
        values = F.one_hot(X.long(), self.alphabet_size).to(dtype) * visible.unsqueeze(-1)
        features = torch.cat([values.flatten(1), visible.to(dtype),
                              F.one_hot(variable, self.dimension).to(dtype), self._condition(U)], dim=1)
        return self.net(features)

    @torch.no_grad()
    def sample(self, U):
        X = torch.zeros(len(U), self.dimension, dtype=torch.long, device=U.device)
        visible = torch.zeros_like(X, dtype=next(self.parameters()).dtype)
        order, rows = self._order(U), torch.arange(len(U), device=U.device)
        for step in range(self.dimension):
            variable = order[:, step]
            logits = self.next_logits(X, visible, variable, U)
            X[rows, variable] = torch.distributions.Categorical(logits=logits).sample()
            visible[rows, variable] = 1
        return X

    def log_prob(self, X, U):
        if X.shape != (len(U), self.dimension):
            raise ValueError("X must have shape [len(U), dimension]")
        order, rows = self._order(U), torch.arange(len(U), device=U.device)
        visible = torch.zeros_like(X, dtype=next(self.parameters()).dtype)
        terms = []
        for step in range(self.dimension):
            variable = order[:, step]
            logits = self.next_logits(X, visible, variable, U)
            terms.append(F.log_softmax(logits, -1).gather(1, X[rows, variable, None].long()).squeeze(1))
            # New mask tensor: autograd needs earlier masks unmodified.
            visible = visible.scatter(1, variable[:, None], 1)
        return torch.stack(terms, 1).sum(1)

    def log_prob_matrix(self, X, U_candidates):
        B, L = len(X), len(U_candidates)
        expanded_X = X[:, None].expand(B, L, self.dimension).reshape(B * L, self.dimension)
        expanded_U = U_candidates[None].expand(B, *U_candidates.shape).reshape(B * L, *U_candidates.shape[1:])
        return self.log_prob(expanded_X, expanded_U).reshape(B, L)

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())
