"""Sparse parent-only logits plus a bounded, per-variable gated dense residual."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class SparseConditionalNetwork(nn.Module):
    def __init__(self, dimension, alphabet_size, hidden, layers, embedding_dim):
        super().__init__()
        self.dimension, self.alphabet_size = dimension, alphabet_size
        self.variable_embedding = nn.Embedding(dimension, embedding_dim)
        width = dimension * (alphabet_size + 1) + embedding_dim
        blocks = []
        for _ in range(layers):
            blocks += [nn.Linear(width, hidden), nn.Tanh()]
            width = hidden
        self.net = nn.Sequential(*blocks, nn.Linear(width, alphabet_size))

    def forward(self, X, visibility, variable):
        values = F.one_hot(X.long(), self.alphabet_size).to(self.variable_embedding.weight.dtype)
        if visibility.ndim == 3:
            values = values[:, None]
        masked_values = values * visibility.unsqueeze(-1)
        features = torch.cat([masked_values.flatten(-2), visibility.to(values.dtype), self.variable_embedding(variable)], -1)
        return self.net(features)


class DenseResidualNetwork(SparseConditionalNetwork):
    def __init__(self, *args, residual_bound=2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.residual_bound = residual_bound

    def forward(self, X, visibility, variable):
        return self.residual_bound * torch.tanh(super().forward(X, visibility, variable))


class DAGResidualPolicy(nn.Module):
    policy_arch = "shared-v1"
    gate_name = "beta"
    input_encoding = "masked-onehot+visibility+target-embedding"
    combiner_type = "sparse+beta*bounded-dense"

    def __init__(self, dimension, alphabet_size=2, hidden=64, layers=2, embedding_dim=16,
                 policy_mode="hybrid", beta_mode="learned", beta_init=.1, beta_fixed=.1,
                 residual_bound=2.0, likelihood_chunk_size=128):
        super().__init__()
        if dimension < 1 or alphabet_size not in (2, 3) or policy_mode not in ("hybrid", "sparse-only", "dense-only"):
            raise ValueError("Invalid policy dimension, alphabet, or mode")
        if beta_mode not in ("learned", "fixed", "zero") or not 0 < beta_init < 1 or not 0 <= beta_fixed <= 1:
            raise ValueError("Invalid beta configuration")
        if min(hidden, layers, embedding_dim, likelihood_chunk_size) < 1 or residual_bound <= 0:
            raise ValueError("Policy sizes and residual bound must be positive")
        self.dimension, self.alphabet_size, self.policy_mode = dimension, alphabet_size, policy_mode
        self.beta_mode, self.likelihood_chunk_size = beta_mode, likelihood_chunk_size
        args = (dimension, alphabet_size, hidden, layers, embedding_dim)
        self.sparse = SparseConditionalNetwork(*args) if policy_mode != "dense-only" else None
        self.dense = DenseResidualNetwork(*args, residual_bound=residual_bound) if policy_mode != "sparse-only" else None
        if policy_mode == "hybrid" and beta_mode == "learned":
            self.beta_logits = nn.Parameter(torch.full((dimension,), math.log(beta_init/(1-beta_init))))
            self.register_buffer("fixed_beta", None)
        else:
            self.register_parameter("beta_logits", None)
            value = beta_fixed if policy_mode == "hybrid" and beta_mode == "fixed" else 0.0
            self.register_buffer("fixed_beta", torch.full((dimension,), value))

    @property
    def beta(self):
        return self.beta_logits.sigmoid() if self.beta_logits is not None else self.fixed_beta

    @property
    def gate_values(self):
        return self.beta

    def gate_regularization(self, config):
        return config.beta_penalty * self.beta.sum()

    def conditional_logits(self, X, parent_mask, prefix_mask, variable):
        if self.policy_mode == "dense-only":
            return self.dense(X, prefix_mask, variable)
        sparse_logits = self.sparse(X, parent_mask, variable)
        if self.policy_mode == "sparse-only":
            return sparse_logits
        return sparse_logits + self.beta[variable].unsqueeze(-1) * self.dense(X, prefix_mask, variable)

    @torch.no_grad()
    def sample(self, structures, return_action_log_probs=False):
        structures.validate()
        order, adjacency = structures.permutation, structures.adjacency
        B, n = order.shape
        if n != self.dimension:
            raise ValueError("Structure dimension differs from policy")
        X = torch.zeros(B, n, dtype=torch.long, device=order.device)
        prefix = torch.zeros_like(X, dtype=torch.bool)
        rows, log_probs = torch.arange(B, device=X.device), []
        for step in range(n):
            variable = order[:, step]
            parents = adjacency[rows, :, variable] & prefix
            logits = self.conditional_logits(X, parents, prefix, variable)
            values = torch.distributions.Categorical(logits=logits).sample()
            X[rows, variable] = values
            log_probs.append(logits.log_softmax(-1).gather(1, values[:, None]).squeeze(1))
            prefix[rows, variable] = True
        return (X, torch.stack(log_probs, 1)) if return_action_log_probs else X

    def action_logits(self, X, structures):
        structures.validate()
        B, n = structures.permutation.shape
        if X.shape != (B, self.dimension) or n != self.dimension:
            raise ValueError("Solutions/structures have incompatible shapes")
        if not ((X >= 0) & (X < self.alphabet_size) & (X == X.long())).all():
            raise ValueError("Invalid solution alphabet")
        order = structures.permutation
        ranks = order.argsort(1)
        prefix = ranks[:, None, :] < torch.arange(n, device=X.device)[None, :, None]
        parents = structures.adjacency.transpose(1, 2).gather(1, order[:, :, None].expand(B, n, n))
        return self.conditional_logits(X, parents, prefix, order)

    def action_log_probs(self, X, structures):
        """Selected-action log probabilities [B,n], in GENERATION order."""
        logits = self.action_logits(X, structures)
        targets = X.gather(1, structures.permutation).long()
        return logits.log_softmax(-1).gather(2, targets[:, :, None]).squeeze(2)

    def log_prob(self, X, structures):
        return self.action_log_probs(X, structures).sum(1)

    def log_prob_matrix(self, X, structures, chunk_size=None):
        """Evaluate [B,L] alternative-structure likelihoods with bounded pair chunks."""
        B, L = len(X), len(structures)
        if B == 0 or L == 0:
            raise ValueError("Likelihood matrix requires nonempty solutions and structures")
        chunk_size = self.likelihood_chunk_size if chunk_size is None else chunk_size
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        result = []
        for start in range(0, B*L, chunk_size):
            pairs = torch.arange(start, min(start+chunk_size, B*L), device=X.device)
            result.append(self.log_prob(X[pairs//L], structures[pairs%L]))
        return torch.cat(result).reshape(B, L)

    def parameter_groups(self):
        return {"sparse": list(self.sparse.parameters()) if self.sparse is not None else [],
                "dense": list(self.dense.parameters()) if self.dense is not None else [],
                "beta": [self.beta_logits] if self.beta_logits is not None else []}

    def parameter_counts(self):
        counts = {name: sum(p.numel() for p in parameters) for name, parameters in self.parameter_groups().items()}
        return {**counts, "total": sum(counts.values())}

    def parameter_count(self):
        return self.parameter_counts()["total"]
