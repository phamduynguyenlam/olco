"""PV-DAG v2 and a matched-encoding per-variable legacy-combiner ablation."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .per_variable_layers import VariableWiseLinear
from .shared_dag_policy import DAGResidualPolicy


class PerVariableMLP(nn.Module):
    def __init__(self, dimension, alphabet_size, hidden, layers, encoding="masked", embedding_dim=16):
        super().__init__()
        if dimension < 1 or alphabet_size not in (2, 3) or min(hidden, layers) < 1:
            raise ValueError("Invalid per-variable MLP dimensions")
        if encoding not in ("masked", "matched-v1") or embedding_dim < 1:
            raise ValueError("Invalid per-variable input encoding")
        self.dimension, self.alphabet_size, self.encoding = dimension, alphabet_size, encoding
        self.variable_embedding = nn.Embedding(dimension, embedding_dim) if encoding == "matched-v1" else None
        width = dimension * (alphabet_size + 1) + embedding_dim if encoding == "matched-v1" else dimension * (1 if alphabet_size == 2 else alphabet_size)
        self.input_width = width
        self.layers = nn.ModuleList()
        for _ in range(layers):
            self.layers.append(VariableWiseLinear(dimension, width, hidden))
            width = hidden
        self.output = VariableWiseLinear(dimension, width, alphabet_size)

    def encode(self, X, visibility, variable=None):
        dtype = self.output.weight.dtype
        if self.encoding == "masked" and self.alphabet_size == 2:
            values = X.to(dtype) * 2 - 1
            return (values[:, None, :] if visibility.ndim == 3 else values) * visibility.to(dtype)
        values = F.one_hot(X.long(), self.alphabet_size).to(dtype)
        if visibility.ndim == 3:
            values = values[:, None]
        encoded = (values * visibility.unsqueeze(-1)).flatten(-2)
        if self.encoding == "matched-v1":
            encoded = torch.cat([encoded, visibility.to(dtype), self.variable_embedding(variable)], -1)
        return encoded

    def forward_step(self, X, visibility, variable):
        if X.shape != visibility.shape or X.ndim != 2 or X.shape[1] != self.dimension:
            raise ValueError("Expected solutions and step visibility [B,n]")
        values = self.encode(X, visibility, variable)
        for layer in self.layers:
            values = layer.forward_step(values, variable).tanh()
        return self.output.forward_step(values, variable)

    def forward_all(self, X, visibility_by_target):
        if X.ndim != 2 or X.shape[1] != self.dimension or visibility_by_target.shape != (len(X), self.dimension, self.dimension):
            raise ValueError("Expected solutions [B,n] and visibility [B,target,source]")
        variables = torch.arange(self.dimension, device=X.device).expand(len(X), -1)
        values = self.encode(X, visibility_by_target, variables)
        for layer in self.layers:
            values = layer.forward_all(values).tanh()
        return self.output.forward_all(values)

    def forward(self, X, visibility, variable):
        return self.forward_step(X, visibility, variable)


class PerVariableDAGPolicy(nn.Module):
    # Sampling, selected-action likelihood, and differentiable cross-structure
    # chunking use the unchanged architecture-independent v1 implementations.
    sample = DAGResidualPolicy.sample
    action_log_probs = DAGResidualPolicy.action_log_probs
    log_prob = DAGResidualPolicy.log_prob
    log_prob_matrix = DAGResidualPolicy.log_prob_matrix

    def __init__(self, dimension, alphabet_size=2, policy_arch="pervar-dag", policy_mode="hybrid",
                 dense_hidden=20, sparse_hidden=8, pervar_layers=2, gamma_mode="learned", gamma_init=.5,
                 gamma_fixed=.5, sparse_bound=2., hidden=64, layers=2, embedding_dim=16,
                 beta_mode="learned", beta_init=.1, beta_fixed=.1, residual_bound=2.,
                 legacy_encoding="matched-v1", likelihood_chunk_size=128):
        super().__init__()
        if policy_arch not in ("pervar-dag", "pervar-legacy") or policy_mode not in ("hybrid", "dense-only", "sparse-only"):
            raise ValueError("Invalid per-variable architecture or policy mode")
        if not math.isfinite(sparse_bound) or sparse_bound <= 0 or not math.isfinite(residual_bound) or residual_bound <= 0:
            raise ValueError("Logit correction bounds must be finite and positive")
        if likelihood_chunk_size < 1:
            raise ValueError("Likelihood chunk size must be positive")
        self.dimension, self.alphabet_size = dimension, alphabet_size
        self.policy_arch, self.policy_mode = policy_arch, policy_mode
        self.sparse_bound, self.residual_bound = sparse_bound, residual_bound
        self.likelihood_chunk_size = likelihood_chunk_size
        legacy = policy_arch == "pervar-legacy"
        encoding = legacy_encoding if legacy else "masked"
        self.input_encoding = ("masked-onehot+visibility+target-embedding" if encoding == "matched-v1" else
                               "masked-spin" if alphabet_size == 2 else "masked-onehot")
        self.combiner_type = "sparse+beta*bounded-dense" if legacy else "dense+gamma*bounded-sparse"
        self.gate_name = "beta" if legacy else "gamma"
        self.gate_mode = beta_mode if legacy else gamma_mode
        initial, fixed = (beta_init, beta_fixed) if legacy else (gamma_init, gamma_fixed)
        if self.gate_mode not in ("learned", "fixed", "zero") or not 0 < initial < 1 or not 0 <= fixed <= 1:
            raise ValueError("Invalid gate mode, initialization, or fixed value")
        dense_width, sparse_width, depth = (hidden, hidden, layers) if legacy else (dense_hidden, sparse_hidden, pervar_layers)
        self.sparse = PerVariableMLP(dimension, alphabet_size, sparse_width, depth, encoding, embedding_dim) if policy_mode != "dense-only" else None
        self.dense = PerVariableMLP(dimension, alphabet_size, dense_width, depth, encoding, embedding_dim) if policy_mode != "sparse-only" else None
        gate = nn.Parameter(torch.full((dimension,), math.log(initial/(1-initial)))) if policy_mode == "hybrid" and self.gate_mode == "learned" else None
        self.register_parameter(self.gate_name + "_logits", gate)
        value = fixed if policy_mode == "hybrid" and self.gate_mode == "fixed" else 0.
        self.register_buffer("fixed_" + self.gate_name, None if gate is not None else torch.full((dimension,), value))

    @property
    def gate_values(self):
        logits = getattr(self, self.gate_name + "_logits")
        return logits.sigmoid() if logits is not None else getattr(self, "fixed_" + self.gate_name)

    @property
    def beta(self):
        if self.gate_name != "beta":
            raise AttributeError("PV-DAG uses gamma, not beta")
        return self.gate_values

    @property
    def gamma(self):
        if self.gate_name != "gamma":
            raise AttributeError("The legacy combiner uses beta, not gamma")
        return self.gate_values

    def gate_regularization(self, config):
        coefficient = config.beta_penalty if self.gate_name == "beta" else config.gamma_penalty
        return coefficient * self.gate_values.sum()

    def _combine(self, dense, sparse, variables):
        if self.policy_mode == "sparse-only":
            return sparse  # Standalone sparse logits are unbounded.
        if self.policy_mode == "dense-only":
            return self.residual_bound * dense.tanh() if self.policy_arch == "pervar-legacy" else dense
        gate = self.gate_values[variables].unsqueeze(-1)
        if self.policy_arch == "pervar-legacy":
            return sparse + gate * self.residual_bound * dense.tanh()
        return dense + gate * self.sparse_bound * sparse.tanh()

    def conditional_logits(self, X, parent_mask, prefix_mask, variable):
        dense = self.dense.forward_step(X, prefix_mask, variable) if self.dense is not None else None
        sparse = self.sparse.forward_step(X, parent_mask, variable) if self.sparse is not None else None
        return self._combine(dense, sparse, variable)

    def branch_logits(self, X, structures):
        """Raw branch logits [B,target,D], with target in NATURAL variable order."""
        structures.validate()
        if X.shape != structures.permutation.shape or X.ndim != 2 or X.shape[1] != self.dimension:
            raise ValueError("Solutions/structures have incompatible shapes")
        if not ((X >= 0) & (X < self.alphabet_size) & (X == X.long())).all():
            raise ValueError("Invalid solution alphabet")
        ranks = structures.permutation.argsort(1)
        prefix = ranks[:, :, None] > ranks[:, None, :]
        parents = structures.adjacency.transpose(1, 2) & prefix
        dense = self.dense.forward_all(X, prefix) if self.dense is not None else None
        sparse = self.sparse.forward_all(X, parents) if self.sparse is not None else None
        return dense, sparse

    def action_logits(self, X, structures):
        dense, sparse = self.branch_logits(X, structures)
        variables = torch.arange(self.dimension, device=X.device)
        natural = self._combine(dense, sparse, variables)
        return natural.gather(1, structures.permutation[:, :, None].expand(-1, -1, self.alphabet_size))

    def parameter_groups(self):
        gate = getattr(self, self.gate_name + "_logits")
        return {"sparse": list(self.sparse.parameters()) if self.sparse is not None else [],
                "dense": list(self.dense.parameters()) if self.dense is not None else [],
                self.gate_name: [gate] if gate is not None else []}

    def parameter_counts(self):
        groups = self.parameter_groups()
        counts = {name: sum(p.numel() for p in groups[name]) for name in ("dense", "sparse")}
        counts["gate"] = sum(p.numel() for p in groups[self.gate_name])
        return {**counts, "total": sum(counts.values())}

    def parameter_count(self):
        return self.parameter_counts()["total"]
