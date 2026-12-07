"""Binary/ternary NK with most significant first table indices and mean fitness."""
import numpy as np
import torch
from .qubo import validate_solutions


class NK:
    maximize = True

    def __init__(self, neighbors, tables, alphabet_size=2, instance_id="nk", metadata=None):
        self.neighbors = torch.as_tensor(neighbors, dtype=torch.long)
        self.tables = torch.as_tensor(tables, dtype=torch.float32)
        if self.neighbors.ndim != 2:
            raise ValueError("neighbors must be [n,K+1]")
        self.dimension, width = self.neighbors.shape
        self.epistasis, self.alphabet_size = width - 1, alphabet_size
        if alphabet_size not in (2, 3) or not 0 <= self.epistasis < self.dimension:
            raise ValueError("Invalid NK alphabet or epistasis")
        if self.tables.shape != (self.dimension, alphabet_size ** width) or not torch.isfinite(self.tables).all():
            raise ValueError("Invalid NK lookup tables")
        if (self.neighbors < 0).any() or (self.neighbors >= self.dimension).any():
            raise ValueError("Invalid NK neighbor index")
        if any(len(set(row.tolist())) != width or i not in row for i, row in enumerate(self.neighbors)):
            raise ValueError("Each neighborhood must contain its locus and distinct variables")
        self.instance_id = instance_id
        self.instance_metadata = {"epistasis": self.epistasis, "alphabet_size": alphabet_size,
                                  "normalization": "mean", **(metadata or {})}

    @classmethod
    def generated(cls, n, epistasis, alphabet_size=2, seed=0, instance_id=None):
        if not 0 <= epistasis < n:
            raise ValueError("epistasis must satisfy 0 <= K < n")
        rng = np.random.default_rng(seed)
        neighbors = [sorted([i, *rng.choice([j for j in range(n) if j != i], epistasis, replace=False)]) for i in range(n)]
        tables = rng.random((n, alphabet_size ** (epistasis + 1)))
        return cls(neighbors, tables, alphabet_size, instance_id or f"nk{alphabet_size}-n{n}-k{epistasis}-s{seed}",
                   {"source": "generated", "seed": seed})

    @torch.no_grad()
    def evaluate(self, X):
        validate_solutions(X, self.dimension, self.alphabet_size)
        neighbors, tables = self.neighbors.to(X.device), self.tables.to(X.device)
        powers = self.alphabet_size ** torch.arange(self.epistasis, -1, -1, device=X.device)
        indices = (X[:, neighbors].long() * powers).sum(-1)
        return tables[torch.arange(self.dimension, device=X.device), indices].mean(1)
