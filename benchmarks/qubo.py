"""Spin QUBO convention used by RL-EDA: -(2x-1)^T Q (2x-1)."""
import numpy as np
import torch


def validate_solutions(X, dimension, alphabet_size):
    if X.ndim != 2 or X.shape[1] != dimension or not torch.all((X >= 0) & (X < alphabet_size) & (X == X.long())):
        raise ValueError("Invalid solution shape or alphabet")


class QUBO:
    alphabet_size = 2
    maximize = True

    def __init__(self, Q, instance_id="qubo", metadata=None):
        self.Q = torch.as_tensor(Q, dtype=torch.float32)
        if self.Q.ndim != 2 or self.Q.shape[0] != self.Q.shape[1] or not torch.isfinite(self.Q).all():
            raise ValueError("Q must be a finite square matrix")
        if not torch.allclose(self.Q, self.Q.T):
            raise ValueError("Q must be symmetric")
        self.dimension = len(self.Q)
        self.instance_id = instance_id
        self.instance_metadata = {"convention": "-(2x-1)^T Q (2x-1)", **(metadata or {})}

    @classmethod
    def generated(cls, n, seed=0, instance_id=None):
        rng = np.random.default_rng(seed)
        Q = rng.normal(size=(n, n))
        return cls((Q + Q.T) / 2, instance_id or f"qubo-n{n}-s{seed}", {"seed": seed, "source": "generated"})

    @torch.no_grad()
    def evaluate(self, X):
        validate_solutions(X, self.dimension, self.alphabet_size)
        Q = self.Q.to(X.device)
        spins = X.to(Q.dtype) * 2 - 1
        return -torch.einsum("bi,ij,bj->b", spins, Q, spins)
