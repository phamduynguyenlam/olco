"""Append-only query history and distinct archive summaries in fixed fitness units."""
import torch


class ArchiveState:
    def __init__(self, n, top_k=16):
        self.n, self.top_k = n, top_k
        self.queries = []
        self.distinct = {}
        self.best, self.best_solution = None, None
        self.b0, self.s0 = None, None

    def add(self, X, fitness):
        if X.ndim != 2 or X.shape[1] != self.n or not ((X == 0) | (X == 1)).all():
            raise ValueError("Expected binary [m,n] queries")
        if fitness.shape != (len(X),) or not torch.isfinite(fitness).all():
            raise ValueError("Expected one finite fitness per query")
        for bits, y in zip(X.detach().cpu().tolist(), fitness.detach().cpu().tolist()):
            key = tuple(bits)
            value = float(y)
            if key in self.distinct and self.distinct[key] != value:
                raise ValueError("This algorithm requires deterministic fitness")
            self.queries.append((key, value))
            self.distinct[key] = value
            if self.best is None or value > self.best:
                self.best, self.best_solution = value, key

    def initialize(self, X, fitness):
        if self.queries:
            raise ValueError("State already initialized")
        self.add(X, fitness)
        self.b0 = self.best
        # Population standard deviation, counting all initialization draws.
        self.s0 = max(fitness.detach().double().std(unbiased=False).item(), 1.)

    def tensor(self, remaining, horizon, device="cpu"):
        if self.b0 is None or remaining < 0 or horizon < 0 or remaining > horizon:
            raise ValueError("Invalid/uninitialized horizon state")
        # Deterministic lexicographic tie break; duplicates cannot bias top-K.
        top = sorted(self.distinct, key=lambda x: (-self.distinct[x], x))[:self.top_k]
        mean = torch.tensor(top, dtype=torch.float32).mean(0)
        result = torch.cat([torch.tensor(self.best_solution, dtype=torch.float32), mean,
                            torch.tensor([(self.best - self.b0) / self.s0,
                                          remaining / horizon if horizon else 0.])])
        if not torch.isfinite(result).all():
            raise FloatingPointError("Nonfinite normalized state")
        return result.to(device)

    def state_dict(self):
        return {"n": self.n, "top_k": self.top_k, "queries": self.queries, "distinct": self.distinct,
                "best": self.best, "best_solution": self.best_solution, "b0": self.b0, "s0": self.s0}
