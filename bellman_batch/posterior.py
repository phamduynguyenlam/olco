"""Noiseless Gaussian conditioning on observed spin-QUBO features only."""
import math
import torch


class GaussianQUBO:
    def __init__(self, n, atol=.01, rtol=2e-5):
        self.n, self.atol, self.rtol = n, atol, rtol
        self.indices = torch.triu_indices(n, n, 1)
        self.width = 1 + n*(n-1)//2
        self.U = torch.empty(0, self.width, dtype=torch.float64)
        self.mean = torch.zeros(self.width, dtype=torch.float64)

    def features(self, X):
        X = torch.as_tensor(X, dtype=torch.float64, device='cpu').reshape(-1, self.n)
        if not ((X == 0) | (X == 1)).all():
            raise ValueError('Expected binary QUBO vectors')
        spin = 2*X-1
        i, j = self.indices
        return torch.cat([torch.full((len(X), 1), math.sqrt(self.n), dtype=torch.float64),
                          math.sqrt(2)*spin[:, i]*spin[:, j]], 1)

    def observe(self, X, values):
        for row, y in zip(self.features(X), torch.as_tensor(values).double().cpu()):
            if not torch.isfinite(y):
                raise ValueError('Nonfinite observed fitness')
            residual = row.clone()
            # Reorthogonalization avoids drift in nearly dependent features.
            for _ in range(2):
                residual -= self.U.T @ (self.U @ residual)
            norm = residual.norm()
            error = y - row @ self.mean
            tolerance = self.atol + self.rtol * abs(y.item())
            if norm <= 1e-10 * row.norm():
                if abs(error.item()) > tolerance:
                    raise ValueError(f'Inconsistent dependent QUBO observation: residual={error.item():.6g}, tolerance={tolerance:.6g}')
                continue
            unit = residual / norm
            self.mean += (error / norm) * unit
            self.U = torch.cat([self.U, unit[None]])

    def sample(self):
        z = torch.randn(self.width, dtype=torch.float64)
        return self.mean + z - self.U.T @ (self.U @ z)

    def predict(self, X, eta):
        return self.features(X) @ eta

    def state_dict(self):
        return {'n': self.n, 'atol': self.atol, 'rtol': self.rtol, 'U': self.U, 'mean': self.mean}
