"""Random-order, per-variable binary MLP actor without DAG or latent models."""
import math
import torch
from torch import nn


class VariableLinear(nn.Module):
    def __init__(self, n, inputs, outputs):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n, inputs, outputs))
        self.bias = nn.Parameter(torch.empty(n, outputs))
        nn.init.uniform_(self.weight, -1 / math.sqrt(inputs), 1 / math.sqrt(inputs))
        nn.init.uniform_(self.bias, -1 / math.sqrt(inputs), 1 / math.sqrt(inputs))

    def step(self, X, variables):
        return torch.bmm(X[:, None], self.weight[variables]).squeeze(1) + self.bias[variables]

    def all(self, X):
        return torch.einsum("bni,nio->bno", X, self.weight) + self.bias


class Actor(nn.Module):
    def __init__(self, n, hidden=20, layers=2, state_dim=None):
        super().__init__()
        self.n, self.state_dim = n, 2 * n + 2 if state_dim is None else state_dim
        widths = [n + self.state_dim] + [hidden] * layers + [1]
        self.layers = nn.ModuleList(VariableLinear(n, a, b) for a, b in zip(widths[:-1], widths[1:]))

    def _state(self, S, m):
        S = S.to(device=self.layers[0].weight.device, dtype=self.layers[0].weight.dtype)
        if S.shape == (self.state_dim,):
            return S.expand(m, -1)
        if S.shape != (m, self.state_dim):
            raise ValueError("Expected state [2*n+2] or [m,2*n+2]")
        return S

    def _orders(self, orders, m):
        if orders.shape != (m, self.n) or orders.dtype != torch.long:
            raise ValueError("Expected long permutations [m,n]")
        if not torch.equal(orders.sort(1).values, torch.arange(self.n, device=orders.device).expand(m, -1)):
            raise ValueError("Each order must be a permutation")

    def forward_step(self, prefix, S, variables):
        values = torch.cat([prefix, self._state(S, len(prefix))], -1)
        for layer in self.layers[:-1]:
            values = layer.step(values, variables).tanh()
        logit = self.layers[-1].step(values, variables).squeeze(-1)
        return torch.stack([torch.zeros_like(logit), logit], -1)

    @torch.no_grad()
    def sample(self, S, orders, m):
        self._orders(orders, m)
        prefix = self.layers[0].weight.new_zeros(m, self.n)
        X = torch.zeros(m, self.n, device=prefix.device, dtype=torch.long)
        for j in range(self.n):
            variable = orders[:, j]
            logits = self.forward_step(prefix, S, variable)
            bit = torch.multinomial(logits.softmax(-1), 1).squeeze(1)
            X.scatter_(1, variable[:, None], bit[:, None])
            prefix.scatter_(1, variable[:, None], bit[:, None].to(prefix.dtype) * 2 - 1)
        return X

    def action_logits(self, X, S, orders):
        """Return [m,d,2] in generation order, using identical teacher-forced prefixes."""
        m = len(X)
        self._orders(orders, m)
        if X.shape != (m, self.n) or not ((X == 0) | (X == 1)).all():
            raise ValueError("Expected binary solutions [m,n]")
        positions = orders.argsort(1)
        visibility = positions[:, None, :] < positions[:, :, None]  # [m,target,source]
        spin = X.to(self.layers[0].weight.dtype) * 2 - 1
        prefix = spin[:, None, :] * visibility
        state = self._state(S, m)[:, None, :].expand(-1, self.n, -1)
        values = torch.cat([prefix, state], -1)
        for layer in self.layers[:-1]:
            values = layer.all(values).tanh()
        logit = self.layers[-1].all(values).squeeze(-1)
        logit = logit.gather(1, orders)
        return torch.stack([torch.zeros_like(logit), logit], -1)
