"""Archive-conditioned autoregressive p on the full binary space (batch-source v2)."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class ArchivePolicy(nn.Module):
    def __init__(self, n, hidden=32, scale=1.0):
        super().__init__()
        self.n, self.hidden, self.scale = n, hidden, scale
        self.pair_encoder = nn.Sequential(nn.Linear(n + 1, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
        self.context = nn.Sequential(nn.Linear(2 * hidden + 3, hidden), nn.Tanh())
        self.cell = nn.GRUCell(1, hidden)
        self.head = nn.Linear(hidden, 1)
        # Full-support uniform initial generator, no pretrained weights.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.double()

    @property
    def device(self):
        return self.head.weight.device

    def encode(self, archive, progress):
        if not math.isfinite(progress) or not 0 <= progress <= 1:
            raise ValueError("progress must be t/T in [0,1]")
        if archive:
            pairs = torch.tensor([list(x) + [y / self.scale] for x, y in archive],
                                 device=self.device, dtype=torch.float64)
            embeddings = self.pair_encoder(pairs)
            mean, maximum = embeddings.mean(0), embeddings.max(0).values
            best = max(y for _, y in archive) / self.scale
        else:
            mean = maximum = self.head.weight.new_zeros(self.hidden)
            best = 0.0
        extra = mean.new_tensor([best, math.log1p(len(archive)), progress])
        return self.context(torch.cat([mean, maximum, extra]))

    def bit_logs(self, hidden):
        # Bounded logits keep every bit strictly positive, even under saturation.
        logits = 12 * torch.tanh(self.head(hidden).squeeze(-1) / 12)
        return torch.stack([F.logsigmoid(-logits), F.logsigmoid(logits)], -1)

    def p_log_prob(self, X, context):
        X = torch.as_tensor(X, device=self.device)
        if X.ndim != 2 or X.shape[1] != self.n or not ((X == 0) | (X == 1)).all():
            raise ValueError("Expected binary [batch,n] solutions")
        hidden = context.expand(len(X), -1)
        result = context.new_zeros(len(X))
        for j in range(self.n):
            result = result + self.bit_logs(hidden).gather(1, X[:, j:j+1].long()).squeeze(1)
            hidden = self.cell(X[:, j:j+1].double() * 2 - 1, hidden)
        return result

    def distribution(self, archive=(), progress=0.0):
        return AutoregressiveDistribution(self, tuple((tuple(x), float(y)) for x, y in archive), progress)


class AutoregressiveDistribution:
    """A context-bound p; archived solutions remain in its support."""
    def __init__(self, policy, archive, progress):
        self.policy, self.archive = policy, archive
        if len({x for x, _ in archive}) != len(archive):
            raise ValueError("Archive must contain distinct solutions")
        if any(len(x) != policy.n or any(bit not in (0, 1) for bit in x)
               or not math.isfinite(y) for x, y in archive):
            raise ValueError("Invalid archive")
        self.context = policy.encode(archive, progress)

    def log_prob(self, X):
        return self.policy.p_log_prob(X, self.context)

    @torch.no_grad()
    def sample(self, count):
        """IID draws with replacement from the same p used by log_prob."""
        if count < 1:
            raise ValueError("count must be positive")
        X = torch.zeros(count, self.policy.n, dtype=torch.long, device=self.policy.device)
        hidden = self.context.expand(count, -1)
        for j in range(self.policy.n):
            bit = torch.multinomial(self.policy.bit_logs(hidden).exp(), 1).squeeze(1)
            X[:, j] = bit
            hidden = self.policy.cell(bit[:, None].double() * 2 - 1, hidden)
        return X
