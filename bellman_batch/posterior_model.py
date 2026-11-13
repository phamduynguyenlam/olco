"""Archive set encoder and fixed-order distribution over incumbent bitstrings."""
import math
import torch
from torch import nn
from .policy import Actor


def incumbent(archive):
    if not archive:
        raise ValueError('Posterior contexts must have a nonempty archive')
    return min(archive, key=lambda x: (-archive[x], x))


class PosteriorModel(nn.Module):
    def __init__(self, n, hidden=20, embedding=32):
        super().__init__()
        self.n, self.embedding = n, embedding
        self.encoder = nn.Sequential(nn.Linear(n+1, embedding), nn.Tanh(), nn.Linear(embedding, embedding), nn.Tanh())
        self.actor = Actor(n, hidden, 2, state_dim=2*embedding+n+3)

    def context(self, archive, gamma):
        device = next(self.parameters()).device
        best = incumbent(archive)
        # Canonical order also removes order-dependent summation differences.
        points = sorted(archive)
        scores = torch.tensor([archive[x] for x in points], dtype=torch.float32, device=device)
        scale = scores.std(unbiased=False).clamp_min(1.)
        pairs = torch.cat([torch.tensor(points, dtype=torch.float32, device=device)*2-1,
                           ((scores-scores.mean())/scale)[:, None]], 1)
        embeddings = self.encoder(pairs)
        return torch.cat([embeddings.mean(0), embeddings.max(0).values,
                          scores.new_tensor(best), scores.new_tensor([archive[best]/scale.item(), math.log1p(len(archive)), gamma])])

    def orders(self, m, device):
        return torch.arange(self.n, device=device).expand(m, -1)

    def log_prob(self, X, archive, gamma):
        state = self.context(archive, gamma)
        X = torch.as_tensor(X, device=state.device, dtype=torch.long).reshape(-1, self.n)
        if len(archive) == 2**self.n:
            best = X.new_tensor(incumbent(archive))
            return torch.where((X == best).all(1), state.new_zeros(len(X)), state.new_full((len(X),), -torch.inf))
        orders = self.orders(len(X), X.device)
        logs = self.actor.action_logits(X, state, orders).log_softmax(-1)
        return logs.gather(-1, X[:, :, None]).squeeze(-1).sum(1)

    @torch.no_grad()
    def sample(self, archive, gamma, count):
        state = self.context(archive, gamma)
        if len(archive) == 2**self.n:
            return torch.tensor(incumbent(archive), device=state.device).expand(count, -1).clone()
        return self.actor.sample(state, self.orders(count, state.device), count)
