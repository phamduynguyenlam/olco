"""State-value MLP and frozen EMA target; terminal value is zero by construction."""
import copy
import torch
from torch import nn


class Critic(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(2*n+2, 64), nn.Tanh(), nn.Linear(64, 32),
                                     nn.Tanh(), nn.Linear(32, 1))

    def forward(self, S):
        values = self.network(S).squeeze(-1)
        return torch.where(S[..., -1] > 0, values, torch.zeros_like(values))


def make_target(critic):
    return copy.deepcopy(critic).eval().requires_grad_(False)


@torch.no_grad()
def update_target(target, critic, tau):
    if not 0 < tau <= 1:
        raise ValueError("EMA tau must be in (0,1]")
    for dst, src in zip(target.parameters(), critic.parameters()):
        dst.lerp_(src, tau)
