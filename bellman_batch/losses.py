"""Tie-aware batch ranks, detached TD targets, and conditional per-bit PPO."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def batch_ranks(fitness):
    if fitness.ndim != 1 or len(fitness) == 0 or not torch.isfinite(fitness).all():
        raise ValueError("Expected nonempty finite batch fitness")
    if len(fitness) == 1:
        return torch.zeros_like(fitness, dtype=torch.float32)
    # Average ascending rank: 1 + #strictly-smaller + (#ties-1)/2.
    smaller = (fitness[:, None] > fitness[None, :]).sum(1)
    ties = (fitness[:, None] == fitness[None, :]).sum(1)
    rank = 1 + smaller.float() + (ties.float() - 1) / 2
    return 2 * (rank - 1) / (len(fitness) - 1) - 1


@torch.no_grad()
def td_target(reward, next_state, target):
    return (reward + target(next_state)).detach()


def critic_loss(critic, states, targets):
    return F.smooth_l1_loss(critic(states), targets.detach())


def actor_loss(actor, X, S, orders, old_logs, weights, clip=.2, kl_coef=1.):
    current = actor.action_logits(X, S, orders).log_softmax(-1)
    selected = X.gather(1, orders).unsqueeze(-1)
    old_logs = old_logs.detach()
    old_action = old_logs.gather(-1, selected).squeeze(-1)
    action = current.gather(-1, selected).squeeze(-1)
    ratios = (action - old_action).exp()
    if not torch.isfinite(ratios).all():
        raise FloatingPointError("Nonfinite conditional actor ratios")
    advantage = weights.detach()[:, None]
    surrogate = torch.minimum(ratios * advantage, ratios.clamp(1-clip, 1+clip) * advantage)
    kl = (old_logs.exp() * (old_logs - current)).sum(-1).mean()
    loss = -surrogate.mean() + kl_coef * kl
    return loss, {"ppo_exact_kl": kl.detach().item(),
                  "ppo_clip_fraction": ((ratios.detach() - 1).abs() > clip).float().mean().item()}
