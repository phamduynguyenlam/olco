"""Joint REINFORCE, conditional per-decision PPO, and separate graph score updates."""
from dataclasses import dataclass, field
import torch
from .structure_utils import Structures


@dataclass
class RolloutBatch:
    X: torch.Tensor
    structures: Structures
    advantages: torch.Tensor
    old_action_log_probs: torch.Tensor | None = None

    def select(self, indices):
        old = self.old_action_log_probs[indices] if self.old_action_log_probs is not None else None
        return RolloutBatch(self.X[indices], self.structures[indices], self.advantages[indices], old)


@dataclass
class GradientResult:
    loss: torch.Tensor
    diagnostics: dict = field(default_factory=dict)


def beta_penalty(policy, config):
    return config.beta_penalty * policy.beta.sum()


class ReinforceEstimator:
    def estimate(self, policy, batch, config):
        objective = (batch.advantages.detach() * policy.log_prob(batch.X, batch.structures)).mean()
        return GradientResult(-objective + beta_penalty(policy, config), {"ppo_kl": 0.0, "ppo_clip_fraction": 0.0})


def clipped_ppo_objective(current, old, advantages, epsilon):
    ratios = (current - old.detach()).exp()
    if not torch.isfinite(ratios).all():
        raise FloatingPointError("Nonfinite conditional PPO ratios")
    surrogate = torch.minimum(ratios * advantages.detach()[:, None],
                              ratios.clamp(1-epsilon, 1+epsilon) * advantages.detach()[:, None])
    return surrogate, ratios


class PPOEstimator:
    """Conditional action-ratio surrogate, NOT exact full-solution importance sampling."""
    def estimate(self, policy, batch, config):
        if batch.old_action_log_probs is None:
            raise ValueError("PPO requires frozen old action log probabilities")
        current = policy.action_log_probs(batch.X, batch.structures)
        old = batch.old_action_log_probs.detach()
        surrogate, ratios = clipped_ppo_objective(current, old, batch.advantages, config.ppo_clip)
        objective = surrogate.mean() if config.ppo_reduction == "mean" else surrogate.sum(1).mean()
        with torch.no_grad():
            log_ratio = current.detach() - old
            diagnostics = {"ppo_kl": (ratios.detach() - 1 - log_ratio).mean().item(),
                           "ppo_clip_fraction": ((ratios.detach()-1).abs() > config.ppo_clip).float().mean().item()}
        return GradientResult(-objective + beta_penalty(policy, config), diagnostics)


def graph_policy_loss(distribution, structures, advantages, config):
    # Permutation mass is constant in phi; conditional graph log_prob suffices.
    log_prob = distribution.graph_prior.log_prob(structures.adjacency, structures.permutation)
    return (-(advantages.detach() * log_prob).mean()
            + config.graph_sparsity_coef * distribution.expected_num_edges()
            - config.graph_entropy_coef * distribution.entropy())
