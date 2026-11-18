"""Joint REINFORCE, conditional per-decision PPO, and separate graph score updates."""
from dataclasses import dataclass, field
import torch
from .structure_utils import Structures


@dataclass
class RolloutBatch:
    X: torch.Tensor
    structures: Structures
    advantages: torch.Tensor
    old_action_log_probs: torch.Tensor | None = None  # Ratio denominator, aligned to training variable order.
    old_distribution_log_probs: torch.Tensor | None = None  # Full KL reference, aligned to training variable order.

    def select(self, indices):
        old = self.old_action_log_probs[indices] if self.old_action_log_probs is not None else None
        distributions = self.old_distribution_log_probs[indices] if self.old_distribution_log_probs is not None else None
        return RolloutBatch(self.X[indices], self.structures[indices], self.advantages[indices], old, distributions)


@dataclass
class GradientResult:
    loss: torch.Tensor
    diagnostics: dict = field(default_factory=dict)


def beta_penalty(policy, config):
    """Compatibility name; the policy selects beta or gamma regularization."""
    return policy.gate_regularization(config)


class ReinforceEstimator:
    def estimate(self, policy, batch, config):
        objective = (batch.advantages.detach() * policy.log_prob(batch.X, batch.structures)).mean()
        return GradientResult(-objective + beta_penalty(policy, config), {"ppo_kl": 0.0, "ppo_clip_fraction": 0.0})


class ContinuousRLEDAEstimator:
    """Unclipped generation-denominator ratios and an independently cached KL reference."""
    def estimate(self, policy, X, U_train, weights, old_actions, kl_reference, config):
        current_all = policy.action_logits(X,U_train).log_softmax(-1)
        current = current_all.gather(-1,X.long().unsqueeze(-1)).squeeze(-1)
        ratio = (current-old_actions.detach()).exp()
        if not torch.isfinite(ratio).all():
            raise FloatingPointError('Nonfinite RL-EDA bit ratios')
        kl = (kl_reference.detach().exp()*(kl_reference.detach()-current_all)).sum(-1).mean()
        loss = -(weights.detach()[:,None]*ratio).mean()+config.ppo_kl_coef*kl
        return GradientResult(loss,{'kl':kl.item(), 'kl_penalty':config.ppo_kl_coef*kl.item()})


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
        if config.ppo_kl_coef and batch.old_distribution_log_probs is None:
            raise ValueError("KL regularization requires frozen full old categorical log probabilities")
        current_all = policy.action_logits(batch.X, batch.structures).log_softmax(-1)
        targets = batch.X.gather(1, batch.structures.permutation).long()
        current = current_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        exact_kl = current.new_zeros(())
        if batch.old_distribution_log_probs is not None:
            old_all = batch.old_distribution_log_probs.detach()
            if old_all.shape != current_all.shape:
                raise ValueError("Old and current categorical distributions must have matching [B,n,D] shapes")
            # Sum over the entire action alphabet, then average over B*n contexts.
            exact_kl = (old_all.exp() * (old_all - current_all)).sum(-1).mean()
        kl_penalty = config.ppo_kl_coef * exact_kl
        old = batch.old_action_log_probs.detach()
        surrogate, ratios = clipped_ppo_objective(current, old, batch.advantages, config.ppo_clip)
        objective = surrogate.mean() if config.ppo_reduction == "mean" else surrogate.sum(1).mean()
        with torch.no_grad():
            log_ratio = current.detach() - old
            diagnostics = {"ppo_kl": (ratios.detach() - 1 - log_ratio).mean().item(),
                           "ppo_clip_fraction": ((ratios.detach()-1).abs() > config.ppo_clip).float().mean().item(),
                           "ppo_exact_kl": exact_kl.item(), "ppo_kl_penalty": kl_penalty.item()}
        return GradientResult(-objective + beta_penalty(policy, config) + kl_penalty, diagnostics)


def graph_policy_loss(distribution, structures, advantages, config):
    # Permutation mass is constant in phi; conditional graph log_prob suffices.
    log_prob = distribution.graph_prior.log_prob(structures.adjacency, structures.permutation)
    return (-(advantages.detach() * log_prob).mean()
            + config.graph_sparsity_coef * distribution.expected_num_edges()
            - config.graph_entropy_coef * distribution.entropy())
