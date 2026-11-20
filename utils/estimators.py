"""Continuous RL-EDA surrogate and detached estimator diagnostics."""
from dataclasses import dataclass,field
import torch


@dataclass
class GradientResult:
    loss: torch.Tensor
    diagnostics: dict = field(default_factory=dict)


class ContinuousRLEDAEstimator:
    """Unclipped generation-denominator ratios and an independently cached KL reference."""
    def estimate(self, policy, X, U_train, weights, old_actions, kl_reference, config, train_orders=None):
        current_all = (policy.action_logits(X,U_train) if train_orders is None
                       else policy.action_logits(X,U_train,orders=train_orders)).log_softmax(-1)
        current = current_all.gather(-1,X.long().unsqueeze(-1)).squeeze(-1)
        ratio = (current-old_actions.detach()).exp()
        if not torch.isfinite(ratio).all():
            raise FloatingPointError('Nonfinite RL-EDA bit ratios')
        kl = (kl_reference.detach().exp()*(kl_reference.detach()-current_all)).sum(-1).mean()
        loss = -(weights.detach()[:,None]*ratio).mean()+config.ppo_kl_coef*kl
        return GradientResult(loss,{'kl':kl.item(), 'kl_penalty':config.ppo_kl_coef*kl.item()})
