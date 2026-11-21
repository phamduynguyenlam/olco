"""Continuous RL-EDA surrogate and detached estimator diagnostics."""
from dataclasses import dataclass,field
import torch
from .soft_coupling import validate_alpha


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

    @torch.no_grad()
    def cache_soft_reference(self, policy, X, bank):
        return torch.stack([policy.action_logits(X,u.expand(len(X),-1)).log_softmax(-1)
                            for u in bank],dim=1).detach()

    def estimate_soft(self, policy, X, bank, alpha, weights, old_actions, reference, config, backward=False):
        """Backward/free each column chunk before the next, never step the optimizer."""
        B,n=X.shape
        M=len(bank)
        validate_alpha(alpha,(B,M))
        if config.soft_coupling_chunk_size<1:
            raise ValueError('soft-coupling-chunk-size must be positive')
        alpha,weights,old_actions,reference=(t.detach() for t in (alpha,weights,old_actions,reference))
        total=kl_total=policy_total=0.
        for start in range(0,M,config.soft_coupling_chunk_size):
            terms=[]
            for m in range(start,min(start+config.soft_coupling_chunk_size,M)):
                active=alpha[:,m]>0
                if not active.any():
                    continue
                x=X[active]
                logs=policy.action_logits(x,bank[m].expand(len(x),-1)).log_softmax(-1)
                observed=logs.gather(-1,x.long().unsqueeze(-1)).squeeze(-1)
                ratio=(observed-old_actions[active]).exp()
                ref=reference[active,m] if reference.ndim==4 else reference[active]
                kl=(ref.exp()*(ref-logs)).sum(-1)
                mass=alpha[active,m,None]
                actor=-(mass*weights[active,None]*ratio).sum()/(B*n)
                divergence=(mass*kl).sum()/(B*n)
                contribution=actor+config.ppo_kl_coef*divergence
                if not torch.isfinite(contribution) or not torch.isfinite(ratio).all():
                    raise FloatingPointError('Nonfinite active soft RL-EDA contribution')
                terms.append(contribution)
                policy_total+=actor.detach().item()
                kl_total+=divergence.detach().item()
            if terms:
                chunk=sum(terms)
                total+=chunk.detach().item()
                if backward:
                    chunk.backward()
                del chunk,terms
        return GradientResult(torch.tensor(total,device=X.device),
            {'kl':kl_total,'kl_penalty':config.ppo_kl_coef*kl_total,'policy_term':policy_total})
