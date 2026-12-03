"""Continuous RL-EDA surrogate and detached estimator diagnostics."""
from dataclasses import dataclass,field
import torch
from .soft_coupling import validate_alpha
from .loss import reduce_per_bit_surrogate


@dataclass
class GradientResult:
    loss: torch.Tensor
    diagnostics: dict = field(default_factory=dict)


JOINT_RATIO_FIELDS = (
    'ratio_mean', 'ratio_max', 'ratio_ess', 'log_ratio_min', 'log_ratio_max', 'estimated_reverse_kl',
)


@torch.no_grad()
def clip_joint_grad_norm(parameters, max_norm):
    """Measure the gradient norm in float64 before applying the configured cap."""
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    norm = torch.linalg.vector_norm(torch.stack([
        torch.linalg.vector_norm(grad,dtype=torch.float64) for grad in gradients
    ]))
    if not torch.isfinite(norm):
        raise FloatingPointError('Nonfinite joint-ratio gradients; reduce the learning rate')
    if max_norm>0:
        scale = (max_norm / (norm + 1e-6)).clamp(max=1.)
        for grad in gradients:
            grad.mul_(scale)
    return norm


class ContinuousJointRatioEstimator:
    """Importance-weighted joint reward and training-context reverse KL."""

    def estimate(self, policy, X, U_train, utility, old_gen, old_train, kl_coef):
        live = policy.log_prob(X,U_train)
        old_gen, old_train = old_gen.detach(), old_train.detach()
        log_ratio = live - old_gen
        delta = live - old_train
        ratio = log_ratio.exp()

        # R*k(delta) is stable near zero with expm1. For negative tails,
        # factor out exp(old_train-old_gen) to avoid 0 * inf.
        near = delta >= -1
        local_delta = delta[near]
        penalty = torch.empty_like(ratio)
        penalty[near] = ratio[near] * (local_delta + torch.expm1(-local_delta))
        tail = delta[~near]
        penalty[~near] = (old_train[~near] - old_gen[~near]).exp() * (1 + (tail-1)*tail.exp())
        kl = penalty.mean()
        reward = (ratio * utility.detach()).mean()
        loss = -reward + kl_coef * kl
        if not torch.isfinite(loss) or not torch.isfinite(log_ratio).all():
            raise FloatingPointError('Nonfinite joint-ratio loss; inspect likelihood ratios and learning rate')
        with torch.no_grad():
            ess = log_ratio.softmax(0).square().sum().reciprocal()
            diagnostics = {
                'ratio_mean': ratio.mean().item(), 'ratio_max': ratio.max().item(),
                'ratio_ess': ess.item(), 'log_ratio_min': log_ratio.min().item(),
                'log_ratio_max': log_ratio.max().item(), 'estimated_reverse_kl': kl.item(),
                'kl': kl.item(), 'kl_penalty': (kl_coef * kl).item(),
            }
        return GradientResult(loss, diagnostics)


class ContinuousRLEDAEstimator:
    """Unclipped generation-denominator ratios and an independently cached KL reference."""
    def estimate(self, policy, X, U_train, weights, old_actions, kl_reference, config, train_orders=None):
        current_all = (policy.action_logits(X,U_train) if train_orders is None
                       else policy.action_logits(X,U_train,orders=train_orders)).log_softmax(-1)
        current = current_all.gather(-1,X.long().unsqueeze(-1)).squeeze(-1)
        loss,info = reduce_per_bit_surrogate(current_all,current-old_actions.detach(),kl_reference,weights,
            kl_coef=config.ppo_kl_coef,entropy_coef=0.,clipping=False,clip_epsilon=0.)
        if not torch.isfinite(info['ratio_max']):
            raise FloatingPointError('Nonfinite RL-EDA bit ratios')
        kl = info['kl'].item()
        return GradientResult(loss,{'kl':kl,'kl_penalty':config.ppo_kl_coef*kl,
                                   'ratio_mean':info['ratio_mean'].item(),'ratio_max':info['ratio_max'].item()})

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
