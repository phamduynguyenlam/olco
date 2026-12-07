"""Sequential PPO over disjoint sets of variable-specific policy factors."""
import json

import torch
from torch import nn

from utils.loss import fresh_prefix_kl, joint_teacher_pg_terms
from utils.optim import clip_joint_grad_norm
from utils.rewards import rank_advantages


GROUPED_PPO_FIELDS = (
    'grouped_updates_per_variable','grouped_prev_ess_min','grouped_prev_ess_mean',
    'grouped_clip_fraction','grouped_kl_mean','grouped_details',
    'ppo_actor_loss','ppo_entropy','ppo_clip_fraction',
)


class GroupedAdam(torch.optim.Adam):
    """Give each variable its own Adam state while retaining packed policy weights."""
    def __init__(self, policy, lr):
        self.packed = tuple(policy.parameters())
        dimension = policy.dimension
        if any(param.ndim==0 or param.shape[0]!=dimension for param in self.packed):
            raise ValueError('Grouped PPO needs a separate parameter slice for every variable')
        # Storage is shared with the model. Only active rows receive gradients,
        # so Adam cannot move a frozen row through residual momentum.
        self.rows = tuple(tuple(nn.Parameter(param[j]) for j in range(dimension)) for param in self.packed)
        super().__init__((row for params in self.rows for row in params),lr=lr)

    def step_group(self, group, grad_clip):
        norm = clip_joint_grad_norm(self.packed,grad_clip)
        active = []
        for packed,rows in zip(self.packed,self.rows,strict=True):
            if packed.grad is not None:
                for index in group:
                    row = rows[index]
                    row.grad = packed.grad[index]
                    active.append(row)
        try:
            self.step()
        finally:
            for row in active:
                row.grad = None
        return norm


def group_ppo_loss(live, old, actions, advantages, previous_log_weight, *, mode, clip, kl_coef, entropy_coef):
    """Compute the group surrogate and detached correction from preceding factors."""
    actions = actions.unsqueeze(-1)
    log_factor_ratio = (live.gather(-1,actions)-old.detach().gather(-1,actions)).squeeze(-1).double()
    log_group_ratio = log_factor_ratio.sum(dim=1)
    if mode=='per-bit':
        ratio = log_factor_ratio.exp()
        terms = joint_teacher_pg_terms(ratio,advantages[:,None],clip).mean(dim=1)
    else:
        ratio = log_group_ratio.exp()
        terms = joint_teacher_pg_terms(ratio,advantages,clip)
    if mode=='corrected':
        terms = terms*previous_log_weight.detach().exp()
    actor = terms.mean()
    kl = fresh_prefix_kl(live if kl_coef else live.detach(),old)
    entropy_logs = live if entropy_coef else live.detach()
    entropy = -(entropy_logs.exp()*entropy_logs.masked_fill(entropy_logs.isneginf(),0.)).sum(-1).mean()
    penalty = kl_coef*kl/live.shape[1] if kl_coef else 0.
    loss = actor+penalty-entropy_coef*entropy
    clipped = ((ratio<1-clip)|(ratio>1+clip)).double().mean() if clip is not None else ratio.new_zeros(())
    return loss, actor, kl, entropy, clipped, log_group_ratio


def train_grouped_ppo(policy, optimizer, X, rewards, latents, old, order, config, group_rng):
    """Visit a random partition once, optimizing each block on the same rollout."""
    groups = torch.randperm(config.n,generator=group_rng).tensor_split(config.ppo_groups)
    advantages = rank_advantages(rewards).double()
    previous = X.new_zeros(len(X),dtype=torch.double)
    clip = config.ppo_clip if config.resolved_surrogate_clipping=='on' else None
    mode = config.group_ppo_mode
    details = []
    for group in groups:
        indices = group.tolist()
        targets = group.to(X.device)
        reference = old[:,targets]
        actions = X[:,targets]
        weight = previous if mode=='corrected' else torch.zeros_like(previous)

        def loss_for_group():
            live = policy.action_logits(X,latents,order=order,targets=targets).log_softmax(-1)
            return group_ppo_loss(live,reference,actions,advantages,weight,mode=mode,clip=clip,
                                  kl_coef=config.ppo_kl_coef,entropy_coef=config.ppo_entropy_coef)

        for _ in range(config.ppo_epochs):
            policy.zero_grad(set_to_none=True)
            loss,*_ = loss_for_group()
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite grouped PPO loss at block {len(details)+1}')
            loss.backward()
            norm = optimizer.step_group(indices,config.grad_clip)

        with torch.no_grad():
            loss,actor,kl,entropy,clipped,final_log_ratio = loss_for_group()
            if not torch.isfinite(loss) or not final_log_ratio.isfinite().all():
                raise FloatingPointError(f'Nonfinite grouped PPO diagnostics at block {len(details)+1}')
            # ESS from normalized log weights, without changing the objective weights.
            ess = weight.softmax(dim=0).square().sum().reciprocal()
            details.append(dict(variables=indices,loss=loss.item(),actor_loss=actor.item(),
                                kl=kl.item(),entropy=entropy.item(),clip_fraction=clipped.item(),
                                previous_ess=ess.item(),previous_log_weight_max=weight.max().item(),
                                group_log_ratio_max=final_log_ratio.max().item()))
            previous = previous+final_log_ratio

    group_count = len(details)
    kl = sum(group['kl'] for group in details)/config.n
    clip_fraction = sum(group['clip_fraction'] for group in details)/group_count
    return group_count*config.ppo_epochs,dict(
        policy_loss=sum(group['loss'] for group in details)/group_count,
        ppo_actor_loss=sum(group['actor_loss'] for group in details)/group_count,
        ppo_entropy=sum(group['entropy']*len(group['variables']) for group in details)/config.n,
        ppo_clip_fraction=clip_fraction,kl=kl,kl_penalty=config.ppo_kl_coef*kl,grad_norm=norm.item(),
        grouped_prev_ess_min=min(group['previous_ess'] for group in details),
        grouped_prev_ess_mean=sum(group['previous_ess'] for group in details)/group_count,
        grouped_clip_fraction=clip_fraction,grouped_kl_mean=sum(group['kl'] for group in details)/group_count,
        grouped_details=json.dumps(details,separators=(',',':'),allow_nan=False))
