"""Observations only: no sampling, optimizer mutation, or objective evaluations."""
import torch

from .teacher import calibrate_transfer


GRAD_KEYS = ('actor_norm', 'aux_norm', 'cosine', 'weighted_ratio', 'seconds')
DIAGNOSTIC_FIELDS = (
    'diagnostic_fitness_std', 'diagnostic_fitness_unique', 'diagnostic_tied_pair_fraction',
    'diagnostic_all_fitness_equal', 'diagnostic_tied_advantage_range',
    'diagnostic_joint_log_ratio_mean', 'diagnostic_joint_log_ratio_std',
    'diagnostic_joint_log_ratio_min', 'diagnostic_joint_log_ratio_max',
    'diagnostic_conditional_kl_p95', 'diagnostic_conditional_kl_max',
    'diagnostic_generation_joint_logp', 'diagnostic_live_joint_logp',
    'diagnostic_transfer_loss_increased', 'diagnostic_endpoint_unique',
    'diagnostic_endpoint_hamming',
    *(f'diagnostic_grad_{stage}_{key}' for stage in ('before','after') for key in GRAD_KEYS),
)


@torch.no_grad()
def population_diagnostics(rewards, advantages=None):
    same = rewards[:,None] == rewards[None,:]
    pairs = len(rewards)*(len(rewards)-1)
    spread = 0.
    if advantages is not None:
        spread = (advantages[:,None]-advantages[None,:]).abs().masked_fill(~same,0.).max().item()
    return dict(diagnostic_fitness_std=rewards.double().std(unbiased=False).item(),
        diagnostic_fitness_unique=rewards.unique().numel(),
        diagnostic_tied_pair_fraction=(same.sum().item()-len(rewards))/pairs if pairs else 0.,
        diagnostic_all_fitness_equal=bool(same.all()),diagnostic_tied_advantage_range=spread)


def gradient_diagnostics(actor, auxiliary, policy, coefficient, stage):
    # Reuse the read-only gradient measurement; discard its proposed coefficient.
    result = calibrate_transfer(actor,auxiliary,policy.parameters(),coefficient,1.)
    actor_norm,aux_norm = result['transfer_actor_grad_norm'],result['transfer_grad_norm']
    values = (actor_norm,aux_norm,result['transfer_grad_cosine'],
              coefficient*aux_norm/actor_norm if actor_norm else None,result['transfer_balance_seconds'])
    return {f'diagnostic_grad_{stage}_{key}':value for key,value in zip(GRAD_KEYS,values,strict=True)}


@torch.no_grad()
def probability_diagnostics(policy, X, latents, old):
    live = policy.action_logits(X,latents).log_softmax(-1)
    selected = X.long().unsqueeze(-1)
    old_joint = old.gather(-1,selected).squeeze(-1).sum(-1,dtype=torch.double)
    live_joint = live.gather(-1,selected).squeeze(-1).sum(-1,dtype=torch.double)
    ratio = live_joint-old_joint
    kl = (old.exp()*(old-live).masked_fill(old.isneginf(),0.)).sum(-1).double()
    return dict(diagnostic_joint_log_ratio_mean=ratio.mean().item(),
        diagnostic_joint_log_ratio_std=ratio.std(unbiased=False).item(),
        diagnostic_joint_log_ratio_min=ratio.min().item(),diagnostic_joint_log_ratio_max=ratio.max().item(),
        diagnostic_conditional_kl_p95=kl.flatten().quantile(.95).item(),
        diagnostic_conditional_kl_max=kl.max().item(),
        diagnostic_generation_joint_logp=old_joint.mean().item(),diagnostic_live_joint_logp=live_joint.mean().item())


@torch.no_grad()
def endpoint_diagnostics(transfer):
    if transfer is None:
        return dict(diagnostic_endpoint_unique=0,diagnostic_endpoint_hamming=None)
    endpoints = transfer.solutions[transfer.columns.flatten()].unique(dim=0)
    count = len(endpoints)
    hamming = None
    if count>1:
        distances = torch.cdist(endpoints.double(),endpoints.double(),p=0)/endpoints.shape[-1]
        hamming = distances.sum().item()/(count*(count-1))
    return dict(diagnostic_endpoint_unique=count,diagnostic_endpoint_hamming=hamming)
