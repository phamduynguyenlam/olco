"""QACT second phase: sampled-endpoint NLL, post-PPO prefix KL and the structural penalty."""
from time import perf_counter

import torch

from conditional_transfer.improvement_teacher import joint_log_probs
from conditional_transfer.trainer import _step
from utils.loss import fresh_prefix_kl, sampled_endpoint_nll
from .structure import VERTICES, difference_summary, structural_loss


class PrefixKL:
    """Mean conditional forward KL(q_s || q_theta) on a fixed batch of q_s prefixes."""

    def __init__(self, reference, prefixes):
        self.prefixes = prefixes
        self.latent = next(reference.parameters()).new_empty(len(prefixes),0)
        with torch.no_grad():
            self.reference = reference.action_logits(prefixes,self.latent).log_softmax(-1).detach()

    def __call__(self, policy):
        live = policy.action_logits(self.prefixes,self.latent).log_softmax(-1)
        return fresh_prefix_kl(live,self.reference,sum_variables=False)


def _structural_backward(policy, bank, indices, coef, chunk_size, count):
    """Accumulate coef * mean_c D_c^2 gradients cube-chunk by cube-chunk."""
    cubes_per_chunk = max(1,chunk_size//VERTICES)
    total = indices.new_zeros((),dtype=torch.float64)
    differences = []
    for part in indices.split(cubes_per_chunk):
        diff = bank.mixed_differences(policy,part,chunk_size)
        partial = diff.square().sum()/count
        if not torch.isfinite(partial):
            raise FloatingPointError('Nonfinite quadratic structural loss')
        (coef*partial).backward()
        total = total+partial.detach()
        differences.append(diff.detach())
    return total,torch.cat(differences)


def train_qact_nll(policy, optimizer, panel, config, endpoint_rng, *, prefix_kl=None, bank=None, subset_rng=None):
    """Phase II from post-PPO weights. With no KL and no bank this is the sequential-ct-nll update."""
    structural = bank is not None and config.quadratic_coef>0
    if structural and subset_rng is None:
        raise ValueError('Structural updates need an independent subset RNG')
    draws = active = 0
    before = 0.
    train_seconds = 0.
    for epoch in range(config.nll_epochs):
        indices = panel.sample_indices(config.transfer_samples,endpoint_rng)
        endpoints = panel.pool[indices.flatten().to(panel.pool.device)]
        optimizer.zero_grad(set_to_none=True)
        loss = sampled_endpoint_nll(joint_log_probs(policy,endpoints),dimension=endpoints.shape[1])
        if epoch==0:
            before = loss.item()
        loss = config.replay_coef*loss
        if prefix_kl is not None:
            loss = loss+config.ppo_kl_coef*prefix_kl(policy)
        if structural and epoch%config.quadratic_every==0:
            started = perf_counter()
            cubes = torch.randperm(len(bank),generator=subset_rng)[:config.quadratic_cubes_per_step]
            _structural_backward(policy,bank,cubes,config.quadratic_coef,config.likelihood_chunk_size,len(cubes))
            train_seconds += perf_counter()-started
            active += 1
        norm = _step(loss,policy,optimizer,config.grad_clip)
        draws += indices.numel()
    with torch.no_grad():
        after = sampled_endpoint_nll(joint_log_probs(policy,endpoints),dimension=endpoints.shape[1]).item()
        kl_after = prefix_kl(policy).item() if prefix_kl is not None else None
    metrics = dict(transfer_nll_before=before,transfer_nll_after=after,
        transfer_loss_weighted=config.replay_coef*after,teacher_train_endpoints=draws,
        grad_norm=norm.item(),sequential_nll_kl_after=kl_after,
        policy_loss=config.replay_coef*after+(config.ppo_kl_coef*kl_after if kl_after is not None else 0.),
        quadratic_active_steps=active,quadratic_training_seconds=train_seconds,
        quadratic_extra_likelihood_evaluations=active*config.quadratic_cubes_per_step*VERTICES)
    if structural:
        with torch.no_grad():
            everything = torch.arange(len(bank))
            differences = bank.mixed_differences(policy,everything,config.likelihood_chunk_size)
        loss_after = structural_loss(differences).item()
        metrics.update(quadratic_loss=loss_after,quadratic_loss_weighted=config.quadratic_coef*loss_after,
                       **difference_summary(differences,'quadratic_mixed_diff'))
        metrics['policy_loss'] += config.quadratic_coef*loss_after
        metrics['quadratic_extra_likelihood_evaluations'] += len(bank)*VERTICES
    return config.nll_epochs,metrics
