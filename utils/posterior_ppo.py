"""Frozen-context posterior resampling and clipped categorical PPO."""
import math

import torch

from .estimators import clip_joint_grad_norm
from .loss import per_bit_surrogate_loss
from .rewards import RewardProcessor


POSTERIOR_PPO_FIELDS = (
    'posterior_mh_acceptance','posterior_refreshes','posterior_proposals',
    'ppo_clip_fraction','ppo_entropy','ppo_actor_loss','advantage_mean','advantage_std',
)


def mix_categorical_logits(logits, epsilon):
    """Return logits for (1-epsilon) * softmax(logits) + epsilon / K."""
    if not epsilon:
        return logits
    uniform_log_mass = logits.new_tensor(math.log(epsilon / logits.shape[-1]))
    return torch.logaddexp(logits.log_softmax(-1)+math.log1p(-epsilon),uniform_log_mass)


def leave_one_out_advantage(rewards, scale):
    rewards = rewards.detach().double()
    size = rewards.numel()
    if size==1:
        return torch.zeros_like(rewards)
    return (rewards-rewards.mean()) * (size / ((size-1)*scale))


def categorical_ppo(live, old, endpoint, advantage, clip, kl_coef, entropy_coef, *, return_actor=False):
    """Average the clipped surrogate, forward KL and entropy over positions."""
    loss,info,*actor = per_bit_surrogate_loss(live,old,old,endpoint,advantage,ratio_reference='training',
        kl_reference='training',kl_coef=kl_coef,entropy_coef=entropy_coef,clipping=True,clip_epsilon=clip,
        return_actor=return_actor)
    return loss,{key:value for key,value in info.items() if key not in ('ratio_mean','ratio_max')},*actor


def propose_pcn(context, generator, beta):
    noise = torch.randn(context.shape,generator=generator,device=generator.device,dtype=context.dtype)
    return math.sqrt(1-beta**2)*context + beta*noise.to(context.device)


def propose_reveals(context, generator, steps, block_size):
    batch, dimension = context.shape
    width = min(dimension,block_size)
    columns = torch.multinomial(torch.ones(batch,dimension,device=generator.device),
                                width,replacement=False,generator=generator)
    draws = torch.randint(1,steps+1,(batch,width),device=generator.device,generator=generator)
    return context.scatter(1,columns.to(context.device),draws.to(context.device))


class PosteriorChain:
    """A row-wise MH chain initialized from the actual generation context.

    Proposals are reversible under the context prior. Acceptance therefore
    depends only on the frozen endpoint likelihood ratio.
    """

    def __init__(self, endpoint, context, old_logs, score, propose, generator):
        self.actions = endpoint.long().unsqueeze(-1)
        self.context = context.detach()
        self.old_logs = old_logs.detach()
        self.logp = self._observed_log_prob(self.old_logs)
        self.score = score
        self.propose = propose
        self.generator = generator

    def _observed_log_prob(self, logs):
        return logs.gather(-1,self.actions).squeeze(-1).sum(-1,dtype=torch.double)

    @torch.no_grad()
    def advance(self, steps):
        accepted = torch.zeros((),device=self.context.device,dtype=torch.long)
        for _ in range(steps):
            proposal = self.propose(self.context,self.generator)
            proposed_logs = self.score(proposal)
            proposed_logp = self._observed_log_prob(proposed_logs)
            log_u = torch.rand(self.logp.shape,device=self.generator.device,
                               dtype=torch.double,generator=self.generator).to(self.logp.device).log()
            accept = log_u < (proposed_logp-self.logp).clamp(max=0.)
            self.context = torch.where(accept[:,None],proposal,self.context)
            self.old_logs = torch.where(accept[:,None,None],proposed_logs,self.old_logs)
            self.logp = torch.where(accept,proposed_logp,self.logp)
            accepted += accept.sum()
        return accepted


def train_posterior_ppo(policy, optimizer, endpoint, rewards, chain, live_score, config,
                        auxiliary_loss_fn=None, *, advance_posterior=True, old_generation_log_probs=None,
                        auxiliary_controller=None, fresh_coef=1.):
    """Run one population with persistent MH state and frozen rewards."""
    if auxiliary_loss_fn is not None and auxiliary_controller is not None:
        raise ValueError('Choose one PPO auxiliary mechanism')
    if fresh_coef==0:
        if auxiliary_loss_fn is None and auxiliary_controller is None:
            raise ValueError('Disabling fresh PPO requires an auxiliary loss')
        if auxiliary_controller is not None and config.transfer_weight!='fixed':
            raise ValueError('Disabling fresh PPO requires a fixed auxiliary coefficient')
        advantage = None
    elif config.resolved_reward=='rank':
        advantage = RewardProcessor(reward='rank').advantages(rewards)
    else:
        advantage = leave_one_out_advantage(rewards,config.utility_scale)

    def fresh_loss(*, return_actor=False):
        live = live_score(chain.context)
        if old_generation_log_probs is None:
            return categorical_ppo(live,chain.old_logs,endpoint,advantage,
                                   config.ppo_clip,config.ppo_kl_coef,config.ppo_entropy_coef,
                                   return_actor=return_actor)
        return per_bit_surrogate_loss(live,chain.old_logs,old_generation_log_probs,endpoint,advantage,
            ratio_reference=config.resolved_ratio_reference,kl_reference=config.resolved_kl_reference,
            kl_coef=config.ppo_kl_coef,entropy_coef=config.ppo_entropy_coef,
            clipping=config.resolved_surrogate_clipping=='on',clip_epsilon=config.ppo_clip,
            return_actor=return_actor)

    accepted = refreshes = 0
    for epoch in range(config.ppo_epochs):
        if epoch%config.posterior_refresh_every==0:
            if advance_posterior:
                accepted += chain.advance(config.posterior_mh_steps)
                refreshes += 1
            if auxiliary_controller is not None:
                auxiliary_controller.refresh_context(chain.context)
        optimizer.zero_grad(set_to_none=True)
        if advantage is None:
            loss = (auxiliary_loss_fn(epoch) if auxiliary_controller is None
                    else auxiliary_controller.coefficient*auxiliary_controller.loss(policy))
        else:
            needs_balance = auxiliary_controller is not None and epoch==0 and config.transfer_weight=='grad'
            loss,_,*actor = fresh_loss(return_actor=needs_balance)
            if fresh_coef!=1:
                loss = fresh_coef*loss
            if auxiliary_loss_fn is not None:
                loss = loss+auxiliary_loss_fn(epoch)
            elif auxiliary_controller is not None:
                transfer = auxiliary_controller.loss(policy)
                if needs_balance:
                    auxiliary_controller.balance(actor[0],transfer,policy)
                loss = loss+auxiliary_controller.coefficient*transfer
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite posterior PPO loss')
        loss.backward()
        norm = clip_joint_grad_norm(policy.parameters(),config.grad_clip)
        optimizer.step()
    fresh_metrics = {}
    if advantage is not None:
        with torch.no_grad():
            loss,diagnostics = fresh_loss()
        fresh_metrics = {'policy_loss':loss.item(),**{key:value.item() for key,value in diagnostics.items()},
                         'advantage_mean':advantage.mean().item(),
                         'advantage_std':advantage.std(unbiased=False).item()}
    proposals = refreshes*config.posterior_mh_steps*len(endpoint)
    return {
        'policy_loss':0., **fresh_metrics, 'grad_norm':norm.item(),
        'posterior_mh_acceptance':accepted.item()/proposals if proposals else None,
        'posterior_proposals':proposals,
        'posterior_refreshes':refreshes,
    }
