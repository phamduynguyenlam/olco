"""Loss updates on frozen-generation prefixes and sampled replay endpoints."""
from contextlib import nullcontext
from time import perf_counter

import torch

from utils.loss import fresh_actor_terms, fresh_prefix_kl, sampled_endpoint_nll
from utils.optim import clip_joint_grad_norm
from utils.rewards import rank_advantages
from utils.update_profile import UpdateProfile
from .improvement_teacher import joint_log_probs


LOSS_FIELDS = ('policy_loss','grad_norm','fresh_policy_loss','ppo_actor_loss','fresh_actor_weighted',
    'ppo_entropy','entropy_bonus','kl','kl_penalty','ppo_clip_fraction','ratio_mean','ratio_max',
    'transfer_nll_before','transfer_nll_after','transfer_loss_weighted',
    'teacher_nll_joint_before','teacher_nll_joint_after','teacher_fresh_prefix_kl_before',
    'teacher_fresh_prefix_kl_after','teacher_train_endpoints','teacher_train_endpoints_unique',
    'teacher_selected_novel_count','teacher_selected_novel_fraction','teacher_selected_score_mean',
    'teacher_resampling_seconds','actor_update_seconds','latent_refreshes','training_latent_l2')


def _step(loss, policy, optimizer, clip, profile=None):
    with profile.stage('loss_finite_check') if profile else nullcontext():
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite policy loss')
    with profile.stage('backward') if profile else nullcontext():
        loss.backward()
    with profile.stage('grad_clip') if profile else nullcontext():
        norm = (clip_joint_grad_norm(policy.parameters(),clip,profile=profile) if profile else
                clip_joint_grad_norm(policy.parameters(),clip))
    with profile.stage('adam') if profile else nullcontext():
        optimizer.step()
    return norm


def train_replay(policy, optimizer, X, rewards, latents, old, config, transfer=None, *, warmup=False,
                 latent_rng=None, replay_latent_rng=None):
    actor_coef = 1. if warmup else config.fresh_ppo_coef
    if config.reward=='rank':
        advantages = rank_advantages(rewards)
    elif len(rewards)>1:
        fitness = rewards.detach().double()
        advantages = (fitness-fitness.mean())*(len(fitness)/((len(fitness)-1)*config.utility_scale))
    else:
        advantages = torch.zeros_like(rewards)

    train_latents = latents
    refreshes = 0
    profile = None

    def losses():
        with profile.stage('fresh_forward') if profile else nullcontext():
            live = policy.action_logits(X,train_latents).log_softmax(-1)
            actor,entropy,ratio,clip_fraction = fresh_actor_terms(live,old,X,advantages,
                config.ppo_clip if config.surrogate_clipping=='on' else None,config.ppo_entropy_coef)
            kl = fresh_prefix_kl(live,old,sum_variables=False)
            fresh = actor_coef*actor+config.ppo_kl_coef*kl
            if config.ppo_entropy_coef:
                fresh = fresh-config.ppo_entropy_coef*entropy
        with profile.stage('replay_forward') if profile and transfer is not None else nullcontext():
            nll = transfer.loss(policy) if transfer is not None else None
        return fresh,actor,entropy,kl,ratio,clip_fraction,nll

    if not (actor_coef or config.ppo_kl_coef or config.ppo_entropy_coef or transfer is not None):
        return 0,dict(policy_loss=0.,grad_norm=0.)
    started = perf_counter()
    if config.profile_updates:
        profile = UpdateProfile(X.device)
    try:
        for epoch in range(config.ppo_epochs):
            if config.cross_training=='prior' and epoch%config.latent_refresh_every==0:
                if latent_rng is None:
                    raise ValueError('Prior cross-training needs an independent latent RNG')
                train_latents = torch.randn(latents.shape,generator=latent_rng,dtype=latents.dtype).to(latents.device)
                if transfer is not None:
                    transfer.anchor_latents = train_latents[transfer.anchor_rows].detach()
                refreshes += 1
            if transfer is not None and config.replay_latent_sampling=='uniform-batch':
                if replay_latent_rng is None:
                    raise ValueError('Uniform batch replay latents need an independent RNG')
                indices = torch.randint(len(train_latents),(transfer.columns.numel(),),generator=replay_latent_rng)
                transfer.endpoint_latents = train_latents[indices.to(train_latents.device)].detach()
            optimizer.zero_grad(set_to_none=True)
            fresh,_,_,_,_,_,nll = losses()
            loss = fresh if nll is None else fresh+config.replay_coef*nll
            norm = _step(loss,policy,optimizer,config.grad_clip,profile)
            if profile:
                profile.steps += 1
    finally:
        profile_metrics = profile.finish() if profile else {}
    with torch.no_grad():
        fresh,actor,entropy,kl,ratio,clip_fraction,nll = losses()
        weighted = 0. if nll is None else config.replay_coef*nll.item()
        metrics = dict(policy_loss=fresh.item()+weighted,fresh_policy_loss=fresh.item(),
            ppo_actor_loss=actor.item(),fresh_actor_weighted=actor_coef*actor.item(),
            ppo_entropy=entropy.item(),entropy_bonus=config.ppo_entropy_coef*entropy.item(),
            kl=kl.item(),kl_penalty=config.ppo_kl_coef*kl.item(),
            grad_norm=norm.item(),ratio_mean=ratio.mean().item(),ratio_max=ratio.max().item(),
            ppo_clip_fraction=clip_fraction.item(),actor_update_seconds=perf_counter()-started)
        if config.cross_training=='prior':
            metrics.update(latent_refreshes=refreshes,
                           training_latent_l2=(train_latents-latents).norm(dim=-1).mean().item())
        if nll is not None:
            metrics.update(transfer_nll_before=transfer.old_nll,transfer_nll_after=nll.item(),
                           transfer_loss_weighted=weighted)
    return config.ppo_epochs,{**metrics,**profile_metrics}


def train_teacher(policy, optimizer, panel, X, latents, old, config, endpoint_rng, diagnostic_rng):
    def chunks(endpoints):
        for xs in endpoints.split(config.likelihood_chunk_size):
            yield sampled_endpoint_nll(joint_log_probs(policy,xs),endpoint_count=len(endpoints))

    def kl():
        return fresh_prefix_kl(policy.action_logits(X,latents).log_softmax(-1),old)

    diagnostic = panel.sample_indices(min(2,config.transfer_samples),diagnostic_rng)
    fixed = panel.pool[diagnostic.flatten().to(panel.pool.device)]
    with torch.no_grad():
        before,kl_before = sum(chunks(fixed)).item(),kl().item()
    used = torch.zeros(len(panel.pool),dtype=torch.bool)
    draws = novel = 0
    score_sum = resampling = 0.
    started = perf_counter()
    for _ in range(config.ppo_epochs):
        draw_started = perf_counter()
        indices = panel.sample_indices(config.transfer_samples,endpoint_rng)
        used[indices] = True
        draws += indices.numel()
        novel += panel.novel[indices].sum().item()
        score_sum += panel.scores.gather(1,indices).sum().item()
        endpoints = panel.pool[indices.flatten().to(panel.pool.device)]
        resampling += perf_counter()-draw_started
        optimizer.zero_grad(set_to_none=True)
        for loss in chunks(endpoints):
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite teacher NLL')
            loss.backward()
        if config.ppo_kl_coef:
            (config.ppo_kl_coef*kl()).backward()
        norm = clip_joint_grad_norm(policy.parameters(),config.grad_clip)
        optimizer.step()
    with torch.no_grad():
        after,kl_after = sum(chunks(fixed)).item(),kl().item()
        unique = len(panel.pool[used.to(panel.pool.device)].unique(dim=0))
    penalty = config.ppo_kl_coef*kl_after
    return config.ppo_epochs,dict(policy_loss=after+penalty,grad_norm=norm.item(),kl=kl_after,
        kl_penalty=penalty,teacher_nll_joint_before=before,teacher_nll_joint_after=after,
        teacher_fresh_prefix_kl_before=kl_before,teacher_fresh_prefix_kl_after=kl_after,
        teacher_train_endpoints=draws,teacher_train_endpoints_unique=unique,
        teacher_selected_novel_count=novel,teacher_selected_novel_fraction=novel/draws,
        teacher_selected_score_mean=score_sum/draws,teacher_resampling_seconds=resampling,
        actor_update_seconds=perf_counter()-started-resampling)
