"""Diffusion trajectory objectives; the score excludes the uniform schedule prior."""
import math

import torch

from .estimators import GradientResult


PATH_RATIO_FIELDS = (
    'log_ratio_mean','log_ratio_std','log_ratio_min','log_ratio_max','ratio_ess',
)
DIFFUSION_FIELDS = (
    'token_entropy','generation_seconds','update_seconds','denoiser_forwards',
    'generation_denoiser_forwards','update_denoiser_forwards',
    'generation_active_steps','training_active_steps',
)


def path_ratio_loss(live_train, old_generation, old_train, utility, kl_coef):
    live = live_train.double()
    log_ratio = live - old_generation.detach().double()
    delta = live - old_train.detach().double()
    ratio = log_ratio.exp()
    kl = (ratio*delta).mean()
    loss = -(ratio*(utility.detach().double()-kl_coef*delta)).mean()
    if not torch.isfinite(loss) or not torch.isfinite(kl):
        raise FloatingPointError('Nonfinite diffusion path-ratio loss')
    with torch.no_grad():
        diagnostics = {
            'kl':kl.item(), 'kl_penalty':(kl_coef*kl).item(),
            'log_ratio_mean':log_ratio.mean().item(), 'log_ratio_std':log_ratio.std(unbiased=False).item(),
            'log_ratio_min':log_ratio.min().item(), 'log_ratio_max':log_ratio.max().item(),
            'ratio_ess':log_ratio.softmax(0).square().sum().reciprocal().item(),
        }
    return GradientResult(loss,diagnostics)


def diffusion_target_weights(rewards, temperature):
    if not math.isfinite(temperature) or temperature<=0 or not torch.isfinite(rewards).all():
        raise ValueError('Weighted diffusion requires finite rewards and positive finite temperature')
    rewards = rewards.detach().double()
    return ((rewards-rewards.max())/temperature).softmax(0)


def weighted_path_loss(live_train, weights):
    loss = -(weights.detach().double()*live_train.double()).sum()
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite diffusion weighted path loss')
    return GradientResult(loss,{'kl':None,'kl_penalty':None})
