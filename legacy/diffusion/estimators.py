"""Fitness-weighted conditional trajectory fitting and diffusion diagnostics."""
import math

import torch

from legacy.latent.estimators import GradientResult


DIFFUSION_FIELDS = (
    'token_entropy','generation_seconds','update_seconds','denoiser_forwards',
    'generation_denoiser_forwards','update_denoiser_forwards',
    'generation_active_steps','training_active_steps',
)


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
