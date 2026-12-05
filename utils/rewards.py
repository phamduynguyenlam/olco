"""Signed rank advantages used by fresh PPO."""
import torch


def rank_advantages(rewards):
    rewards = rewards.detach()
    # Match RL-EDA's ascending sort and linspace(-1, 1), including singleton and ties.
    order = rewards.sort().indices
    dtype = rewards.dtype if rewards.is_floating_point() else torch.float32
    weights = torch.linspace(-1, 1, len(rewards), device=rewards.device, dtype=dtype)
    return torch.empty_like(weights).scatter_(0, order, weights)
