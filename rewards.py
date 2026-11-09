"""Detached utilities and a baseline depending exclusively on earlier batches."""
import torch


class RewardProcessor:
    def __init__(self, utility="raw", baseline="ema", decay=0.9):
        self.utility, self.baseline, self.decay = utility, baseline, decay
        self.value = 0.0

    def advantages(self, rewards):
        rewards = rewards.detach()
        if self.utility == "normalized":
            values = (rewards - rewards.mean()) / rewards.std(unbiased=False).clamp_min(1e-8)
        elif self.utility == "rank":
            values = ((rewards[:, None] > rewards[None, :]).float().sum(1) +
                      0.5 * (rewards[:, None] == rewards[None, :]).float().sum(1)) / len(rewards) - 0.5
        else:
            values = rewards
        advantages = values - (self.value if self.baseline == "ema" else 0.0)
        if self.baseline == "ema":
            self.value = self.decay * self.value + (1 - self.decay) * values.mean().item()
        return advantages.detach()
