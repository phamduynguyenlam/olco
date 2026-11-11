"""Detached utilities and a baseline depending exclusively on earlier batches."""
import torch


class RewardProcessor:
    def __init__(self, utility="raw", baseline="ema", decay=0.9, reward="raw"):
        if reward not in ("raw", "rank"):
            raise ValueError("reward must be raw or rank")
        self.reward = reward
        self.utility, self.baseline, self.decay = utility, ("none" if reward == "rank" else baseline), decay
        self.value = 0.0

    def advantages(self, rewards):
        rewards = rewards.detach()
        if self.reward == "rank":
            # Match RL-EDA: ascending torch.sort, linspace(-1,1,B), then
            # restore sample order so weights remain aligned with contexts.
            # Ties follow sort order; B=1 has weight -1, as in np.linspace.
            order = rewards.sort().indices
            dtype = rewards.dtype if rewards.is_floating_point() else torch.float32
            weights = torch.linspace(-1, 1, len(rewards), device=rewards.device, dtype=dtype)
            return torch.empty_like(weights).scatter_(0, order, weights)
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
