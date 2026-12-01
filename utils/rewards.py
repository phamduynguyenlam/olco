"""Detached utilities and a baseline depending exclusively on earlier batches."""
import torch
import math


HISTORICAL_UTILITY_FIELDS = (
    'utility_history_count', 'utility_baseline', 'utility_scale', 'utility_mean', 'utility_std',
)


class HistoricalFitness:
    """Running raw fitness moments with current-population statistics held out."""

    def __init__(self):
        self.count = 0
        self.mean = 0.
        self.m2 = 0.

    def utility(self, rewards, *, fixed_scale=None):
        values = rewards.detach().double()
        scale = fixed_scale if fixed_scale is not None else (
            max(1., math.sqrt(self.m2 / self.count)) if self.count else 1.)
        utility = (values - self.mean) / scale
        return utility, {
            'utility_history_count': self.count,
            'utility_baseline': self.mean,
            'utility_scale': scale,
            'utility_mean': utility.mean().item(),
            'utility_std': utility.std(unbiased=False).item(),
        }

    def observe(self, rewards):
        values = rewards.detach().double()
        var, mean = torch.var_mean(values, unbiased=False)
        size = values.numel()
        total = self.count + size
        delta = mean.item() - self.mean
        self.m2 += var.item() * size + delta**2 * self.count * size / total
        self.mean += delta * size / total
        self.count = total

    def state_dict(self):
        return {'count': self.count, 'mean': self.mean, 'm2': self.m2}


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
