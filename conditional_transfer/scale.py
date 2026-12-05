"""Recent attempted-fitness dispersion for relative transfer."""
from collections import deque
import math

import torch


class RecentFitnessScale:
    def __init__(self, config):
        self.mode = config.transfer_scale_mode
        self.window = config.transfer_scale_window
        self.eps = config.transfer_scale_eps
        self.fallback = config.transfer_scale_fallback
        self.fixed = config.transfer_scale
        self.values = deque(maxlen=self.window)
        self.last_valid_scale = None

    def observe(self, rewards):
        rewards = rewards.detach().double().cpu()
        if not torch.isfinite(rewards).all():
            raise ValueError('Relative transfer requires finite observed fitness')
        self.values.extend(rewards.tolist())
        if self.mode=='fixed':
            return self.fixed,'fixed'
        std = torch.tensor(list(self.values),dtype=torch.double).std(unbiased=False).item()
        if math.isfinite(std) and std>self.eps:
            self.last_valid_scale = std
            return std,'recent-std'
        if self.last_valid_scale is not None:
            return self.last_valid_scale,'last-valid'
        return self.fallback,'fallback'

    def state_dict(self):
        return {**vars(self),'values':list(self.values)}

    def load_state_dict(self, state):
        values, scale = state['values'],state['last_valid_scale']
        if any(state[key]!=getattr(self,key) for key in ('mode','window','eps','fallback','fixed')):
            raise ValueError('Relative fitness scale checkpoint configuration differs')
        if len(values)>self.window or not all(map(math.isfinite,values)):
            raise ValueError('Invalid relative fitness scale history')
        if scale is not None and (not math.isfinite(scale) or scale<=self.eps):
            raise ValueError('Invalid last valid fitness scale')
        self.values = deque(values,maxlen=self.window)
        self.last_valid_scale = scale
