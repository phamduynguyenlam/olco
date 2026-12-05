"""Public OLCO training entry point."""
from .continuous_runner import train_continuous,METRICS
from utils.olco_utils import ARCHITECTURES

ARCHITECTURE=ARCHITECTURES['continuous-ar']


def train(config):
    config.validate()
    if config.policy_arch=='masked-diffusion':
        from legacy.diffusion.runner import train_diffusion
        return train_diffusion(config)
    return train_continuous(config)
