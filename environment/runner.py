"""Public OLCO training entry point (continuous latent AR)."""
from .continuous_runner import train_continuous,METRICS
from utils.olco_utils import ARCHITECTURES

ARCHITECTURE=ARCHITECTURES['continuous-ar']


def train(config):
    config.validate()
    return train_continuous(config)
