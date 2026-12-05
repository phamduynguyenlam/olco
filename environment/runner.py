"""Public OLCO training entry point."""
from .continuous_runner import train_continuous


def train(config):
    return train_continuous(config.validate())
