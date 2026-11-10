"""Construct configured strategies without changing their learning rules."""
from .OLCO import OLCO


class FactoryStrategyEA:
    def createStrategyEA(self, typeStrategy, config, alphabet_size, device):
        if typeStrategy != "OLCO":
            raise ValueError(f"Unknown strategy: {typeStrategy}")
        return OLCO(config, alphabet_size, device)
