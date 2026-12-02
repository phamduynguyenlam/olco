"""Construct the continuous OLCO strategy."""
from .ContinuousOLCO import ContinuousOLCO


class FactoryStrategyEA:
    def createStrategyEA(self,typeStrategy,config,alphabet_size,device):
        if typeStrategy!='OLCO':
            raise ValueError(f'Unknown strategy: {typeStrategy}')
        if config.uses_residual_additive:
            from .ResidualAdditive import ResidualAdditive
            return ResidualAdditive(config,alphabet_size,device)
        if config.policy_arch=='masked-diffusion':
            from .DiffusionOLCO import DiffusionOLCO
            return DiffusionOLCO(config,alphabet_size,device)
        return ContinuousOLCO(config,alphabet_size,device)
