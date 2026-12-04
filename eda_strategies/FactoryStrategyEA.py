"""Construct the continuous OLCO strategy."""
from .ContinuousOLCO import ContinuousOLCO


class FactoryStrategyEA:
    def createStrategyEA(self,typeStrategy,config,alphabet_size,device):
        if typeStrategy!='OLCO':
            raise ValueError(f'Unknown strategy: {typeStrategy}')
        if config.objective=='prior-ppo':
            from .PriorPPO import PriorPPO
            return PriorPPO(config,alphabet_size,device)
        if config.policy_arch=='masked-diffusion':
            from .DiffusionOLCO import DiffusionOLCO
            return DiffusionOLCO(config,alphabet_size,device)
        return ContinuousOLCO(config,alphabet_size,device)
