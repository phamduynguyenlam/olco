"""Construct the continuous OLCO strategy."""
from .ContinuousOLCO import ContinuousOLCO


class FactoryStrategyEA:
    def createStrategyEA(self,typeStrategy,config,alphabet_size,device):
        if typeStrategy!='OLCO':
            raise ValueError(f'Unknown strategy: {typeStrategy}')
        return ContinuousOLCO(config,alphabet_size,device)
