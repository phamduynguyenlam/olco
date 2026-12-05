"""Construct the continuous OLCO strategy."""


class FactoryStrategyEA:
    def createStrategyEA(self,typeStrategy,config,alphabet_size,device):
        if typeStrategy!='OLCO':
            raise ValueError(f'Unknown strategy: {typeStrategy}')
        if config.replay_variant=='conditional-transfer':
            from conditional_transfer.strategy import ConditionalOLCO
            return ConditionalOLCO(config,alphabet_size,device)
        if config.objective=='prior-ppo':
            from .PriorPPO import PriorPPO
            return PriorPPO(config,alphabet_size,device)
        if config.policy_arch=='masked-diffusion':
            from legacy.diffusion.strategy import DiffusionOLCO
            return DiffusionOLCO(config,alphabet_size,device)
        from legacy.latent.strategy import ContinuousOLCO
        return ContinuousOLCO(config,alphabet_size,device)
