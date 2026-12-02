"""Select diffusion diagnostics for the shared budgeted population loop."""
from .continuous_runner import run_populations
from utils.diffusion_estimators import DIFFUSION_FIELDS,PATH_RATIO_FIELDS
from utils.rewards import HISTORICAL_UTILITY_FIELDS
from utils.posterior_ppo import POSTERIOR_PPO_FIELDS
from utils.replay_weighted_likelihood import REPLAY_FIELDS


def train_diffusion(config):
    if config.uses_posterior_ppo:
        fields = (*POSTERIOR_PPO_FIELDS,'posterior_reveal_changed_fraction')
    elif config.objective=='diffusion-path-ratio':
        fields = (*PATH_RATIO_FIELDS,*HISTORICAL_UTILITY_FIELDS)
    else:
        fields = ('target_weight_ess',)
    if config.uses_replay:
        fields = (*fields,*REPLAY_FIELDS)
    return run_populations(config,(*DIFFUSION_FIELDS,*fields))
