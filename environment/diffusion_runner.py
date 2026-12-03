"""Select diffusion diagnostics for the shared budgeted population loop."""
from .continuous_runner import run_populations
from utils.diffusion_estimators import DIFFUSION_FIELDS
from utils.posterior_ppo import POSTERIOR_PPO_FIELDS
from utils.replay_weighted_likelihood import PREFERENCE_REPLAY_FIELDS,REPLAY_FIELDS


def train_diffusion(config):
    if config.uses_posterior_ppo:
        fields = (*POSTERIOR_PPO_FIELDS,'posterior_reveal_changed_fraction','ratio_mean','ratio_max')
    else:
        fields = ('target_weight_ess',)
    if config.uses_replay:
        replay_fields = PREFERENCE_REPLAY_FIELDS if config.replay_variant=='preference-transfer' else REPLAY_FIELDS
        fields = (*fields,*replay_fields)
    return run_populations(config,(*DIFFUSION_FIELDS,*fields))
