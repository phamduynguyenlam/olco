"""Select diffusion diagnostics for the shared budgeted population loop."""
from .continuous_runner import run_populations
from utils.diffusion_estimators import DIFFUSION_FIELDS,PATH_RATIO_FIELDS
from utils.rewards import HISTORICAL_UTILITY_FIELDS


def train_diffusion(config):
    fields = (*PATH_RATIO_FIELDS,*HISTORICAL_UTILITY_FIELDS) if config.objective=='diffusion-path-ratio' else ('target_weight_ess',)
    return run_populations(config,(*DIFFUSION_FIELDS,*fields))
