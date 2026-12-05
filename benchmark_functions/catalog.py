"""Bundled benchmark locations shared by the training entry points."""
from pathlib import Path


PROBLEMS_DIR = Path(__file__).resolve().parents[1] / 'problems'
NK_SHAPES = ((64, 1), (128, 4), (128, 5), (256, 4), (256, 5))
NK_INSTANCE_COUNT = 10


def resolve_instance_source(config):
    """Resolve the instance source for loading and run metadata."""
    if config.instance_path or config.problem == 'nasbench101':
        return 'file'
    if config.problem == 'qubo' and config.n in (64, 128, 256) and 0 <= config.epistasis <= 5:
        return 'rl-eda'
    if config.problem in ('nk', 'nk3') and (config.n, config.epistasis) in NK_SHAPES:
        return 'catalog'
    if (config.problem == 'bot' and (config.n, config.bot_k) == (80, 5)
            and config.bot_modes in (1, 2, 4, 8) and (config.instance is None or str(config.instance) == '0')):
        return 'catalog'
    return 'generated'
