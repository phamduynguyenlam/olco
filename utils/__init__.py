"""Utilities with lazy compatibility exports for historical imports."""
from importlib import import_module


__all__ = [
    'output_directory','write_readable_text','write_json','CSVLogger','line',
    'save_checkpoint','load_checkpoint_data','seed_all','rng_state',
    'restore_rng_state','resolve_device','EvaluationCounter',
]


def __getattr__(name):
    module = import_module('.logging_utils',__name__)
    if name=='logging_utils':
        return module
    try:
        value = getattr(module,name)
    except AttributeError:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}') from None
    globals()[name] = value
    return value
