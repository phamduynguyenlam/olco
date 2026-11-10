"""Checkpoint reconstruction, including historical module compatibility."""
from .logging_utils import load_checkpoint_data
from .olco_utils import make_policy
from .structure_utils import make_structural_distribution

ARCHITECTURE = "dag-residual-v1"


def load_checkpoint(path, device="cpu"):
    """Reconstruct a DAG-residual checkpoint. Legacy artifacts remain on disk."""
    from main_olco import Config
    try:
        payload = load_checkpoint_data(path, device)
    except (AttributeError, ImportError) as error:
        raise ValueError("Legacy latent-policy checkpoint is incompatible with DAGResidualPolicy; use the previous code revision") from error
    if payload.get("architecture") != ARCHITECTURE:
        raise ValueError("Unsupported/legacy checkpoint architecture; expected dag-residual-v1")
    config = Config(**payload["config"])
    config.validate()
    policy = make_policy(config, payload["benchmark"].alphabet_size, device)
    distribution = make_structural_distribution(config, device)
    policy.load_state_dict(payload["policy"], strict=True)
    distribution.load_state_dict(payload["graph_prior"], strict=True)
    payload["structural_distribution"], payload["resolved_config"] = distribution, config
    return policy, payload
