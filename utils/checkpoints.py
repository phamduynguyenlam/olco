"""Checkpoint reconstruction, including historical module compatibility."""
from .logging_utils import load_checkpoint_data
from .olco_utils import ARCHITECTURES, make_policy, policy_metadata
from .structure_utils import make_structural_distribution

ARCHITECTURE = ARCHITECTURES["pervar-dag"]


def load_checkpoint(path, device="cpu"):
    """Reconstruct a DAG-residual checkpoint. Legacy artifacts remain on disk."""
    from main_olco import Config
    try:
        payload = load_checkpoint_data(path, device)
    except (AttributeError, ImportError) as error:
        raise ValueError("Legacy latent-policy checkpoint is incompatible with DAGResidualPolicy; use the previous code revision") from error
    architecture = payload.get("architecture_id", payload.get("architecture"))
    inverse = {value: key for key, value in ARCHITECTURES.items()}
    if architecture not in inverse:
        raise ValueError(f"Unsupported/legacy checkpoint architecture: {architecture}")
    if "architecture" in payload and payload["architecture"] != architecture:
        raise ValueError("Checkpoint architecture and architecture_id disagree")
    saved = dict(payload["config"])
    saved.setdefault("policy_arch", inverse[architecture])
    saved.setdefault("ppo_kl_coef", 0.0)  # Historical checkpoints used no KL penalty.
    saved.setdefault("adam_state", "persistent")
    saved.setdefault("reward", "raw")
    saved.setdefault("cross_training", "none")
    if ARCHITECTURES.get(saved["policy_arch"]) != architecture:
        raise ValueError("Checkpoint policy_arch does not match its architecture ID")
    config = Config(**saved)
    config.validate()
    policy = make_policy(config, payload["benchmark"].alphabet_size, device)
    policy.load_state_dict(payload["policy"], strict=True)
    if config.policy_arch == 'continuous-ar':
        payload['structural_distribution'],payload['resolved_config'] = None,config
        payload['policy_metadata'] = policy_metadata(policy,config)
        return policy,payload
    distribution = make_structural_distribution(config, device)
    distribution.load_state_dict(payload["graph_prior"], strict=True)
    payload["structural_distribution"], payload["resolved_config"] = distribution, config
    # Historical prior experiments used training-context denominators too.
    payload.setdefault("ppo_ratio_reference", "training")
    payload.setdefault("ppo_kl_reference", "training")
    payload["policy_metadata"] = policy_metadata(policy, config)
    return policy, payload
