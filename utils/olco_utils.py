"""Versioned policy factory; historical DAGResidualPolicy imports stay valid."""
from .shared_dag_policy import SparseConditionalNetwork, DenseResidualNetwork, DAGResidualPolicy
from .per_variable_policy import PerVariableMLP, PerVariableDAGPolicy

ARCHITECTURES = {
    "shared-v1": "dag-residual-v1",
    "pervar-legacy": "dag-pervar-legacy-v2",
    "pervar-dag": "dag-pervar-dense-v2",
}


def make_policy(config, alphabet_size, device="cpu"):
    architecture = getattr(config, "policy_arch", "pervar-dag")
    if architecture == "shared-v1":
        return DAGResidualPolicy(config.n, alphabet_size, config.hidden, config.layers, config.embedding_dim,
            config.policy_mode, config.beta_mode, config.beta_init, config.beta_fixed,
            config.residual_bound, config.likelihood_chunk_size).to(device)
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unknown policy architecture: {architecture}")
    return PerVariableDAGPolicy(config.n, alphabet_size, policy_arch=architecture, policy_mode=config.policy_mode,
        dense_hidden=config.dense_hidden, sparse_hidden=config.sparse_hidden, pervar_layers=config.pervar_layers,
        gamma_mode=config.gamma_mode, gamma_init=config.gamma_init, gamma_fixed=config.gamma_fixed,
        sparse_bound=config.sparse_bound, hidden=config.hidden, layers=config.layers, embedding_dim=config.embedding_dim,
        beta_mode=config.beta_mode, beta_init=config.beta_init, beta_fixed=config.beta_fixed,
        residual_bound=config.residual_bound, legacy_encoding=config.legacy_encoding,
        likelihood_chunk_size=config.likelihood_chunk_size).to(device)


def policy_metadata(policy, config):
    groups = policy.parameter_groups()
    counts = {name: sum(p.numel() for p in groups[name]) for name in ("dense", "sparse")}
    counts["gate"] = sum(p.numel() for p in groups[policy.gate_name])
    counts["total"] = sum(counts.values())
    return {"architecture_id": ARCHITECTURES[policy.policy_arch], "policy_arch": policy.policy_arch,
            "dense_hidden": config.dense_hidden if policy.policy_arch == "pervar-dag" else config.hidden,
            "sparse_hidden": config.sparse_hidden if policy.policy_arch == "pervar-dag" else config.hidden,
            "pervar_layers": config.pervar_layers if policy.policy_arch == "pervar-dag" else config.layers,
            "parameter_counts": counts, "parameter_count": counts["total"],
            "gate_type": policy.gate_name if policy.policy_mode == "hybrid" else "unused",
            "input_encoding": policy.input_encoding, "combiner_type": policy.combiner_type}
