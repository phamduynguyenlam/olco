"""Versioned policy factory; historical DAGResidualPolicy imports stay valid."""
from .shared_dag_policy import SparseConditionalNetwork, DenseResidualNetwork, DAGResidualPolicy
from .per_variable_policy import PerVariableMLP, PerVariableDAGPolicy

ARCHITECTURES = {
    "continuous-ar": "continuous-ar-v1",
    "shared-v1": "dag-residual-v1",
    "pervar-legacy": "dag-pervar-legacy-v2",
    "pervar-dag": "dag-pervar-dense-v2",
}
DAG_ARCHITECTURES = {key:value for key,value in ARCHITECTURES.items() if key != 'continuous-ar'}


def make_policy(config, alphabet_size, device="cpu"):
    architecture = getattr(config, "policy_arch", "pervar-dag")
    if architecture == 'continuous-ar':
        if alphabet_size != 2:
            raise ValueError('continuous-ar supports binary problems only')
        from .continuous_policy import ContinuousARPolicy
        return ContinuousARPolicy(config.n,config.latent_dim,config.hidden,config.layers,
                                  config.embedding_dim,config.likelihood_chunk_size,config.probability_floor).to(device)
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
    if policy.policy_arch == 'continuous-ar':
        return {'architecture_id':ARCHITECTURES['continuous-ar'], 'policy_arch':'continuous-ar',
                'parameter_counts':policy.parameter_counts(), 'parameter_count':policy.parameter_counts()['total'],
                'latent_dim':config.latent_dim, 'latent_prior':'N(0,I)', 'order':'fixed-natural',
                'input_encoding':policy.input_encoding, 'combiner_type':policy.combiner_type,
                'probability_convention':('hard Bernoulli probability clamp; RL-EDA Threshold gradient semantics'
                                          if policy.probability_floor else 'categorical softmax; no probability floor'),
                'probability_floor':policy.probability_floor,
                'latent_pairing':config.latent_pairing,
                'pairing_cost':config.latent_pairing_cost if config.resolved_cross_training != 'none' else None,
                'latent_pairing_cost':config.latent_pairing_cost,
                **({'alignment_gradient_scope':'shared-output-layer+latent-weight',
                    'alignment_reference_signal':'centered-raw-fitness'} if config.latent_pairing_cost == 'alignment' else {}),
                'pairing_cost_reference':'population-snapshot' if config.resolved_cross_training != 'none' else None,
                'surrogate':f'unclipped per-bit RL-EDA ratio + old-{config.kl_reference}||live-training Bernoulli KL',
                'ppo_ratio_reference':'generation', 'ppo_kl_reference':config.kl_reference,
                'effective_reward':'rank', 'effective_baseline':'none',
                'cross_training_unbiased_importance_sampling':False,
                **({'lookahead_score_type':'biased-in-sample-SNIS-bestof2',
                    'lookahead_proposal_snapshot':'population-start-behavior',
                    'lookahead_evaluator':'live-policy-to-full-virtual-Adam-policy',
                    'lookahead_parameter_scope':'all-policy-parameters',
                    'lookahead_probe_panel':'current-evaluated-population-at-original-generation-latents',
                    'lookahead_proxy_unbiased':False,'lookahead_bestof':config.lookahead_bestof,
                    'lookahead_virtual_horizon':config.lookahead_steps,
                    'pairing_cost_role':'proposal-initializer; not nonlinear objective',
                    'lookahead_memory_convention':'CUDA peak allocated incl live+scratch; unavailable on CPU'}
                   if config.latent_pairing=='lookahead' else {})}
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
