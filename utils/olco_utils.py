"""Continuous AR factory and versioned metadata."""
from .continuous_policy import ContinuousARPolicy
from main_olco import OBJECTIVE_IDS
from .replay_weighted_likelihood import REPLAY_OT_TOL,REPLAY_SETTINGS

ARCHITECTURES = {'continuous-ar':'continuous-ar-v1','masked-diffusion':'masked-diffusion-v1',
                 'residual-ar':'residual-ar-v1'}


def make_policy(config,alphabet_size,device='cpu'):
    uniform_mix = config.ppo_uniform_mix if config.uses_posterior_ppo else 0.
    if config.uses_residual_additive:
        from .residual_additive import ResidualARPolicy
        if alphabet_size!=2:
            raise ValueError('Residual-additive supports binary objectives only')
        return ResidualARPolicy(config.n,config.hidden,config.layers,config.embedding_dim).to(device)
    if config.policy_arch=='masked-diffusion':
        from .diffusion_policy import MaskedDiffusionPolicy
        return MaskedDiffusionPolicy(config.n,alphabet_size,config.diffusion_steps,config.hidden,
            config.layers,config.attention_heads,config.ffn_dim,uniform_mix=uniform_mix,
            likelihood_chunk_size=config.likelihood_chunk_size).to(device)
    if config.policy_arch!='continuous-ar' or alphabet_size!=2:
        raise ValueError('OLCO supports continuous-ar with a binary alphabet only')
    policy = ContinuousARPolicy(config.n,config.latent_dim,config.hidden,config.layers,
        config.embedding_dim,config.likelihood_chunk_size,config.probability_floor,uniform_mix=uniform_mix,
        latent_conditioning=config.latent_conditioning,latent_interaction_rank=config.latent_interaction_rank,
        conditioning_seed=config.seed).to(device)
    if config.latent_off:
        for parameter in policy.latent_parameters():
            parameter.detach().zero_()
            parameter.requires_grad_(False)
    return policy


def replay_metadata(config):
    variant = config.replay_variant
    assignment = {
        'baseline':'frozen behavior posterior on a Gaussian bank',
        'latent-off':'zero latent for all contexts',
        'balanced':'frozen balanced Sinkhorn coupling on a Gaussian bank',
        'preference-transfer':'fresh posterior context shared by historical winner and fresh loser',
        'fresh-generation':'frozen behavior posterior on a Gaussian bank',
        'replay-generation':'stored generation latent paired with each historical endpoint',
        'both-generation':'stored generation latent paired with each historical endpoint',
        'replay-only':'frozen behavior posterior on a Gaussian bank',
    }[variant]
    if config.policy_arch=='masked-diffusion':
        assignment = 'frozen behavior posterior on a uniform reveal schedule bank'
    return {
        **{key:getattr(config,key) for key in REPLAY_SETTINGS},
        'replay_ot_tolerance':REPLAY_OT_TOL,
        'replay_target':('strictly fitter historical elite sampled by softmax fitness per fresh endpoint'
                         if variant=='preference-transfer' else 'past unique elites sampled by softmax fitness'),
        'replay_assignment':assignment,
        'fresh_training_context':('none' if variant=='replay-only' else
                                  'generation' if config.fresh_generation_latent else
                                  'zero' if config.latent_off else 'posterior'),
        'replay_likelihood':('negative logsigmoid of the reference-relative joint preference margin per bit'
                             if variant=='preference-transfer' else 'mean negative joint log-likelihood per bit'),
        'surrogate':('fitness-weighted historical likelihood replay only' if variant=='replay-only'
                     else f'clipped local categorical PPO plus {variant} replay'),
    }


def policy_metadata(policy,config):
    if config.uses_residual_additive:
        return {
            'architecture_id':ARCHITECTURES[policy.policy_arch],'policy_arch':policy.policy_arch,
            'objective_id':OBJECTIVE_IDS[config.objective],'optimizer':'fisher-kl-line-search',
            'parameter_count':policy.parameter_counts()['total'],'alphabet_size':2,
            'order':'fixed-natural','effective_reward':'raw','effective_baseline':'past-additive-ridge',
            'kl_direction':'old||live','kl_scope':'joint-via-conditional-chain-rule',
            'residual_init_fe':config.resolved_residual_init_fe,
            'residual_geometry_samples':config.resolved_residual_geometry_samples,
            'residual_archive_size':config.resolved_residual_archive_size,
        }
    if config.uses_posterior_ppo:
        diffusion = policy.policy_arch=='masked-diffusion'
        replay_only = config.replay_variant=='replay-only'
        reference = 'none' if replay_only else 'generation' if config.fresh_generation_latent else 'training'
        has_mh = not (replay_only or config.latent_off or config.fresh_generation_latent)
        counts = policy.parameter_counts()
        return {
            'architecture_id':ARCHITECTURES[policy.policy_arch], 'policy_arch':policy.policy_arch,
            'objective_id':OBJECTIVE_IDS[config.objective], 'optimizer':'adam',
            'parameter_counts':counts, 'parameter_count':counts['total'],
            'latent_dim':None if diffusion else config.latent_dim,
            'alphabet_size':policy.alphabet_size, 'effective_reward':'raw',
            'effective_baseline':'none' if replay_only else 'leave-one-out', 'utility_scale':config.utility_scale,
            'surrogate':'clipped local categorical PPO with frozen training-context reference',
            'ratio_scope':'none' if replay_only else 'per-token' if diffusion else 'per-bit',
            'kl_direction':'none' if replay_only else 'old||live',
            'ppo_ratio_reference':reference, 'ppo_kl_reference':reference,
            'ppo_clip':config.ppo_clip, 'ppo_kl_coef':config.ppo_kl_coef,
            'ppo_entropy_coef':config.ppo_entropy_coef, 'ppo_uniform_mix':policy.uniform_mix,
            'probability_convention':'softmax plus uniform mixture',
            'posterior_refresh_every':config.posterior_refresh_every, 'posterior_mh_steps':config.posterior_mh_steps,
            **(replay_metadata(config) if config.uses_replay else {}),
            **({'diffusion_steps':policy.steps, 'hidden':config.hidden, 'layers':config.layers,
                'attention_heads':config.attention_heads, 'ffn_dim':config.ffn_dim,
                'mask_token':policy.mask_token, 'trajectory_training':'posterior',
                'trajectory_prior':'iid uniform reveal steps in [1,T]', 'posterior_proposal':'uniform block redraw',
                'posterior_reveal_block':config.posterior_reveal_block} if diffusion else
               {'order':'fixed-natural', 'latent_prior':'zero' if config.latent_off else 'N(0,I)',
                'posterior_proposal':'pCN' if has_mh else 'none',
                'effective_cross_training':'posterior' if has_mh else 'none',
                'posterior_pcn_beta':config.posterior_pcn_beta, 'cross_training':'posterior',
                'input_encoding':policy.input_encoding, 'combiner_type':policy.combiner_type,
                'latent_conditioning':policy.latent_conditioning,
                'latent_interaction_rank':policy.latent_interaction_rank}),
        }
    if policy.policy_arch=='masked-diffusion':
        ratio = config.objective=='diffusion-path-ratio'
        counts = policy.parameter_counts()
        return {
            'architecture_id':ARCHITECTURES[policy.policy_arch], 'policy_arch':policy.policy_arch,
            'objective_id':OBJECTIVE_IDS[config.objective], 'optimizer':'adam',
            'parameter_counts':counts, 'parameter_count':counts['total'], 'latent_dim':None,
            'alphabet_size':policy.alphabet_size, 'mask_token':policy.mask_token,
            'diffusion_steps':policy.steps, 'hidden':config.hidden, 'layers':config.layers,
            'attention_heads':config.attention_heads, 'ffn_dim':config.ffn_dim,
            'trajectory_training':config.resolved_trajectory_training,
            'trajectory_refresh_every':config.trajectory_refresh_every,
            'trajectory_prior':'iid uniform reveal steps in [1,T]',
            'likelihood_scope':'endpoint-and-trajectory',
            'surrogate':('importance-weighted trajectory reward with reverse KL' if ratio else
                         'reward-softmax weighted full-path negative log-likelihood'),
            'effective_reward':'raw',
            'effective_baseline':'prior-population-mean' if ratio else 'none',
            **({'ratio_scope':'joint-path','ppo_ratio_reference':'generation-path',
                'ppo_kl_reference':'training-path','kl_direction':'live||old',
                'utility_scale':config.utility_scale} if ratio else
               {'reward_temperature':config.reward_temperature,
                'terminal_elbo_proposal':'uniform-reveal-prior' if config.resolved_trajectory_training=='cross' else None}),
        }
    if policy.policy_arch=='continuous-ar' and config.objective=='joint-ratio':
        counts = policy.parameter_counts()
        return {
            'architecture_id':ARCHITECTURES['continuous-ar'], 'policy_arch':'continuous-ar',
            'objective_id':OBJECTIVE_IDS[config.objective], 'optimizer':'adam',
            'parameter_counts':counts, 'parameter_count':counts['total'],
            'latent_dim':config.latent_dim, 'latent_prior':'N(0,I)', 'order':'fixed-natural',
            'permutation_mode':'fixed', 'input_encoding':policy.input_encoding,
            'combiner_type':policy.combiner_type, 'probability_floor':policy.probability_floor,
            'surrogate':'joint importance-weighted fitness utility + reverse KL (expm1 estimator)',
            'ratio_scope':'joint-solution', 'ppo_ratio_reference':'generation',
            'kl_direction':'live||old', 'ppo_kl_reference':'training',
            'effective_reward':'raw', 'effective_baseline':'prior-population-mean',
            'utility':'history-standardized-raw-fitness', 'utility_scale_floor':1.,
            'proposal_convention':'frozen generation policy at z_G; iid Gaussian z_T from the same prior',
        }
    if policy.policy_arch == 'continuous-ar':
            return {'architecture_id':ARCHITECTURES['continuous-ar'], 'policy_arch':'continuous-ar',
                    'objective_id':OBJECTIVE_IDS[config.objective],
                    'parameter_counts':policy.parameter_counts(), 'parameter_count':policy.parameter_counts()['total'],
                    'latent_dim':config.latent_dim, 'latent_prior':'N(0,I)',
                    'order':('uniform-per-solution' if config.permutation_mode=='independent' else 'fixed-natural'),
                    'permutation_mode':config.permutation_mode,
                    'training_permutation_refresh_every':1 if config.permutation_mode=='independent' else None,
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
                    **({'mi_coef':config.mi_coef,'effective_reward':'signed-fitness-rank + mi_coef*batch-contrastive-MI',
                        'mi_bonus_reference':'population-start policy; generation latent bank; frozen across epochs',
                        'mi_bonus_units':'joint-log-probability nats; no centering/clamping/std normalization',
                        'mi_entropy_convention':'population Monte Carlo estimates; not exact continuous MI',
                        'surrogate':f'unclipped per-bit RL-EDA ratio with rank+MI weights + old-{config.kl_reference}||live-training KL'}
                       if config.mi_coef>0 else {}),
                    'cross_training_unbiased_importance_sampling':False,
                    **({'surrogate':f'soft context-weighted cross-training; pairwise old-{config.kl_reference}||live-training KL',
                        'ot_eps':config.ot_eps,'ot_max_iters':config.ot_max_iters,
                        'soft_coupling_chunk_size':config.soft_coupling_chunk_size,
                        'coupling_mass_convention':'Gamma marginals 1/B; alpha row sums 1',
                        'soft_live_pairs_per_epoch':'B*B; no extra objective evaluations'}
                       if config.latent_pairing=='sinkhorn-soft' else {}),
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
    raise ValueError('Unsupported policy architecture')
