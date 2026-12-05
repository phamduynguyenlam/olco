"""Continuous AR factory and versioned metadata."""
from .continuous_policy import ContinuousARPolicy
from main_olco import OBJECTIVE_IDS

ARCHITECTURES = {'continuous-ar':'continuous-ar-v1','masked-diffusion':'masked-diffusion-v1',
                 'ar':'unconditional-ar-v1'}


def make_policy(config,alphabet_size,device='cpu'):
    uniform_mix = config.ppo_uniform_mix if config.uses_categorical_ppo else 0.
    if config.policy_arch=='masked-diffusion':
        from legacy.diffusion.policy import MaskedDiffusionPolicy
        return MaskedDiffusionPolicy(config.n,alphabet_size,config.diffusion_steps,config.hidden,
            config.layers,config.attention_heads,config.ffn_dim,uniform_mix=uniform_mix,
            likelihood_chunk_size=config.likelihood_chunk_size).to(device)
    action_sizes = None
    if config.problem=='nasbench101':
        from benchmark_functions.nasbench101 import ACTION_SIZES
        action_sizes = ACTION_SIZES
    elif config.problem=='nk3':
        action_sizes = (alphabet_size,)*config.n
    if alphabet_size!=2 and action_sizes is None:
        raise ValueError('OLCO autoregressive policies require a binary alphabet')
    if config.policy_arch=='ar':
        from .unconditional_policy import UnconditionalARPolicy
        return UnconditionalARPolicy(config.n,config.hidden,config.layers,config.embedding_dim,uniform_mix).to(device)
    if config.policy_arch!='continuous-ar':
        raise ValueError(f'Unsupported policy architecture: {config.policy_arch}')
    policy = ContinuousARPolicy(config.n,config.latent_dim,config.hidden,config.layers,
        config.embedding_dim,config.likelihood_chunk_size,config.probability_floor,uniform_mix=uniform_mix,
        latent_conditioning=config.latent_conditioning,latent_interaction_rank=config.latent_interaction_rank,
        conditioning_seed=config.seed,action_sizes=action_sizes,
        isolated_latent_init=config.replay_variant=='conditional-transfer').to(device)
    if config.latent_off:
        for parameter in policy.latent_parameters():
            parameter.detach().zero_()
            parameter.requires_grad_(False)
    return policy


def replay_metadata(config):
    variant = config.replay_variant
    if variant=='conditional-transfer':
        relative = config.transfer_loss=='relative'
        return {
            'replay_variant':variant,
            'replay_selection':config.replay_selection,
            'replay_assignment':('teacher endpoints use the training latent of their fresh anchor'
                                 if config.latent_dim else 'teacher endpoints scored unconditionally'),
            'teacher_prior':'empirical-softmax-elite-view',
            'transfer_teacher_normalization':config.transfer_teacher_normalization,
            'teacher_condition':'strict-fitness-improvement',
            'transfer_projection':'relative-regression' if relative else 'forward-kl',
            'transfer_loss_id':'conditional-transfer-relative-v1' if relative else 'conditional-transfer-nll-v1',
            'transfer_loss':config.transfer_loss,
            'context_mode':'same-generation','effective_latent_dim':config.latent_dim,
            'replay_coef_role':'upper-bound' if config.transfer_weight=='grad' else 'fixed-coefficient',
        }
    from legacy.replay import REPLAY_OT_TOL,REPLAY_SETTINGS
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
    preference = variant=='preference-transfer'
    likelihood = ('negative logsigmoid of the reference-relative joint preference margin per bit'
                  if preference else 'mean negative joint log-likelihood per bit')
    if config.policy_arch=='masked-diffusion':
        if preference:
            assignment = 'fresh posterior reveal schedule shared by winner and loser'
            likelihood = 'reference-relative joint preference loss per bit'
        else:
            assignment = 'frozen behavior posterior on a uniform reveal schedule bank'
    elif preference and config.fresh_generation_latent:
        assignment = 'fresh generation latent shared by historical winner and fresh loser'
    return {
        **{key:getattr(config,key) for key in REPLAY_SETTINGS},
        'replay_ot_tolerance':REPLAY_OT_TOL,
        'replay_target':('strictly fitter historical elite sampled by softmax fitness per fresh endpoint'
                         if preference else 'past unique elites sampled by softmax fitness'),
        'replay_assignment':assignment,
        'replay_likelihood':likelihood,
    }


def policy_metadata(policy,config):
    if config.objective=='prior-ppo':
        counts = policy.parameter_counts()
        prior_count = counts['total'] if config.prior_enabled and config.prior_mode=='learned' else 0
        auxiliary = ({'learned':' + prior||live conditional KL','empirical':' + elite NLL'}[config.prior_mode]
                     if config.prior_enabled else '')
        return {
            'architecture_id':ARCHITECTURES['ar'], 'policy_arch':'ar',
            'objective_id':config.trainer_objective_id, 'optimizer':'adam',
            'order':'fixed-natural', 'effective_cross_training':'none',
            'input_encoding':policy.input_encoding, 'combiner_type':policy.combiner_type,
            'probability_convention':'softmax plus uniform mixture',
            'effective_reward':'rank', 'effective_baseline':'none',
            'surrogate':'clipped local categorical PPO'+auxiliary,
            'ratio_scope':'per-bit', 'kl_direction':'old||live', 'surrogate_clipping':'on',
            'ppo_ratio_reference':config.resolved_ratio_reference, 'ppo_kl_reference':config.resolved_kl_reference,
            'parameter_counts':counts, 'parameter_count':counts['total'],
            'policy_parameter_count':counts['total'], 'prior_parameter_count':prior_count,
            'total_trainable_model_parameters':counts['total']+prior_count,
            'prior_target':'top-fitness-unique-archive' if config.prior_enabled else None,
            'prior_direction':'prior||live' if prior_count else None,
            'prior_teacher_lag':'next-population' if config.prior_enabled else None,
        }
    if config.uses_posterior_ppo:
        diffusion = policy.policy_arch=='masked-diffusion'
        replay_only = config.replay_variant=='replay-only'
        fresh_enabled = not replay_only and config.fresh_ppo_coef>0
        has_mh = config.latent_dim>0 and not (replay_only or config.latent_off or config.fresh_generation_latent)
        context = ('none' if replay_only or not config.latent_dim else 'zero' if config.latent_off else
                   'generation' if config.fresh_generation_latent else 'posterior')
        clipping = config.resolved_surrogate_clipping if fresh_enabled else 'off'
        if replay_only:
            surrogate = 'fitness-weighted historical likelihood replay only'
        elif not fresh_enabled:
            surrogate = f'{config.replay_variant} replay only'
        else:
            surrogate = f'{"clipped" if clipping=="on" else "unclipped"} local categorical surrogate'
        if config.uses_replay and fresh_enabled:
            surrogate += f' plus {config.replay_variant} replay'
        counts = policy.parameter_counts()
        return {
            'architecture_id':ARCHITECTURES[policy.policy_arch], 'policy_arch':policy.policy_arch,
            'objective_id':config.trainer_objective_id, 'optimizer':'adam',
            'parameter_counts':counts, 'parameter_count':counts['total'],
            'latent_dim':None if diffusion else config.latent_dim,
            'alphabet_size':policy.alphabet_size, 'effective_reward':config.resolved_reward,
            **({'action_sizes':list(policy.action_sizes)} if getattr(policy,'action_sizes',None) is not None else {}),
            'effective_baseline':'none' if replay_only or config.resolved_reward=='rank' else 'leave-one-out',
            'utility_scale':config.utility_scale,
            'surrogate':surrogate,'surrogate_clipping':clipping,'fresh_training_context':context,
            'ratio_scope':('per-token' if diffusion else 'per-variable' if config.problem in ('nasbench101','nk3')
                           else 'per-bit') if fresh_enabled else 'none',
            'kl_direction':'old||live' if fresh_enabled else 'none',
            'ppo_ratio_reference':config.resolved_ratio_reference if fresh_enabled else 'none',
            'ppo_kl_reference':config.resolved_kl_reference if fresh_enabled else 'none',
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
               {'order':'fixed-natural', 'latent_prior':'none' if not config.latent_dim else 'zero' if config.latent_off else 'N(0,I)',
                'posterior_proposal':'pCN' if has_mh else 'none',
                'effective_cross_training':'posterior' if has_mh else 'none',
                'posterior_pcn_beta':config.posterior_pcn_beta, 'cross_training':config.resolved_cross_training,
                'input_encoding':policy.input_encoding, 'combiner_type':policy.combiner_type,
                'latent_conditioning':policy.latent_conditioning,
                'latent_interaction_rank':policy.latent_interaction_rank}),
        }
    if policy.policy_arch=='masked-diffusion':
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
            'surrogate':'reward-softmax weighted full-path negative log-likelihood',
            'effective_reward':config.resolved_reward,'effective_baseline':'none',
            'reward_temperature':config.reward_temperature,
            'terminal_elbo_proposal':'uniform-reveal-prior' if config.resolved_trajectory_training=='cross' else None,
        }
    if policy.policy_arch=='continuous-ar' and config.objective=='joint-ratio':
        counts = policy.parameter_counts()
        raw = config.resolved_reward=='raw'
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
            'effective_reward':config.resolved_reward,
            'effective_baseline':'prior-population-mean' if raw else 'none',
            **({'utility':'history-standardized-raw-fitness','utility_scale_floor':1.}
               if raw else {'utility':'signed-fitness-rank'}),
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
                    **({'alignment_gradient_scope':'per-variable-output-layer+latent-weight',
                        'alignment_reference_signal':'centered-raw-fitness'} if config.latent_pairing_cost == 'alignment' else {}),
                    'pairing_cost_reference':'population-snapshot' if config.resolved_cross_training != 'none' else None,
                    'surrogate':f'unclipped per-bit RL-EDA ratio + old-{config.resolved_kl_reference}||live-training Bernoulli KL',
                    'ppo_ratio_reference':'generation', 'ppo_kl_reference':config.resolved_kl_reference,
                    'surrogate_clipping':'off',
                    'effective_reward':'rank', 'effective_baseline':'none',
                    **({'mi_coef':config.mi_coef,'effective_reward':'signed-fitness-rank + mi_coef*batch-contrastive-MI',
                        'mi_bonus_reference':'population-start policy; generation latent bank; frozen across epochs',
                        'mi_bonus_units':'joint-log-probability nats; no centering/clamping/std normalization',
                        'mi_entropy_convention':'population Monte Carlo estimates; not exact continuous MI',
                        'surrogate':f'unclipped per-bit RL-EDA ratio with rank+MI weights + old-{config.resolved_kl_reference}||live-training KL'}
                       if config.mi_coef>0 else {}),
                    'cross_training_unbiased_importance_sampling':False,
                    **({'surrogate':f'soft context-weighted cross-training; pairwise old-{config.resolved_kl_reference}||live-training KL',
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
                        'lookahead_proxy_unbiased':False,'lookahead_bestof':2,
                        'lookahead_virtual_horizon':config.lookahead_steps,
                        'pairing_cost_role':'proposal-initializer; not nonlinear objective',
                        'lookahead_memory_convention':'CUDA peak allocated incl live+scratch; unavailable on CPU'}
                       if config.latent_pairing=='lookahead' else {})}
    raise ValueError('Unsupported policy architecture')
