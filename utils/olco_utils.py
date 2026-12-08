"""Construct the conditional-transfer policy and describe its training context."""
from main_olco import (EXPERT_OBJECTIVE, OBJECTIVE, PAIRWISE_OBJECTIVE,
                       POLICY_ARCH, REPLAY_VARIANT, TEACHER_OBJECTIVE)
from .continuous_policy import ContinuousARPolicy
from .expert_policy import ExpertARPolicy


ARCHITECTURE = 'continuous-ar-v1'


def make_policy(config, alphabet_size, device='cpu'):
    action_sizes = None
    if config.problem=='nasbench101':
        from benchmarks.nasbench101 import ACTION_SIZES
        action_sizes = ACTION_SIZES
    elif config.problem=='nk3':
        action_sizes = (alphabet_size,)*config.n
    elif alphabet_size!=2:
        raise ValueError('This benchmark requires binary actions')
    policy_class = ExpertARPolicy if config.training_objective==EXPERT_OBJECTIVE else ContinuousARPolicy
    policy = policy_class(config.n,config.latent_dim,config.hidden,config.layers,
                              config.embedding_dim,uniform_mix=config.ppo_uniform_mix,
                              conditioning_seed=config.seed,action_sizes=action_sizes)
    if config.history_context:
        from history_context import HistoryContext
        policy.history = HistoryContext(1,config.n,policy.alphabet_size,config.hidden,
                                        config.history_window,config.history_hidden,config.history_dim)
    return policy.to(device)


def policy_metadata(policy, config):
    counts = policy.parameter_counts()
    if config.training_objective==EXPERT_OBJECTIVE:
        return {
            'architecture_id':ARCHITECTURE,'policy_arch':POLICY_ARCH,'objective':EXPERT_OBJECTIVE,
            'objective_id':config.trainer_objective_id,'optimizer':'adam',
            'parameter_counts':counts,'parameter_count':counts['total'],
            'alphabet_size':policy.alphabet_size,
            **({'action_sizes':list(policy.action_sizes)} if policy.action_sizes is not None else {}),
            'effective_reward':'rank','effective_baseline':'none',
            'surrogate':'two-expert mixture PPO','surrogate_clipping':config.resolved_surrogate_clipping,
            'ratio_scope':'per-variable-mixture','kl_direction':'old||live',
            'value_expert_lr':config.value_expert_lr,'gate_expert_lr':config.gate_expert_lr,
            'order':'fixed-natural','input_encoding':policy.input_encoding,
            'combiner_type':policy.combiner_type,'replay_variant':'none',
            'effective_latent_dim':config.latent_dim,
        }
    if config.uses_teacher_actor:
        acquisition = config.uses_acquisition_ppo
        variational = config.uses_variational_nll
        is_ppo = config.actor_objective=='teacher-ppo' or acquisition
        empirical = config.uses_empirical_teacher_ppo
        return {
            'architecture_id':ARCHITECTURE,'policy_arch':POLICY_ARCH,'objective':TEACHER_OBJECTIVE,
            'objective_id':config.trainer_objective_id,'actor_objective':config.actor_objective,
            'optimizer':'adam','parameter_counts':counts,'parameter_count':counts['total'],
            'alphabet_size':policy.alphabet_size,
            **({'action_sizes':list(policy.action_sizes)} if policy.action_sizes is not None else {}),
            'effective_reward':('none-after-warmup' if variational else 'pre-round empirical midrank' if acquisition else
                                'strict-fitness-improvement' if empirical else 'smoothed-classifier-event'),
            'effective_baseline':'unit' if is_ppo and not acquisition else 'none',
            'surrogate':('joint sampled-endpoint NLL' if variational else 'joint acquisition PPO' if acquisition else
                         'joint teacher PPO' if is_ppo else 'joint teacher NLL'),
            'actor_surrogate_clipping':config.resolved_surrogate_clipping if is_ppo else 'off',
            'ratio_scope':'joint' if is_ppo else 'none','kl_direction':'none' if variational else 'behavior||live',
            'teacher_order':config.teacher_order,
            'kl_scope':'none' if variational else 'order-and-solution' if config.teacher_order=='random' else 'solution',
            'kl_estimator':('none' if variational else 'exact-action-sum-on-acquisition-baseline-prefixes' if acquisition else
                            'exact-action-sum-on-fresh-prefixes'),'kl_reduction':'none' if variational else 'sum-variables-mean-batch',
            'warmup_kl_direction':'old||live' if config.teacher_warmup_actor=='fresh-ppo' else 'none',
            'probability_convention':'softmax plus uniform mixture',
            'order':'uniform-per-solution' if config.teacher_order=='random' else 'fixed-natural',
            'input_encoding':policy.input_encoding,'combiner_type':policy.combiner_type,
            'effective_latent_dim':0,'replay_variant':config.replay_variant,
            'transfer_teacher':config.transfer_teacher,
            'classifier_signal':config.classifier_signal,
            'teacher_prior':('behavior' if acquisition else 'finite-elite-archive' if empirical else
                             'importance-corrected whole-solution mixture' if is_ppo else config.teacher_prior),
            **({'actor_estimator':('independent-pilot-rejection-correction' if config.acquisition_sampler=='rejection'
                                   else 'inverse-panel-index-probability'),
                'classifier_type':'pairwise'} if acquisition else {}),
            **({'actor_estimator':'self-normalized-importance-sampled-endpoint-nll',
                'classifier_type':'pairwise'} if variational else {}),
            **({'actor_estimator':'exact-support-plus-behavior-complement',
                'transfer_teacher_normalization':config.transfer_teacher_normalization} if empirical else {}),
        }
    if config.training_objective=='pairwise':
        return {
            'architecture_id':ARCHITECTURE,'policy_arch':POLICY_ARCH,'objective':PAIRWISE_OBJECTIVE,
            'objective_id':config.trainer_objective_id,'optimizer':'adam',
            'parameter_counts':counts,'parameter_count':counts['total'],
            'alphabet_size':policy.alphabet_size,
            **({'action_sizes':list(policy.action_sizes)} if policy.action_sizes is not None else {}),
            'reward':'raw','effective_reward':'raw','effective_baseline':'none',
            'surrogate':'joint log-ratio difference MSE','surrogate_clipping':'off',
            'ratio_scope':'joint','kl_direction':'none',
            'probability_convention':'softmax plus uniform mixture','order':'fixed-natural',
            'input_encoding':policy.input_encoding,'combiner_type':policy.combiner_type,
            'replay_variant':config.replay_variant,'effective_latent_dim':0,
            'pairwise_source':config.pairwise_source,
        }
    fresh = config.fresh_ppo_coef>0
    clipping = config.resolved_surrogate_clipping if fresh else 'off'
    relative = config.transfer_loss=='relative'
    if not fresh:
        surrogate = 'conditional-transfer replay only'
    else:
        surrogate = f'{"clipped" if clipping=="on" else "unclipped"} local categorical surrogate'
        if config.replay_coef>0:
            surrogate += ' plus conditional-transfer replay'
    return {
        'architecture_id':ARCHITECTURE,'policy_arch':POLICY_ARCH,'objective':OBJECTIVE,
        'objective_id':config.trainer_objective_id,'optimizer':'adam',
        'parameter_counts':counts,'parameter_count':counts['total'],
        'alphabet_size':policy.alphabet_size,
        **({'action_sizes':list(policy.action_sizes)} if policy.action_sizes is not None else {}),
        'effective_reward':config.resolved_reward,
        'effective_baseline':'none' if config.resolved_reward=='rank' else 'leave-one-out',
        'surrogate':surrogate,'surrogate_clipping':clipping,
        'fresh_training_context':'generation' if config.latent_dim else 'none',
        'ratio_scope':('per-variable' if policy.action_sizes is not None else 'per-bit') if fresh else 'none',
        'kl_direction':'old||live' if fresh else 'none',
        'ppo_ratio_reference':'generation' if fresh else 'none',
        'ppo_kl_reference':'generation' if fresh else 'none',
        'probability_convention':'softmax plus uniform mixture',
        'order':'fixed-natural','latent_prior':'N(0,I)' if config.latent_dim else 'none',
        'input_encoding':policy.input_encoding,'combiner_type':policy.combiner_type,
        'replay_variant':REPLAY_VARIANT,'replay_selection':config.replay_selection,
        'replay_assignment':('teacher endpoints use the training latent of their fresh anchor'
                             if config.latent_dim else 'teacher endpoints scored unconditionally'),
        'transfer_teacher':config.transfer_teacher,'threshold_mode':'anchor',
        **({'classifier_signal':config.classifier_signal} if config.transfer_teacher=='classifier' else {}),
        **({'teacher_evaluation':config.teacher_evaluation} if config.uses_hybrid_classifier else {}),
        'teacher_prior':(config.teacher_prior if config.uses_hybrid_classifier
                         else 'empirical-quality-inverse-density' if config.transfer_density_lambda>0
                         else 'empirical-softmax-elite-view'),
        'transfer_teacher_normalization':config.transfer_teacher_normalization,
        'teacher_condition':'strict-fitness-improvement',
        'transfer_projection':'relative-regression' if relative else 'forward-kl',
        'transfer_loss_id':config.trainer_objective_id,'transfer_loss':config.transfer_loss,
        'context_mode':'same-generation','effective_latent_dim':config.latent_dim,
        'replay_coef_role':'upper-bound' if config.transfer_weight=='grad' else 'fixed-coefficient',
    }
