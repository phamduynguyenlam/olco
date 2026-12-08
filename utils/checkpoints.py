"""Read current and historical same-generation conditional-transfer checkpoints."""
from main_olco import (Config, EXPERT_OBJECTIVE, OBJECTIVE, PAIRWISE_OBJECTIVE,
                       POLICY_ARCH, REPLAY_VARIANT, TEACHER_OBJECTIVE)
from .logging_utils import load_checkpoint_data
from .olco_utils import ARCHITECTURE, make_policy, policy_metadata


_HISTORICAL_OBJECTIVE_ID = 'continuous-posterior-ppo-replay-v1'
_REMOVED_CONFIG_FIELDS = set('''
    adam_state attention_heads baseline beta_fixed beta_init beta_mode beta_penalty
    cache checkpoint dense_hidden diag_every diag_samples diag_structures diffusion_steps
    ffn_dim gamma_fixed gamma_init gamma_mode gamma_penalty graph_edge_prob graph_entropy_coef
    graph_lr graph_mode graph_sparsity_coef instance_source kl_reference latent_candidates
    latent_interaction_rank latent_pairing latent_pairing_cost latent_refresh_every
    legacy_encoding lookahead_bestof lookahead_candidates lookahead_ess_ratio
    lookahead_max_probe_kl lookahead_selector lookahead_steps mode optimizer order_mode
    ot_eps ot_max_iters pervar_layers policy_mode posterior_dag_block_size posterior_dag_moves
    posterior_global_moves posterior_mh_steps posterior_pcn_beta posterior_perm_moves
    posterior_refresh_every posterior_reveal_block ppo_minibatch_size ppo_reduction
    prior_batch_size prior_capacity prior_coef prior_every prior_lr prior_samples
    prior_steps prior_warmup_fe ratio_reference replay_batch_size replay_latent_candidates
    replay_ot_eps replay_ot_iters residual_bound reward_temperature soft_coupling_chunk_size
    sparse_bound sparse_hidden teacher_min_mass trajectory_refresh_every trajectory_training utility
'''.split())


def _historical_revision(reason):
    return ValueError(f'{reason}. Use a historical OLCO revision for this checkpoint')


def _config_from_checkpoint(payload, saved):
    # Validate identity and active behavior before discarding inactive historical options.
    historical = ('transfer_loss' not in saved and
                  payload.get('objective_id')==_HISTORICAL_OBJECTIVE_ID)
    pairwise = saved.get('training_objective')=='pairwise'
    if saved.get('training_objective')=='grouped-ppo':
        raise _historical_revision('Sequential grouped PPO was replaced by expert mixture PPO')
    experts = saved.get('training_objective')==EXPERT_OBJECTIVE
    teacher_actor = saved.get('actor_objective','hybrid')!='hybrid'
    expected_objective = TEACHER_OBJECTIVE if teacher_actor else PAIRWISE_OBJECTIVE if pairwise else OBJECTIVE
    if experts:
        expected_objective = EXPERT_OBJECTIVE
    replay_variant = saved.pop('replay_variant',payload.get('replay_variant'))
    if (saved.pop('objective',payload.get('objective'))!=expected_objective
            or (not (pairwise or teacher_actor or experts) and replay_variant!=REPLAY_VARIANT)
            or saved.pop('policy_arch',POLICY_ARCH)!=POLICY_ARCH):
        raise _historical_revision('Checkpoint belongs to a removed legacy training path')

    cross = saved.pop('cross_training','none')
    fresh = saved.pop('fresh_latent','auto')
    if fresh not in ('auto','generation') or (cross not in ('none','auto') and
            not ('transfer_loss' not in saved and cross=='posterior' and fresh=='generation')):
        raise _historical_revision('Checkpoint uses retired latent reassignment')

    fixed_options = {'latent_conditioning':'linear','permutation_mode':'fixed','mi_coef':0.,
                     'probability_floor':0.,'prior_mode':'off'}
    if any(saved.pop(key,value)!=value for key,value in fixed_options.items()):
        raise _historical_revision('Checkpoint uses a removed policy or training setting')
    for name in _REMOVED_CONFIG_FIELDS:
        saved.pop(name,None)
    unknown = set(saved)-set(Config.__dataclass_fields__)
    if unknown:
        raise ValueError(f'Unknown continuous checkpoint config fields: {sorted(unknown)}')
    saved.setdefault('transfer_teacher_normalization','raw')
    saved.setdefault('classifier_margin_schedule','fixed')
    saved.setdefault('teacher_score_transform','power')
    saved.setdefault('replay_temperature',1.)
    saved.setdefault('replay_selection','diverse')
    saved.setdefault('latent_dim',16)
    saved.setdefault('ppo_uniform_mix',.02 if saved.get('transfer_loss')=='relative' else .005)
    objective_id = payload.get('objective_id')
    hybrid_classifier = not pairwise and not teacher_actor and saved.get('transfer_teacher')=='classifier'
    if hybrid_classifier and objective_id not in (
            'hybrid-classifier-sampled-nll-v1','hybrid-classifier-verified-nll-v1'):
        raise _historical_revision('Hybrid classifier checkpoint predates per-step endpoint sampling')
    if teacher_actor and objective_id in ('teacher-nll-v1','teacher-nll-random-order-v1','teacher-ppo-v1'):
        raise _historical_revision('Teacher checkpoint uses the previous joint KL regularizer')
    if teacher_actor and objective_id in ('teacher-nll-v2','teacher-nll-random-order-v2'):
        raise _historical_revision('Teacher-NLL checkpoint predates per-step endpoint sampling')
    config = Config(**saved).validate()
    if (pairwise or teacher_actor or experts) and replay_variant!=config.replay_variant:
        raise ValueError('Checkpoint replay variant does not match its config')
    if teacher_actor and (payload.get('objective_id')!=config.trainer_objective_id
                          or payload.get('actor_objective')!=config.actor_objective):
        raise ValueError('Checkpoint actor objective does not match its config')
    if experts and objective_id!=config.trainer_objective_id:
        raise ValueError('Checkpoint expert PPO metadata does not match its config')
    if config.uses_sampled_teacher and payload.get('teacher_prior')!=config.teacher_prior:
        raise ValueError('Checkpoint teacher prior does not match its config')
    if payload.get('transfer_teacher',config.transfer_teacher)!=config.transfer_teacher:
        raise ValueError('Checkpoint teacher mode does not match its config')
    if payload.get('classifier_signal',config.classifier_signal)!=config.classifier_signal:
        raise ValueError('Checkpoint classifier signal does not match its config')
    if payload.get('objective_id') not in (None,config.trainer_objective_id) and not historical:
        raise _historical_revision('Checkpoint objective ID does not match conditional transfer')
    return config


def load_checkpoint(path, device='cpu'):
    try:
        payload = load_checkpoint_data(path,device)
    except (AttributeError,ImportError) as error:
        raise _historical_revision('Unsupported legacy checkpoint') from error
    architecture = payload.get('architecture_id',payload.get('architecture'))
    if architecture!=ARCHITECTURE:
        raise _historical_revision(f'Unsupported legacy architecture {architecture}')
    if payload.get('architecture',architecture)!=architecture:
        raise ValueError('Checkpoint architecture and architecture_id disagree')

    saved = dict(payload['config'])
    first_weight = payload['policy'].get('backbone.net.0.weight')
    if saved.pop('mlp_sharing',None)=='shared' or (first_weight is not None and first_weight.ndim==2):
        raise _historical_revision('Shared-MLP checkpoint')
    config = _config_from_checkpoint(payload,saved)
    if config.uses_fitness_scale:
        from conditional_transfer.scale import RecentFitnessScale
        scale = RecentFitnessScale(config)
        if 'recent_fitness_scale' not in payload:
            raise ValueError('Checkpoint is missing recent fitness scale state')
        scale.load_state_dict(payload['recent_fitness_scale'])
        payload['restored_fitness_scale'] = scale

    if 'posterior_population' in payload:
        payload.setdefault('population',payload['posterior_population'])
    if config.uses_replay_buffer:
        replay = payload.get('replay_buffer')
        if not isinstance(replay,dict) or 'population' not in payload:
            raise ValueError('Replay checkpoint is missing the candidate pool or population state')
        limits = ('pool_size','capacity','topk') if config.replay_selection=='diverse' else ('pool_size','capacity')
        if (replay.get('version')!=1 or replay.get('selection','diverse')!=config.replay_selection
                or any(replay.get(key)!=getattr(config,'replay_'+key) for key in limits)):
            raise ValueError('Replay checkpoint candidate pool does not match its config')

    policy = make_policy(config,payload['benchmark'].alphabet_size,device)
    policy.load_state_dict(payload['policy'],strict=True)
    conditional = config.training_objective=='conditional-transfer'
    if conditional and config.transfer_margin_schedule=='retained-mass' and config.replay_coef>0:
        from conditional_transfer.margin import RetainedMassMargin
        schedule = RetainedMassMargin(config)
        schedule.load_state_dict(payload.get('margin_schedule'))
        if 'counter' in payload and schedule.fe!=payload['counter'].queries:
            raise ValueError('Margin checkpoint FE does not match evaluation counter')
    if conditional and config.transfer_teacher=='classifier':
        if 'classifier_teacher' not in payload:
            raise ValueError('Checkpoint is missing classifier teacher state')
        if config.replay_coef>0:
            from conditional_transfer.classifier import ClassifierTeacher, PairwiseClassifierTeacher
            action_sizes = policy.action_sizes or (policy.alphabet_size,)*config.n
            classifier_type = (PairwiseClassifierTeacher if config.uses_acquisition_ppo or config.uses_variational_nll
                               else ClassifierTeacher)
            classifier = classifier_type(config,action_sizes,device)
            classifier.load_state_dict(payload['classifier_teacher'])
            if 'counter' in payload and classifier.past_fe!=payload['counter'].evaluations:
                raise ValueError('Classifier checkpoint history does not match objective evaluations')
            payload['restored_classifier'] = classifier
        elif payload['classifier_teacher'] is not None:
            raise ValueError('Checkpoint contains state for a disabled classifier teacher')
    elif 'classifier_teacher' in payload:
        raise ValueError('Empirical checkpoint contains classifier teacher state')
    payload['resolved_config'] = config
    payload['policy_metadata'] = policy_metadata(policy,config)
    return policy,payload
