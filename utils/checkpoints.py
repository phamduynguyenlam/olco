"""Strict policy checkpoint reconstruction with retired continuous-field migration."""
from .logging_utils import load_checkpoint_data
from .olco_utils import ARCHITECTURES,make_policy,policy_metadata

ARCHITECTURE=ARCHITECTURES['continuous-ar']
RETIRED_CONFIG_FIELDS = {'baseline',
 'beta_fixed',
 'beta_init',
 'beta_mode',
 'beta_penalty',
 'checkpoint',
 'dense_hidden',
 'diag_every',
 'diag_samples',
 'diag_structures',
 'gamma_fixed',
 'gamma_init',
 'gamma_mode',
 'gamma_penalty',
 'graph_edge_prob',
 'graph_entropy_coef',
 'graph_lr',
 'graph_mode',
 'graph_sparsity_coef',
 'legacy_encoding',
 'order_mode',
 'pervar_layers',
 'policy_mode',
 'posterior_dag_block_size',
 'posterior_dag_moves',
 'posterior_global_moves',
 'posterior_perm_moves',
 'ppo_clip',
 'ppo_minibatch_size',
 'ppo_reduction',
 'residual_bound',
 'sparse_bound',
 'sparse_hidden',
 'utility'}
RETIRED_ARCHITECTURES={'dag-residual-v1','dag-pervar-legacy-v2','dag-pervar-dense-v2'}


def load_checkpoint(path,device='cpu'):
    from main_olco import Config,OBJECTIVE_IDS
    try:
        payload=load_checkpoint_data(path,device)
    except (AttributeError,ImportError) as error:
        raise ValueError('Legacy/DAG checkpoint requires a historical OLCO revision') from error
    architecture=payload.get('architecture_id',payload.get('architecture'))
    if architecture in RETIRED_ARCHITECTURES:
        raise ValueError('DAG-latent checkpoints are no longer supported; use a historical OLCO revision')
    if architecture not in ARCHITECTURES.values():
        raise ValueError(f'Unsupported/legacy checkpoint architecture: {architecture}')
    if 'architecture' in payload and payload['architecture']!=architecture:
        raise ValueError('Checkpoint architecture and architecture_id disagree')
    saved=dict(payload['config'])
    old_mlp_sharing = saved.pop('mlp_sharing',None)
    for field in ('mode','optimizer','adam_state','cache','lookahead_bestof','instance_source'):
        saved.pop(field,None)
    if architecture==ARCHITECTURE:
        first_weight = payload['policy'].get('backbone.net.0.weight')
        if old_mlp_sharing=='shared' or (first_weight is not None and first_weight.ndim==2):
            raise ValueError('Shared-MLP checkpoint requires a historical OLCO revision')
        saved.setdefault('policy_arch','continuous-ar')
        for name in RETIRED_CONFIG_FIELDS:
            if name not in Config.__dataclass_fields__:
                saved.pop(name,None)
    if ARCHITECTURES.get(saved.get('policy_arch'))!=architecture:
        raise ValueError('Checkpoint policy_arch does not match its architecture')
    # Only known retired fields are ignored, only after verifying the architecture.
    # Original continuous training always used rank, even if config said raw.
    objective = saved.get('objective','rl-eda')
    if saved.get('replay_variant')=='conditional-transfer' and saved.get('cross_training')=='posterior':
        if 'transfer_loss' in saved or saved.get('fresh_latent','auto')!='generation':
            raise ValueError('Historical cross-latent conditional-transfer checkpoint requires its original OLCO revision')
        saved['cross_training'] = 'none'
    if objective=='diffusion-path-ratio':
        raise ValueError('diffusion-path-ratio checkpoints require a historical OLCO revision')
    if objective=='diffusion-weighted-elbo' and 'surrogate_clipping' not in saved:
        saved.pop('kl_reference',None)
    objective_id = payload.get('objective_id')
    if architecture==ARCHITECTURE and objective=='rl-eda' and objective_id is None and saved.get('reward') in (None,'raw'):
        saved['reward']='rank'
    unknown=set(saved)-set(Config.__dataclass_fields__)
    if unknown:
        label = {'ar':'AR','continuous-ar':'continuous','masked-diffusion':'diffusion'}[saved['policy_arch']]
        raise ValueError(f'Unknown {label} checkpoint config fields: {sorted(unknown)}')
    if saved.get('replay_variant')=='conditional-transfer':
        saved.setdefault('transfer_teacher_normalization','raw')
        saved.setdefault('replay_temperature',1.)
    saved.setdefault('replay_selection','diverse')
    config=Config(**saved).validate()
    historical_transfer = (config.replay_variant=='conditional-transfer' and 'transfer_loss' not in saved
                           and objective_id==OBJECTIVE_IDS.get(objective))
    if objective_id is not None and objective_id!=config.trainer_objective_id and not historical_transfer:
        raise ValueError('Checkpoint objective_id does not match its training objective')
    if config.replay_variant=='conditional-transfer' and config.transfer_loss=='relative':
        from conditional_transfer.scale import RecentFitnessScale
        scale = RecentFitnessScale(config)
        if 'recent_fitness_scale' not in payload:
            raise ValueError('Relative checkpoint is missing recent fitness scale state')
        scale.load_state_dict(payload['recent_fitness_scale'])
        payload['restored_fitness_scale'] = scale
    if config.uses_replay and config.replay_coef>0:
        replay = payload.get('replay_buffer')
        if not isinstance(replay,dict) or 'posterior_population' not in payload:
            raise ValueError('Replay checkpoint is missing the candidate pool or population state')
        limits = ('pool_size','capacity','topk') if config.replay_selection=='diverse' else ('pool_size','capacity')
        if (replay.get('version')!=1 or replay.get('selection','diverse')!=config.replay_selection
                or any(replay.get(key)!=getattr(config,'replay_'+key) for key in limits)):
            raise ValueError('Replay checkpoint candidate pool does not match its config')
    policy=make_policy(config,payload['benchmark'].alphabet_size,device)
    policy.load_state_dict(payload['policy'],strict=True)
    if config.objective=='prior-ppo':
        state = payload.get('online_prior')
        if config.prior_enabled:
            from .online_prior import OnlinePrior
            if not isinstance(state,dict) or state.get('round_id')!=payload.get('step'):
                raise ValueError('Prior checkpoint is missing online prior state for its population')
            prior = OnlinePrior(policy,config,device)
            prior.load_state_dict(state)
            payload['restored_prior'] = prior
        elif state is not None:
            raise ValueError('Disabled prior checkpoint unexpectedly contains online prior state')
    if config.latent_off and any(parameter.detach().count_nonzero().item() for parameter in policy.latent_parameters()):
        raise ValueError('Latent-off checkpoint must have zero latent parameters')
    payload['structural_distribution'],payload['resolved_config']=None,config
    payload['policy_metadata']=policy_metadata(policy,config)
    return policy,payload
