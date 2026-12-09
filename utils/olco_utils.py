"""Create the same packed per-variable autoregressive policy for both actors."""
from .continuous_policy import ContinuousARPolicy

ARCHITECTURE = 'continuous-ar-v1'


def make_policy(config, alphabet_size, device='cpu'):
    sizes = None
    if config.problem=='nasbench101':
        from benchmarks.nasbench101 import ACTION_SIZES
        sizes = ACTION_SIZES
    elif config.problem=='nk3':
        sizes = (alphabet_size,)*config.n
    elif alphabet_size!=2:
        raise ValueError('This benchmark requires binary actions')
    return ContinuousARPolicy(config.n,config.latent_dim,config.hidden,config.layers,
        config.embedding_dim,uniform_mix=config.ppo_uniform_mix,conditioning_seed=config.seed,
        action_sizes=sizes).to(device)


def policy_metadata(policy, config):
    replay = config.algorithm=='replay-ct-nll'
    result = dict(architecture_id=ARCHITECTURE,policy_arch='continuous-ar',
        algorithm=config.algorithm,objective=config.algorithm,objective_id=config.algorithm+'-v2',
        parameter_count=policy.parameter_counts()['total'],action_sizes=policy.action_sizes,
        ratio_scope='per-variable' if replay else 'none',kl_direction='behavior||live',
        kl_reduction='mean-variables-mean-batch' if replay else 'sum-variables-mean-batch',
        nll_reduction='mean-variables-mean-endpoints' if replay else 'sum-variables-mean-endpoints',
        improvement_convention='>' if replay or config.classifier_type=='threshold' else '>=',
        effective_reward=config.reward if replay else 'classifier-teacher',
        effective_baseline='none',
        warmup_kl_reduction='mean-variables-mean-batch' if not replay and config.teacher_warmup_actor=='fresh-ppo' else None,
        order='fixed-natural',effective_latent_dim=config.latent_dim)
    if replay:
        result.update(training_latent=config.cross_training,
                      ratio_reference='generation',kl_reference='generation',
                      replay_latent=('uniform-training-batch-per-endpoint-per-step'
                                     if config.replay_latent_sampling=='uniform-batch' else
                                     'training-anchor' if config.cross_training=='prior' else 'generation-anchor'))
    return result
