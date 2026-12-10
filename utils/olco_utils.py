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
    hybrid = config.algorithm in ('classifier-ct-nll','sequential-ct-nll')
    result = dict(architecture_id=ARCHITECTURE,policy_arch='continuous-ar',
        algorithm=config.algorithm,objective=config.algorithm,
        objective_id=config.algorithm+('-v3' if config.algorithm=='sequential-ct-nll' else '-v2'),
        parameter_count=policy.parameter_counts()['total'],action_sizes=policy.action_sizes,
        ratio_scope='per-variable' if replay or hybrid else 'none',kl_direction='behavior||live',
        kl_reduction='mean-variables-mean-batch' if replay or hybrid else 'sum-variables-mean-batch',
        nll_reduction='mean-variables-mean-endpoints' if replay or hybrid else 'sum-variables-mean-endpoints',
        improvement_convention='>' if replay or config.classifier_type=='threshold' else '>=',
        effective_reward=config.reward if replay or hybrid else 'classifier-teacher',
        effective_baseline='none',
        warmup_kl_reduction='mean-variables-mean-batch' if not replay and config.teacher_warmup_actor=='fresh-ppo' else None,
        order='fixed-natural',effective_latent_dim=config.latent_dim)
    if replay:
        result.update(training_latent=config.cross_training,
                      ratio_reference='generation',kl_reference='generation',
                      replay_latent=('uniform-training-batch-per-endpoint-per-step'
                                     if config.replay_latent_sampling=='uniform-batch' else
                                     'training-anchor' if config.cross_training=='prior' else 'generation-anchor'))
    if hybrid:
        result.update(teacher_target='behavior-times-exp-beta-classifier',
                      teacher_panel='frozen-behavior-per-population',
                      teacher_endpoint_sampling='with-replacement-each-adam-step',
                      fresh_actor='per-variable-ppo',
                      kl_scope='once-on-fresh-generation-prefixes')
    if config.algorithm=='sequential-ct-nll':
        result.update(training_phases='ppo-then-nll',teacher_source=config.sequential_teacher,
                      teacher_proposal_snapshot='post-ppo',
                      nll_phase_kl='frozen-post-ppo-sampled-prefixes',
                      teacher_target=('post-ppo-times-classifier-score' if config.sequential_teacher=='classifier'
                                      else 'post-ppo-restricted-to-known-nondecreasing-fitness'))
        if config.latent_dim:
            result.update(teacher_panel_latent='fresh-gaussian-per-candidate',
                          teacher_endpoint_latent=('generation-anchor' if config.sequential_latent=='anchor'
                                                   else 'panel-candidate'),
                          nll_phase_kl_latent='fresh-gaussian-per-prefix-sample')
        if config.teacher_prior_temperature!=1:
            tau = f'{config.teacher_prior_temperature:g}'
            result.update(teacher_target=(f'(post-ppo-times-classifier-score)^{tau}'
                                          if config.sequential_teacher=='classifier'
                                          else f'post-ppo^{tau}-restricted-to-known-nondecreasing-fitness'),
                          teacher_weight=f'score^{tau}*post-ppo^({tau}-1), self-normalized per anchor')
    return result
