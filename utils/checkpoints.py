"""Population-boundary checkpoints for the two OLCO algorithms."""
from main_olco import Config
from conditional_transfer.classifier import ClassifierTeacher, PairwiseClassifierTeacher
from .logging_utils import load_checkpoint_data
from .olco_utils import ARCHITECTURE, make_policy


SCHEMA_VERSION = 2


def load_checkpoint(path, device='cpu'):
    try:
        payload = load_checkpoint_data(path,device)
    except (AttributeError,ImportError) as error:
        raise ValueError('Legacy OLCO checkpoint. Open it with the Git revision that produced it.') from error
    if payload.get('schema_version')!=SCHEMA_VERSION or payload.get('architecture_id')!=ARCHITECTURE:
        raise ValueError('Unsupported OLCO checkpoint schema. Use the Git revision that produced it.')
    saved = dict(payload['config'])
    # Retain historical pairs; future training uses no distance upper bound.
    saved.pop('kernel_radius',None)
    if (saved.get('algorithm')=='sequential-ct-nll' and saved.get('kernel_mode')!='evaluate'
            and 'sequential_kl_samples' not in saved):
        raise ValueError('Sequential checkpoint predates NLL-phase KL; resume with its original Git revision')
    if saved.get('algorithm')=='sequential-ct-nll' and 'sequential_nll_epochs' not in saved:
        saved['sequential_nll_epochs'] = saved['ppo_epochs']
    if 'profile_updates' in saved:
        saved.setdefault('debug',saved.pop('profile_updates'))
    # Preserve the margin semantics of older checkpoints instead of silently halving them.
    if 'margin_start_fraction' not in saved:
        saved.update(margin_start_fraction=.1,margin_end_fraction=.02,margin_floor=0.)
        if saved.get('algorithm','replay-ct-nll')=='replay-ct-nll':
            saved.setdefault('transfer_margin_schedule','fixed')
    try:
        config = Config(**saved).validate()
    except (KeyError,TypeError) as error:
        raise ValueError(f'Invalid checkpoint configuration: {error}') from error
    if payload.get('algorithm')!=config.algorithm:
        raise ValueError('Checkpoint algorithm does not match its configuration')
    policy = make_policy(config,payload['benchmark'].alphabet_size,device)
    policy.load_state_dict(payload['policy'])
    if config.algorithm in ('teacher-nll','classifier-ct-nll','sequential-ct-nll','acquisition-ppo','acquisition-nll'):
        classifier_type = PairwiseClassifierTeacher if config.classifier_type=='pairwise' else ClassifierTeacher
        action_sizes = policy.action_sizes or (policy.alphabet_size,)*config.n
        classifier = classifier_type(config,action_sizes,device)
        classifier.load_state_dict(payload['classifier_teacher'])
        if classifier.past_fe!=payload['counter'].evaluations:
            raise ValueError('Classifier history does not match checkpoint FE')
        payload['restored_classifier'] = classifier
    elif config.replay_coef and 'replay_buffer' not in payload:
        raise ValueError('Replay checkpoint is missing the evaluated archive')
    payload['resolved_config'] = config
    return policy,payload
