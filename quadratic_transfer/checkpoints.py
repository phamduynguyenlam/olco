"""Load QACT checkpoints written by the shared runner (schema 2)."""
from conditional_transfer.classifier import ClassifierTeacher, PairwiseClassifierTeacher
from utils.checkpoints import SCHEMA_VERSION
from utils.logging_utils import load_checkpoint_data
from utils.olco_utils import ARCHITECTURE, make_policy
from .config import METHOD, QACTConfig


def load_checkpoint(path, device='cpu'):
    payload = load_checkpoint_data(path,device)
    if payload.get('schema_version')!=SCHEMA_VERSION or payload.get('architecture_id')!=ARCHITECTURE:
        raise ValueError('Unsupported QACT checkpoint schema')
    if payload.get('algorithm')!=METHOD:
        raise ValueError('Not a QACT checkpoint; resume it with python run.py')
    try:
        config = QACTConfig(**payload['config']).validate()
    except (KeyError,TypeError) as error:
        raise ValueError(f'Invalid QACT checkpoint configuration: {error}') from error
    policy = make_policy(config,payload['benchmark'].alphabet_size,device)
    policy.load_state_dict(payload['policy'])
    classifier_type = PairwiseClassifierTeacher if config.classifier_type=='pairwise' else ClassifierTeacher
    classifier = classifier_type(config,policy.action_sizes or (policy.alphabet_size,)*config.n,device)
    classifier.load_state_dict(payload['classifier_teacher'])
    if classifier.past_fe!=payload['counter'].evaluations:
        raise ValueError('Classifier history does not match checkpoint FE')
    payload['restored_classifier'] = classifier
    payload['resolved_config'] = config
    return policy,payload
