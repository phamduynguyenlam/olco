import torch
from torch import nn

from conditional_transfer.trainer import train_sequential_nll
from main_olco import Config
from main_olco import parser
from utils.olco_utils import make_policy, policy_metadata


class _IndependentPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(2, 2))

    def action_logits(self, solutions, _):
        return self.logits.unsqueeze(0).expand(len(solutions), -1, -1)

    def log_prob(self, solutions, latent):
        log_probs = self.action_logits(solutions, latent).log_softmax(-1)
        return log_probs.gather(-1, solutions.unsqueeze(-1)).squeeze(-1).sum(-1)


class _Panel:
    pool = torch.tensor([[1, 1]])

    def sample_indices(self, count, _):
        return torch.zeros((1, count), dtype=torch.long)


def _run_nll_phase(kl_coef, nll_epochs=8):
    policy = _IndependentPolicy()
    config = Config(algorithm='sequential-ct-nll', n=2, ppo_epochs=8,
                    sequential_nll_epochs=nll_epochs,
                    transfer_samples=1, ppo_kl_coef=kl_coef, lr=.05).validate()
    reg_solutions = torch.tensor([[0, 0], [1, 0]])
    reg_latent = torch.empty(2, 0)
    with torch.no_grad():
        reg_old_logs = policy.action_logits(reg_solutions, reg_latent).log_softmax(-1).clone()
    frozen_logs = reg_old_logs.clone()
    updates, metrics = train_sequential_nll(
        policy, torch.optim.Adam(policy.parameters(), lr=config.lr), _Panel(), config,
        torch.Generator().manual_seed(7), reg_solutions, reg_old_logs)
    assert torch.equal(reg_old_logs, frozen_logs)
    return updates, metrics


def test_sequential_nll_uses_frozen_post_ppo_prefix_kl():
    _, unregularized = _run_nll_phase(0.)
    _, regularized = _run_nll_phase(20.)

    assert regularized['sequential_kl_samples'] == 2
    assert regularized['sequential_nll_kl_before'] == 0.
    assert regularized['sequential_nll_kl_after'] < unregularized['sequential_nll_kl_after']
    assert regularized['sequential_nll_kl_penalty'] == (
        20. * regularized['sequential_nll_kl_after'])


def test_sequential_nll_epochs_are_independent_and_default_to_twenty():
    default_config = Config(algorithm='sequential-ct-nll', n=2, ppo_epochs=7)
    assert default_config.sequential_nll_epochs == 20

    args = parser().parse_args([
        '--algorithm', 'sequential-ct-nll', '--ppo-epochs', '8',
        '--sequential-nll-epochs', '3', '--n', '2',
    ])
    config = Config(**vars(args)).validate()
    updates, _ = _run_nll_phase(20., nll_epochs=config.sequential_nll_epochs)
    assert config.ppo_epochs == 8
    assert updates == config.sequential_nll_epochs == 3


def test_sequential_kl_samples_default_and_metadata():
    config = Config(algorithm='sequential-ct-nll', n=2).validate()
    model = make_policy(config, alphabet_size=2)
    assert config.sequential_nll_epochs == 20
    assert config.sequential_kl_samples == 10
    assert config.teacher_score_power == 5.
    assert policy_metadata(model, config)['nll_phase_kl'] == 'frozen-post-ppo-sampled-prefixes'


def test_sequential_teacher_score_power_default_is_scoped_to_algorithm():
    sequential = Config(algorithm='sequential-ct-nll')
    classifier = Config(algorithm='classifier-ct-nll')
    assert sequential.teacher_score_power == 5.
    assert Config(algorithm='sequential-ct-nll', teacher_score_power=7.).teacher_score_power == 7.
    assert classifier.teacher_score_power == 10.
