import csv
from copy import deepcopy

import pytest
import torch

from conditional_transfer.strategy import ConditionalOLCO
from conditional_transfer.trainer import train_pairwise
from environment.runner import train
from main_olco import Config
from utils.checkpoints import load_checkpoint


def test_joint_pairwise_loss_matches_fitness_gap():
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0., dtype=torch.double))

        def log_prob(self, X, Z):
            return X.sum(dim=1)*self.weight

    policy = Toy()
    behavior = deepcopy(policy)
    optimizer = torch.optim.SGD(policy.parameters(), lr=.1)
    X = torch.tensor([[0, 0], [1, 0], [1, 1]])
    config = Config(training_objective='pairwise', ppo_epochs=1, transfer_eta=.5)
    updates, metrics = train_pairwise(policy, behavior, optimizer, X, torch.tensor([1., 3., 5.]),
                                      2., 'fixed', (), torch.Generator(), config)
    assert updates == 1
    assert metrics['pairwise_loss_before'] == pytest.approx(.5)
    assert policy.weight.item() == pytest.approx(.2)
    assert metrics['pairwise_loss_after'] == pytest.approx(.18)
    assert behavior.weight.grad is None
    assert behavior.weight.item() == 0


@pytest.mark.parametrize('source, archive_counts, updates', [
    ('fresh', [0, 0, 0], 4),
    ('fresh-replay', [0, 5, 1], 6),
])
def test_pairwise_runner_partial_budget_and_checkpoint(tmp_path, source, archive_counts, updates):
    out = tmp_path/'pairwise'
    config = Config(training_objective='pairwise', pairwise_source=source, n=4, epistasis=1,
                    budget=11, batch_size=5, hidden=5, embedding_dim=3, ppo_epochs=2,
                    replay_coef=0, fresh_ppo_coef=0, out=str(out), device='cpu').validate()
    summary = train(config)
    assert summary['fe'] == summary['objective_evaluations'] == 11
    assert summary['generator_updates'] == updates
    assert summary['objective_id'] == 'pairwise-policy-improvement-v1'
    with (out/'metrics.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row['pairwise_fresh_pairs']) for row in rows] == [10, 10, 0]
    assert [int(row['pairwise_replay_pairs']) for row in rows] == archive_counts
    assert all(not row['kl'] for row in rows)
    policy,payload = load_checkpoint(out/'checkpoint.pt')
    strategy = ConditionalOLCO(config,policy.alphabet_size,'cpu')
    strategy.load_round_state(payload)
    assert strategy.generator_updates == updates and strategy.population == 3
    assert len(strategy.fitness_scale.values) == 11
    assert ('replay_buffer' in payload) == (source=='fresh-replay')


def test_pairwise_requires_unconditional_joint_policy():
    with pytest.raises(ValueError, match='--latent-dim 0'):
        Config(training_objective='pairwise', latent_dim=16).validate()
