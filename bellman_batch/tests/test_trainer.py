import csv
import math
import pytest
import torch
from bellman_batch import Config
from bellman_batch.trainer import train
from utils.logging_utils import load_checkpoint_data


class SpyBenchmark:
    alphabet_size = 2
    instance_id = 'spy'
    instance_metadata = {}

    def __init__(self, n):
        self.dimension = n
        self.calls = []

    def evaluate(self, X):
        self.calls.append(X.detach().cpu().clone())
        return X.sum(1).float()


@pytest.mark.parametrize('cache', [False, True])
def test_budget_cache_replay_telescoping_checkpoint_and_mirror(tmp_path, capsys, cache):
    benchmark = SpyBenchmark(3)
    out = tmp_path / 'run'
    result = train(Config(n=3, budget=31, actor_hidden=4, actor_layers=1, actor_epochs=3,
                          critic_steps=2, critic_min_buffer=2, buffer_size=2, critic_batch_size=2,
                          cache=cache, device='cpu', log_every=2, out=str(out)), benchmark)
    assert result['fe'] == 31 and result['budget_exhausted']
    assert result['actor_updates'] == 9 and result['critic_updates'] == 4
    assert result['buffer_entries'] == 2
    assert (out/'metrics.txt').read_text() == capsys.readouterr().out
    rows = list(csv.DictReader((out/'metrics.csv').open()))
    assert [int(r['fe']) for r in rows] == [10, 20, 30, 31]
    assert [r['phase'] for r in rows] == ['init', 'train', 'train', 'train']
    rewards = sum(float(r['batch_improvement']) for r in rows)
    assert rewards == pytest.approx((result['best']-result['b0'])/result['s0'])
    assert result['cumulative_improvement'] == pytest.approx(rewards)
    if not cache:
        assert [len(x) for x in benchmark.calls] == [10, 10, 10, 1]
    assert sum(map(len, benchmark.calls)) == result['objective_evaluations']
    cp = load_checkpoint_data(out/'checkpoint.pt')
    assert cp['format'] == 'bellman-rank-ac' and cp['version'] == 1
    assert len(cp['archive']['queries']) == 31
    assert len(cp['archive']['distinct']) == result['unique_solutions']
    assert cp['last_batch']['ranks'].tolist() == [0.]
    assert cp['last_batch']['weights'][0] == cp['last_batch']['advantage']
    assert cp['last_batch']['next_state'][-1] == 0
    assert cp['last_batch']['td_target'].item() == pytest.approx(float(rows[-1]['batch_improvement']))
    assert all(not x.requires_grad for r in cp['buffer'] for x in [r['state'], r['next_state']])
    assert len(cp['actor_optimizer']['state']) == len(list(cp['actor'].keys()))


def test_advantage_weights_frozen_before_critic_and_across_actor_epochs(tmp_path, monkeypatch):
    import bellman_batch.trainer as trainer
    recorded = []
    original = trainer.actor_loss

    def observe(actor, X, S, orders, old_logs, weights, *args):
        recorded.append((weights.clone(), old_logs.clone(), orders.clone(), torch.is_grad_enabled()))
        assert not weights.requires_grad and not old_logs.requires_grad
        return original(actor, X, S, orders, old_logs, weights, *args)

    monkeypatch.setattr(trainer, 'actor_loss', observe)
    train(Config(n=3, budget=20, actor_hidden=4, actor_epochs=3, critic_min_buffer=1,
                 device='cpu', out=str(tmp_path/'frozen')), SpyBenchmark(3))
    assert len(recorded) == 4  # three gradient epochs and final diagnostics
    for weights, old, orders, _ in recorded:
        torch.testing.assert_close(weights, recorded[0][0])
        torch.testing.assert_close(old, recorded[0][1])
        torch.testing.assert_close(orders, recorded[0][2])
    assert [r[-1] for r in recorded] == [True, True, True, False]


@pytest.mark.parametrize('budget,problem', [(10, 'qubo'), (23, 'qubo'), (23, 'nk')])
def test_generated_binary_smoke(tmp_path, budget, problem):
    result = train(Config(problem=problem, n=4, epistasis=2, budget=budget,
                          actor_hidden=4, actor_epochs=1, device='cpu', out=str(tmp_path/'smoke')))
    assert result['fe'] == budget
    assert result['actor_updates'] == math.ceil((budget-10)/10)
    assert result['cumulative_improvement'] == pytest.approx(result['normalized_total_improvement'])


@pytest.mark.parametrize('kwargs', [dict(problem='nk3'), dict(budget=9), dict(top_k=0),
    dict(target_tau=0), dict(ppo_clip=1), dict(actor_epochs=0), dict(critic_min_buffer=65),
    dict(rank_coef=-1), dict(actor_lr=float('nan'))])
def test_validation(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs).validate()
