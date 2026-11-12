import csv
import pytest
import torch
from bellman_archive import Config
from bellman_archive.runner import train
from utils.logging_utils import load_checkpoint_data
from environment import QUBO


def test_smoke_accounting_teachers_singleton_and_terminal_mirror(tmp_path, capsys):
    class Spy:
        alphabet_size, dimension, instance_id, instance_metadata = 2, 6, "spy", {}

        def __init__(self):
            self.evaluated = []

        def evaluate(self, X):
            self.evaluated.extend(tuple(x) for x in X.cpu().tolist())
            return X.sum(1).float()

    spy = Spy()
    out = tmp_path / "smoke"
    config = Config(n=6, budget=7, batch_size=3, teacher_samples=5, hidden=4, device="cpu", out=str(out), log_every=2)
    result = train(config, spy)
    assert result['fe'] == 7
    assert result['objective_evaluations'] == len(spy.evaluated) == len(set(spy.evaluated))
    assert result['unique_solutions'] == len(spy.evaluated)
    assert result['duplicates'] == 7 - len(spy.evaluated)
    assert result['generator_updates'] == 3 and result['gamma'] == 0
    assert (out / 'metrics.txt').read_text() == capsys.readouterr().out
    rows = list(csv.DictReader((out / 'metrics.csv').open()))
    assert len(rows) == 3 and rows[-1]['fe'] == '7'
    checkpoint = load_checkpoint_data(out / 'checkpoint.pt')
    assert checkpoint['version'] == 2 and checkpoint['format'] == 'bellman-archive'
    assert len(checkpoint['archive']) == len(spy.evaluated)
    assert checkpoint['t'] == 3
    assert checkpoint['transitions'][0]['teacher'] is not None
    assert checkpoint['transitions'][0]['teacher'].shape == (5, 6)
    assert checkpoint['transitions'][0]['weights'].shape == (3,)
    assert checkpoint['transitions'][-1]['weights'].tolist() == [1.]
    assert checkpoint['transitions'][-1]['teacher'] is None
    assert 'logbeta' not in checkpoint['transitions'][0]
    assert result['best'] == max(sum(x) for x in spy.evaluated)


def test_generated_qubo_and_gamma_zero(tmp_path):
    result = train(Config(n=4, budget=11, batch_size=5, updates=1, hidden=4, gamma=0,
                          device="cpu", out=str(tmp_path / 'qubo')))
    assert result['fe'] == 11 and result['gamma'] == 0 and result['teacher_loss'] == 0
    assert result['generator_updates'] == 3
    assert result['objective_evaluations'] <= 11


def test_duplicate_batch_and_exhaustion(tmp_path):
    result = train(Config(n=1, budget=20, batch_size=10, updates=1, hidden=4,
                          device="cpu", out=str(tmp_path / 'exhaustion')), QUBO(torch.ones(1, 1)))
    assert result['domain_exhausted'] and result['fe'] == 20
    assert result['objective_evaluations'] == 2
    assert result['duplicates'] == result['fe'] - 2
    assert result['gamma'] == 0


def test_generated_binary_nk(tmp_path):
    result = train(Config(problem='nk', n=4, epistasis=2, budget=5, batch_size=2,
                          updates=1, hidden=4, device='cpu', out=str(tmp_path / 'nk')))
    assert result['fe'] == 5 and result['generator_updates'] == 3


def test_frozen_teacher_successor_and_parent_training_context(tmp_path, monkeypatch):
    from bellman_archive.policy import ArchivePolicy
    events = []
    original = ArchivePolicy.distribution

    def observe(self, archive=(), progress=0.):
        events.append((tuple(archive), progress, torch.is_grad_enabled(),
                       self.head.bias.detach().clone()))
        return original(self, archive, progress)

    monkeypatch.setattr(ArchivePolicy, 'distribution', observe)
    result = train(Config(n=4, budget=6, batch_size=3, teacher_samples=7, hidden=4,
                          device='cpu', out=str(tmp_path / 'targets')))
    # Round 0: actions at S0, teacher at S1, training at S0, same frozen params.
    assert len(events) == 5
    assert events[0][0] == events[2][0] == ()
    assert events[1][0] and events[1][0] == events[3][0] == events[4][0]
    assert [e[1] for e in events] == [0., .5, 0., .5, .5]
    assert [e[2] for e in events] == [False, False, True, False, True]
    for event in events[1:3]:
        torch.testing.assert_close(events[0][3], event[3])
    torch.testing.assert_close(events[3][3], events[4][3])
    assert result['generator_updates'] == 2


@pytest.mark.parametrize('kwargs', [dict(problem='nk3'), dict(batch_size=0), dict(scale=0),
                                     dict(tau=-1), dict(gamma=1.1), dict(teacher_samples=0), dict(updates=50)])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs).validate()
