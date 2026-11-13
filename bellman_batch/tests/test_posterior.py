import itertools
import json
import pytest
import torch
from bellman_batch.posterior import GaussianQUBO
from bellman_batch.posterior_model import PosteriorModel, incumbent
from bellman_batch.posterior_sampling import uniform_unseen, real_batch, virtual_transition
from bellman_batch.posterior_loss import distribution_loss
from bellman_batch.run_posterior import PosteriorConfig
from bellman_batch.posterior_trainer import train
from bellman_batch.verify_posterior import verify
from utils.logging_utils import load_checkpoint_data


def test_gaussian_samples_reproduce_observations_and_complement_ties():
    torch.manual_seed(3)
    posterior = GaussianQUBO(4)
    X = torch.tensor(list(itertools.product((0, 1), repeat=4)))
    eta = posterior.sample()
    y = posterior.predict(X, eta)
    posterior.observe(X[:5], y[:5])
    posterior.observe(1-X[:5], y[:5])
    for _ in range(8):
        torch.testing.assert_close(posterior.predict(X[:5], posterior.sample()), y[:5], atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(posterior.U @ posterior.U.T, torch.eye(len(posterior.U), dtype=torch.double))
    with pytest.raises(ValueError, match='Inconsistent dependent'):
        posterior.observe(X[:1], y[:1]+1)


def test_gaussian_full_rank_and_float32_tolerance():
    p = GaussianQUBO(4)
    X = torch.tensor(list(itertools.product((0, 1), repeat=4)))
    y = p.predict(X, p.sample()).float()
    p.observe(X, y)
    assert len(p.U) == p.width
    torch.testing.assert_close(p.predict(X, p.sample()), y.double(), atol=.01, rtol=2e-5)


def test_uniform_unseen_near_exhaustion_and_bounded_proposal():
    archive = {x: 0. for x in itertools.product((0, 1), repeat=4)}
    del archive[(1, 1, 1, 1)]
    assert uniform_unseen(4, archive, 10) == [(1, 1, 1, 1)]
    class Collapsed:
        n = 4
        def sample(self, archive, gamma, count):
            return torch.zeros(count, 4, dtype=torch.long)
    points, rejected, attempts, fallback = real_batch(Collapsed(), archive, .9, 1, 0., 3)
    assert points == [(1, 1, 1, 1)] and (rejected, attempts, fallback) == (3, 3, 1)


def test_context_order_joint_probability_terminal_and_teacher_parent():
    torch.manual_seed(2)
    model = PosteriorModel(4, hidden=4, embedding=4)
    archive = {(1, 1, 1, 1): 1., (0, 0, 0, 0): 1.}
    assert incumbent(archive) == (0, 0, 0, 0)
    torch.testing.assert_close(model.context(archive, .9), model.context(dict(reversed(list(archive.items()))), .9))
    X = torch.tensor(list(itertools.product((0, 1), repeat=4)))
    torch.testing.assert_close(model.log_prob(X, archive, .9).exp().sum(), torch.tensor(1.))
    draws = model.sample(archive, .9, 2)
    loss, anchor, bootstrap = distribution_loss(model, archive, draws, .9)
    torch.testing.assert_close(loss, .1*anchor+.9*bootstrap)
    loss.backward()
    assert model.encoder[0].weight.grad is not None
    full = {tuple(x): 1. for x in X.tolist()}
    assert not model.sample(full, .9, 3).any()
    logs = model.log_prob(X, full, .9)
    assert logs[0] == 0 and torch.isneginf(logs[1:]).all()


@pytest.mark.parametrize('gamma', [0., .5, .9, .99, 1.])
def test_exact_finite_prior_fixture(gamma):
    result = verify(gamma)
    assert result['TV'] <= result['bound']+1e-12
    assert result['posterior_optima'] >= 2


def test_smoke_real_unique_virtual_zero_fe_terminal_gamma_and_checkpoint(tmp_path, capsys):
    out = tmp_path/'posterior'
    result = train(PosteriorConfig(n=4, budget=30, batch_size=4, hidden=4, embedding=4,
                    teacher_every=1, device='cpu', out=str(out)))
    assert result['fe'] == result['objective_evaluations'] == result['unique_solutions'] == 16
    assert result['reason'] == 'domain_exhausted' and result['duplicates'] == 0
    assert result['virtual_batches'] == 2*result['optimizer_steps'] == 4
    assert result['teacher_copies'] == 2 and result['gamma'] == .9
    assert (out/'metrics.txt').read_text() == capsys.readouterr().out
    cp = load_checkpoint_data(out/'checkpoint.pt')
    assert len(cp['archive']) == 16 and cp['posterior']['U'].shape[0] == 7
    assert result['best_solution'] == list(incumbent(cp['archive']))


def test_partial_budget_is_not_bellman_boundary(tmp_path):
    result = train(PosteriorConfig(n=4, budget=13, batch_size=10, hidden=4, embedding=4,
                    device='cpu', out=str(tmp_path/'partial')))
    assert result['fe'] == 13 and result['gamma'] == .9
    assert result['teacher_nll'] > 0 and result['reason'] == 'budget_exhausted'


def test_virtual_trajectory_uses_one_function():
    p = GaussianQUBO(4)
    root = {(0, 0, 0, 0): 1.}
    p.observe(list(root), list(root.values()))
    eta = p.sample()
    successor = virtual_transition(root, p, eta, 3)
    final = virtual_transition(successor, p, eta, 3)
    points = list(final)
    torch.testing.assert_close(p.predict(points, eta), torch.tensor(list(final.values()), dtype=torch.double))


def test_virtual_branch_never_calls_real_oracle(tmp_path):
    class Spy:
        dimension, alphabet_size, instance_id, instance_metadata = 4, 2, 'constant-qubo', {}
        def __init__(self):
            self.calls = []
        @property
        def Q(self):
            raise AssertionError('Inference must not inspect oracle coefficients')
        def evaluate(self, X):
            self.calls.append(X.cpu().clone())
            return torch.full((len(X),), -4., device=X.device)
    oracle = Spy()
    summary = train(PosteriorConfig(n=4, budget=15, batch_size=4, hidden=4, embedding=4,
                    device='cpu', out=str(tmp_path/'spy')), oracle)
    assert [len(X) for X in oracle.calls] == [10, 4, 1]
    assert summary['fe'] == 15 and summary['virtual_batches'] == 4
    evaluated = [tuple(row) for X in oracle.calls for row in X.tolist()]
    assert summary['best_solution'] == list(min(evaluated))
