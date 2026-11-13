import itertools
import pytest
import torch
from bellman_batch.policy import Actor


def test_teacher_forcing_matches_step_and_masks_future():
    torch.manual_seed(12)
    actor = Actor(4, hidden=7)
    orders = torch.tensor([[2, 0, 3, 1], [1, 3, 0, 2]])
    X = torch.tensor([[1, 0, 0, 1], [1, 1, 0, 0]])
    S = torch.randn(10)
    all_logits = actor.action_logits(X, S, orders)
    prefix = torch.zeros(2, 4)
    for j in range(4):
        variables = orders[:, j]
        step = actor.forward_step(prefix, S, variables)
        torch.testing.assert_close(step, all_logits[:, j], atol=1e-6, rtol=1e-5)
        prefix.scatter_(1, variables[:, None], X.gather(1, variables[:, None]).float()*2-1)
    changed = X.clone()
    changed.scatter_(1, orders[:, 0:1], 1-X.gather(1, orders[:, 0:1]))
    # The first prediction cannot see any sampled bit, including its own value.
    torch.testing.assert_close(actor.action_logits(changed, S, orders)[:, 0], all_logits[:, 0])


def test_enumerated_normalization_and_sample_frequency():
    torch.manual_seed(3)
    torch.set_num_threads(1)
    actor = Actor(3, 5, 1)
    S = torch.zeros(8)
    X = torch.tensor(list(itertools.product((0, 1), repeat=3)))
    order = torch.tensor([2, 0, 1])
    orders = order.expand(8, -1)
    logs = actor.action_logits(X, S, orders).log_softmax(-1)
    p = logs.gather(2, X.gather(1, orders).unsqueeze(-1)).squeeze(-1).sum(1).exp()
    torch.testing.assert_close(p.sum(), torch.tensor(1.))
    draws = actor.sample(S, order.expand(6000, -1), 6000)
    ids = (draws*torch.tensor([4, 2, 1])).sum(1)
    empirical = torch.bincount(ids, minlength=8).float()/len(draws)
    assert (empirical-p.detach()).abs().max() < .025
    assert set(actor.state_dict()) == {f'layers.{i}.{k}' for i in range(2) for k in ['weight', 'bias']}


def test_invalid_orders():
    actor = Actor(2)
    with pytest.raises(ValueError, match='permutation'):
        actor.sample(torch.zeros(6), torch.tensor([[0, 0]]), 1)
