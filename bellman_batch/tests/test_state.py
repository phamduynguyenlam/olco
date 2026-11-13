import pytest
import torch
from bellman_batch.state import ArchiveState


def test_distinct_topk_initial_scale_and_state():
    state = ArchiveState(2, top_k=2)
    X = torch.tensor([[0, 0], [1, 0], [1, 0], [1, 1]])
    y = torch.tensor([-2., 2., 2., 0.])
    state.initialize(X, y)
    assert len(state.queries) == 4 and len(state.distinct) == 3
    assert state.b0 == 2
    assert state.s0 == pytest.approx(y.double().std(unbiased=False).item())
    S = state.tensor(20, 20)
    torch.testing.assert_close(S, torch.tensor([1., 0., 1., .5, 0., 1.]))
    state.add(torch.tensor([[0, 1]]), torch.tensor([6.]))
    next_S = state.tensor(0, 20)
    torch.testing.assert_close(next_S[:2], torch.tensor([0., 1.]))
    assert next_S[-1] == 0
    assert next_S[-2].item() == pytest.approx(4/state.s0)


def test_constant_initial_fitness_floor():
    state = ArchiveState(2)
    state.initialize(torch.zeros(10, 2), torch.full((10,), -10.))
    assert state.s0 == 1 and state.b0 == -10
    assert state.tensor(0, 0)[-1] == 0
