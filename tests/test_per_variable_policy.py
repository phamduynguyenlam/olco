import hashlib
import json
from pathlib import Path

import pytest
import torch

from main_olco import Config
from utils.diagnostics import correction_metrics, exact_expected_reward, flat_gradient, search_space
from utils.estimators import ReinforceEstimator, RolloutBatch, graph_policy_loss
from utils.olco_utils import DAGResidualPolicy, make_policy, policy_metadata
from utils.per_variable_layers import VariableWiseLinear
from utils.per_variable_policy import PerVariableDAGPolicy, PerVariableMLP
from utils.structure_utils import StructuralLatentDistribution, Structures, enumerate_structures
from environment import QUBO, NK


def test_target_specific_linear_and_gradient_isolation():
    layer = VariableWiseLinear(4, 3, 2).double()
    x = torch.randn(5, 4, 3, dtype=torch.float64)
    output = layer.forward_all(x)
    variables = torch.tensor([3, 1, 0, 2, 1])
    selected = x[torch.arange(5), variables]
    torch.testing.assert_close(layer.forward_step(selected, variables), output[torch.arange(5), variables])
    expected = selected[0] @ layer.weight[3] + layer.bias[3]
    torch.testing.assert_close(output[0, 3], expected)
    layer.forward_step(torch.ones(2, 3, dtype=torch.float64), torch.tensor([2, 2])).sum().backward()
    assert layer.weight.grad[2].abs().sum() > 0
    assert layer.weight.grad[[0, 1, 3]].count_nonzero() == 0
    assert layer.bias.grad[[0, 1, 3]].count_nonzero() == 0
    layer.zero_grad()
    output[:, 2].sum().backward()
    assert layer.weight.grad[2].abs().sum() > 0
    assert layer.weight.grad[[0, 1, 3]].count_nonzero() == 0
    assert layer.weight.abs().max() <= 1 / 3**.5
    assert not torch.equal(layer.weight[0], layer.weight[1])
    with pytest.raises(ValueError, match="variable IDs"):
        layer.forward_step(selected, torch.full((5,), 4))


@pytest.mark.parametrize("encoding", ["masked", "matched-v1"])
@pytest.mark.parametrize("d", [2, 3])
def test_mlp_step_all_encoding_and_target_gradients(encoding, d):
    model = PerVariableMLP(4, d, 5, 2, encoding, 3).double()
    X = torch.randint(d, (7, 4))
    masks = torch.rand(7, 4, 4) < .5
    variables = torch.tensor([2, 0, 3, 1, 2, 2, 0])
    all_output = model.forward_all(X, masks)
    rows = torch.arange(len(X))
    step = model.forward_step(X, masks[rows, variables], variables)
    torch.testing.assert_close(step, all_output[rows, variables], atol=1e-12, rtol=1e-12)
    model.forward_step(X, torch.ones_like(X, dtype=torch.bool), torch.full((7,), 2)).sum().backward()
    for layer in [*model.layers, model.output]:
        assert layer.weight.grad[[0, 1, 3]].count_nonzero() == 0
        assert layer.bias.grad[[0, 1, 3]].count_nonzero() == 0
    zero = torch.zeros(1, 4, dtype=torch.long)
    visible = torch.ones(1, 4, dtype=torch.bool)
    encoded = model.encode(zero, visible, torch.tensor([1]))
    absent = model.encode(zero, ~visible, torch.tensor([1]))
    assert not torch.equal(encoded, absent)
    if encoding == "masked" and d == 2:
        torch.testing.assert_close(encoded, -torch.ones_like(encoded))
        assert absent.count_nonzero() == 0


@pytest.mark.parametrize("arch", ["pervar-dag", "pervar-legacy"])
@pytest.mark.parametrize("mode", ["hybrid", "dense-only", "sparse-only"])
@pytest.mark.parametrize("d", [2, 3])
def test_pervar_normalization_sampling_and_chunking(arch, mode, d):
    policy = PerVariableDAGPolicy(3, d, policy_arch=arch, policy_mode=mode,
                                 hidden=4, layers=1, embedding_dim=2,
                                 dense_hidden=4, sparse_hidden=3, pervar_layers=1).double()
    prior = StructuralLatentDistribution(3, edge_prob=.4)
    bank = prior.sample(3)
    X = search_space(3, d)
    matrix = policy.log_prob_matrix(X, bank, chunk_size=7)
    torch.testing.assert_close(matrix.exp().sum(0), torch.ones(3, dtype=torch.float64))
    for column in range(3):
        repeated = bank[torch.full((len(X),), column)]
        torch.testing.assert_close(matrix[:, column], policy.log_prob(X, repeated))
    matrix.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.parameters())
    contexts = prior.sample(12)
    samples, logs = policy.sample(contexts, return_action_log_probs=True)
    assert samples.dtype == torch.long and samples.min() >= 0 and samples.max() < d
    torch.testing.assert_close(logs, policy.action_log_probs(samples, contexts), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(logs.sum(1), policy.log_prob(samples, contexts))
    probabilities = policy.action_logits(samples, contexts).softmax(-1)
    torch.testing.assert_close(probabilities.sum(-1), torch.ones_like(logs))


@pytest.mark.parametrize("arch", ["pervar-dag", "pervar-legacy"])
@pytest.mark.parametrize("d", [2, 3])
def test_visibility_and_natural_target_order(arch, d):
    p = PerVariableDAGPolicy(4, d, policy_arch=arch, hidden=4, layers=1,
                             dense_hidden=4, sparse_hidden=3, pervar_layers=1)
    u = StructuralLatentDistribution(4, edge_prob=.5).sample(6)
    X = torch.randint(d, (6, 4))
    all_logits = p.action_logits(X, u)
    ranks = u.permutation.argsort(1)
    for position in range(4):
        variable = u.permutation[:, position]
        prefix = ranks < position
        parents = u.adjacency[torch.arange(6), :, variable] & prefix
        torch.testing.assert_close(all_logits[:, position], p.conditional_logits(X, parents, prefix, variable))
        changed = torch.where(prefix, X, (X+1) % d)
        torch.testing.assert_close(all_logits[:, position], p.conditional_logits(changed, parents, prefix, variable))
        changed_nonparents = torch.where(parents, X, (X+1) % d)
        torch.testing.assert_close(p.sparse(X, parents, variable), p.sparse(changed_nonparents, parents, variable))
    # Make each target's logits distinguishable even with no visible inputs.
    for branch in (p.dense, p.sparse):
        for layer in [*branch.layers, branch.output]:
            layer.weight.data.zero_()
            layer.bias.data.zero_()
    p.dense.output.bias.data[:, 0] = torch.arange(4.)
    raw = p.dense.forward_all(X, torch.zeros(6, 4, 4, dtype=torch.bool))
    torch.testing.assert_close(raw[:, :, 0], torch.arange(4.).expand(6, -1))


@pytest.mark.parametrize("mode,counts", [
    ("hybrid", {"dense": 389376, "sparse": 143616, "gate": 128, "total": 533120}),
    ("dense-only", {"dense": 389376, "sparse": 0, "gate": 0, "total": 389376}),
    ("sparse-only", {"dense": 0, "sparse": 143616, "gate": 0, "total": 143616}),
])
def test_exact_pvdag_parameter_counts(mode, counts):
    p = make_policy(Config(n=128, policy_mode=mode), 2)
    assert p.parameter_counts() == counts
    assert sum(parameter.numel() for parameter in p.parameters()) == counts["total"]
    assert (p.dense is None) == (mode == "sparse-only")
    assert (p.sparse is None) == (mode == "dense-only")
    if mode != "hybrid":
        assert p.gamma_logits is None


def test_dense_logits_unbounded_sparse_correction_bounded_and_gate_gradients():
    p = PerVariableDAGPolicy(4, dense_hidden=4, sparse_hidden=3, pervar_layers=1)
    torch.testing.assert_close(p.gamma, torch.full((4,), .5))
    u = StructuralLatentDistribution(4, edge_prob=.5).sample(8)
    X = p.sample(u)
    ReinforceEstimator().estimate(p, RolloutBatch(X, u, torch.linspace(-2, 2, 8)), Config(n=4)).loss.backward()
    for name in ("dense", "sparse", "gamma"):
        assert sum(parameter.grad.abs().sum() for parameter in p.parameter_groups()[name] if parameter.grad is not None) > 0
    ids = [id(parameter) for group in p.parameter_groups().values() for parameter in group]
    assert len(ids) == len(set(ids))
    with torch.no_grad():
        p.dense.output.weight.zero_()
        p.dense.output.bias[:, 0] = 10
        p.dense.output.bias[:, 1] = -10
        p.sparse.output.weight.zero_()
        p.sparse.output.bias[:, 0] = 100
        p.sparse.output.bias[:, 1] = -100
    dense, sparse = p.branch_logits(X, u)
    assert dense.abs().max() == 10 and sparse.abs().max() == 100
    correction = p.gamma[None, :, None] * p.sparse_bound * sparse.tanh()
    assert correction.abs().max() <= p.sparse_bound
    metric = correction_metrics(p, X, u)
    centered_dense = dense-dense.mean(-1, keepdim=True)
    centered_correction = correction-correction.mean(-1, keepdim=True)
    expected = centered_correction.norm(dim=-1).mean() / centered_dense.norm(dim=-1).mean()
    assert metric["correction_to_dense_ratio"] == pytest.approx(expected.item())
    # A sparse-only policy uses raw, unbounded sparse logits.
    sparse_only = PerVariableDAGPolicy(4, policy_mode="sparse-only")
    sparse_only.sparse.output.weight.data.zero_()
    sparse_only.sparse.output.bias.data.fill_(12.)
    assert sparse_only.action_logits(X, u).min() == 12.


@pytest.mark.parametrize("mode", ["learned", "fixed", "zero"])
def test_gamma_modes_and_architecture_specific_regularization(mode):
    p = PerVariableDAGPolicy(3, gamma_mode=mode, gamma_fixed=.3)
    config = Config(n=3, gamma_penalty=.6, beta_penalty=.9)
    penalty = p.gate_regularization(config)
    if mode == "learned":
        penalty.backward()
        torch.testing.assert_close(p.gamma_logits.grad, .6*p.gamma.detach()*(1-p.gamma.detach()))
    elif mode == "fixed":
        torch.testing.assert_close(p.gamma, torch.full((3,), .3))
        assert p.gamma_logits is None
    else:
        u = StructuralLatentDistribution(3).sample(3)
        X = p.sample(u)
        dense, _ = p.branch_logits(X, u)
        torch.testing.assert_close(p.action_logits(X, u), dense.gather(1, u.permutation[:, :, None].expand(-1, -1, 2)))
        p.log_prob(X, u).sum().backward()
        assert all(parameter.grad is None or parameter.grad.count_nonzero() == 0 for parameter in p.sparse.parameters())
        assert correction_metrics(p, X, u)["delta_graph"] == 0.


@pytest.mark.parametrize("mode", ["learned", "fixed", "zero"])
def test_pervar_legacy_preserves_beta_combiner_modes(mode):
    p = PerVariableDAGPolicy(3, policy_arch="pervar-legacy", beta_mode=mode, beta_fixed=.4,
                             hidden=4, layers=1, embedding_dim=2)
    u = StructuralLatentDistribution(3).sample(4)
    X = p.sample(u)
    dense, sparse = p.branch_logits(X, u)
    expected = sparse + p.beta[None, :, None]*p.residual_bound*dense.tanh()
    torch.testing.assert_close(p.action_logits(X, u), expected.gather(1, u.permutation[:, :, None].expand(-1, -1, 2)))
    penalty = p.gate_regularization(Config(n=3, beta_penalty=.7, gamma_penalty=.9))
    torch.testing.assert_close(penalty, .7*p.beta.sum())
    if mode == "learned":
        penalty.backward()
        torch.testing.assert_close(p.beta_logits.grad, .7*p.beta.detach()*(1-p.beta.detach()))


def test_matched_legacy_encoding_reproduces_shared_logits_when_weights_copied():
    shared = DAGResidualPolicy(4, hidden=5, layers=2, embedding_dim=3).double()
    independent = PerVariableDAGPolicy(4, policy_arch="pervar-legacy", hidden=5, layers=2, embedding_dim=3).double()
    with torch.no_grad():
        for name in ("dense", "sparse"):
            source, target = getattr(shared, name), getattr(independent, name)
            target.variable_embedding.weight.copy_(source.variable_embedding.weight)
            originals = [layer for layer in source.net if isinstance(layer, torch.nn.Linear)]
            for original, layer in zip(originals, [*target.layers, target.output]):
                layer.weight.copy_(original.weight.T.expand_as(layer.weight))
                layer.bias.copy_(original.bias.expand_as(layer.bias))
        independent.beta_logits.copy_(shared.beta_logits)
    u = StructuralLatentDistribution(4, edge_prob=.4).sample(7)
    X = torch.randint(2, (7, 4))
    torch.testing.assert_close(shared.action_logits(X, u), independent.action_logits(X, u), atol=1e-12, rtol=1e-12)
    assert independent.input_encoding == shared.input_encoding
    assert policy_metadata(independent, Config(n=4, policy_arch="pervar-legacy", hidden=5))["combiner_type"] == shared.combiner_type


def test_shared_v1_fixed_reference_logits_and_sampling():
    fixture = json.loads((Path(__file__).parent / "fixtures/shared_v1_policy_reference.json").read_text())
    torch.manual_seed(fixture["seed"])
    policy = make_policy(Config(n=4, policy_arch="shared-v1", hidden=5, layers=2, embedding_dim=3), 2)
    state_bytes = b"".join(value.numpy().tobytes() for value in policy.state_dict().values())
    assert hashlib.sha256(state_bytes).hexdigest() == fixture["state_sha256"]
    prior = StructuralLatentDistribution(4, graph_mode="learned", edge_prob=.3)
    u = prior.sample(7)
    assert u.permutation.tolist() == fixture["permutation"] and u.adjacency.tolist() == fixture["adjacency"]
    X = policy.sample(u)
    assert X.tolist() == fixture["solutions"]
    torch.testing.assert_close(policy.action_logits(X, u), torch.tensor(fixture["logits"]), atol=0, rtol=0)
    from policy import DAGResidualPolicy as OldImport
    assert type(policy) is OldImport


@pytest.mark.parametrize("arch", ["pervar-dag", "pervar-legacy"])
@pytest.mark.parametrize("d", [2, 3])
def test_pervar_joint_and_graph_gradient_expectations(arch, d):
    n = 2
    p = PerVariableDAGPolicy(n, d, policy_arch=arch, dense_hidden=3, sparse_hidden=2, pervar_layers=1,
                             hidden=3, layers=1, embedding_dim=2).double()
    prior = StructuralLatentDistribution(n, "learned", .4).double()
    benchmark = QUBO.generated(n, 7) if d == 2 else NK.generated(n, 1, d, 7)
    exact = exact_expected_reward(p, prior, benchmark)
    theta = flat_gradient(exact, p, retain_graph=True)
    phi = flat_gradient(exact, prior)
    X, u = search_space(n, d), enumerate_structures(prior)
    probability = (p.log_prob_matrix(X, u)+prior.log_prob(u)[None]).exp().detach()
    count = len(X)*len(u)
    advantages = (count*probability*(benchmark.evaluate(X)[:, None]-.7)).reshape(-1)
    batch = RolloutBatch(X.repeat_interleave(len(u), 0), u[torch.arange(len(u)).repeat(len(X))], advantages)
    observed = -flat_gradient(ReinforceEstimator().estimate(p, batch, Config(n=n)).loss, p)
    graph = -flat_gradient(graph_policy_loss(prior, batch.structures, advantages, Config(n=n)), prior)
    torch.testing.assert_close(observed, theta, atol=1e-8, rtol=1e-6)
    torch.testing.assert_close(graph, phi, atol=1e-8, rtol=1e-6)


@pytest.mark.parametrize("n,d", [(64, 2), (128, 2), (256, 2), (64, 3)])
def test_large_target_axes_and_masked_input_width(n, d):
    p = PerVariableDAGPolicy(n, d)
    u = StructuralLatentDistribution(n).sample(2)
    X = torch.randint(d, (2, n))
    assert p.action_logits(X, u).shape == (2, n, d)
    assert p.dense.input_width == n*(1 if d == 2 else d)


def test_teacher_forcing_never_loops_over_target_networks(monkeypatch):
    p = PerVariableDAGPolicy(4)
    u = StructuralLatentDistribution(4).sample(3)
    monkeypatch.setattr(PerVariableMLP, 'forward_step', lambda *a, **kw: pytest.fail('Teacher forcing called a step network'))
    assert p.action_logits(torch.zeros(3, 4, dtype=torch.long), u).shape == (3, 4, 2)
