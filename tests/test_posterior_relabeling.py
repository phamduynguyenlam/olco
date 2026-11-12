"""Exact finite-state posterior oracles and online cross-structure contracts."""
import copy
import importlib.util
import itertools
import json
from pathlib import Path

import pytest
import torch

from eda_strategies.OLCO import OLCO
from environment import QUBO
from environment.runner import train
from main_olco import Config, parser
from utils.olco_utils import make_policy
from utils.posterior_relabeling import (POSTERIOR_FIELDS, PosteriorChains, log_acceptance_ratio,
                                       mh_accept, propose_adjacent_swap, propose_dag_block)
from utils.structure_utils import Structures, StructuralLatentDistribution, enumerate_structures


def state_key(bank, i):
    return tuple(bank.permutation[i].tolist()) + tuple(bank.adjacency[i].flatten().tolist())


@pytest.fixture(params=["fixed", "learned"])
def oracle(request):
    prior = StructuralLatentDistribution(3, request.param, .3).double()
    if request.param == "learned":
        with torch.no_grad():
            prior.graph_prior.edge_logits.copy_(torch.tensor([[0., -1.3, .7], [.9, 0., -.6], [-.2, 1.1, 0.]]))
    cfg = Config(n=3, dense_hidden=4, sparse_hidden=3, pervar_layers=1)
    policy = make_policy(cfg, 2, "cpu").double().eval().requires_grad_(False)
    bank = enumerate_structures(prior)
    assert len(bank) == 48
    X = torch.tensor([[0, 1, 1]]).expand(len(bank), -1)
    log_q = policy.log_prob(X, bank).detach()
    log_prior = prior.log_prob(bank).detach()
    posterior = (log_prior + log_q).softmax(0)
    return prior, policy, bank, log_q, posterior


def proposal_matrix(oracle, move, block_size=1):
    prior, _, bank, _, _ = oracle
    N, n = len(bank), prior.dimension
    lookup = {state_key(bank, i): i for i in range(N)}
    Q = torch.zeros(N, N, dtype=torch.float64)
    if move == "global":
        return prior.log_prob(bank).detach().exp()[None].expand(N, -1).clone()
    if move == "permutation":
        for pos in range(n - 1):
            proposal = propose_adjacent_swap(bank, torch.full((N,), pos))
            for i in range(N):
                Q[i, lookup[state_key(proposal, i)]] += 1 / (n - 1)
        return Q
    for i in range(N):
        sigma = bank.permutation[i].tolist()
        eligible = [(sigma[a], sigma[b]) for a in range(n) for b in range(a + 1, n)]
        subsets = list(itertools.combinations(eligible, min(block_size, len(eligible))))
        for subset in subsets:
            for bits in itertools.product((False, True), repeat=len(subset)):
                graph = bank.adjacency[i:i+1].clone()
                probability = 1. / len(subsets)
                for (src, dst), bit in zip(subset, bits):
                    graph[0, src, dst] = bit
                    p = prior.graph_prior.probabilities[src, dst].item()
                    probability *= p if bit else 1 - p
                proposal = Structures(bank.permutation[i:i+1], graph)
                Q[i, lookup[state_key(proposal, 0)]] += probability
    return Q


def transition_matrix(oracle, move, block_size=1, omit_swap_prior=False):
    prior, _, bank, log_q, _ = oracle
    N = len(bank)
    i, j = torch.arange(N).repeat_interleave(N), torch.arange(N).repeat(N)
    # Use the production acceptance expression, not a separate MH implementation.
    ratio = log_acceptance_ratio(bank[i], bank[j], log_q[i], log_q[j], prior,
                                 "global" if omit_swap_prior else move).reshape(N, N)
    K = proposal_matrix(oracle, move, block_size) * ratio.clamp(max=0).exp()
    K[torch.arange(N), torch.arange(N)] += 1 - K.sum(1)
    return K


@pytest.mark.parametrize("move,block", [("permutation", 1), ("dag", 1), ("dag", 2), ("dag", 3), ("global", 1)])
def test_exact_posterior_invariance_and_detailed_balance(oracle, move, block):
    *_, posterior = oracle
    K = transition_matrix(oracle, move, block)
    torch.testing.assert_close(K.sum(1), torch.ones(len(K), dtype=K.dtype), rtol=0, atol=2e-14)
    assert K.min() >= -2e-14
    torch.testing.assert_close(posterior @ K, posterior, rtol=0, atol=2e-14)
    flow = posterior[:, None] * K
    torch.testing.assert_close(flow, flow.T, rtol=0, atol=2e-14)


def test_composite_kernel_invariance(oracle):
    *_, posterior = oracle
    perm, dag, global_ = [transition_matrix(oracle, move) for move in ["permutation", "dag", "global"]]
    K = torch.linalg.matrix_power(perm, 4) @ torch.linalg.matrix_power(dag, 2) @ global_
    torch.testing.assert_close(posterior @ K, posterior, rtol=0, atol=3e-14)


def test_asymmetric_prior_ratio_is_necessary(oracle):
    prior, _, _, _, posterior = oracle
    if prior.graph_prior.mode != "learned":
        return
    wrong = transition_matrix(oracle, "permutation", omit_swap_prior=True)
    assert (posterior @ wrong - posterior).abs().max() > 1e-4


@pytest.mark.parametrize("n,p,order", [(1,.3,"random"), (3,0.,"random"), (3,1.,"random"), (3,.3,"fixed")])
def test_proposals_support_involution_and_cache(n, p, order):
    prior = StructuralLatentDistribution(n, edge_prob=p, order_mode=order)
    original = prior.sample(12)
    before = copy.deepcopy(original)
    pos = torch.zeros(12, dtype=torch.long)
    swapped = propose_adjacent_swap(original, pos).validate()
    twice = propose_adjacent_swap(swapped, pos)
    assert torch.equal(twice.permutation, original.permutation)
    assert torch.equal(twice.adjacency, original.adjacency)
    policy = make_policy(Config(n=n), 2, "cpu").eval().requires_grad_(False)
    X = policy.sample(original)
    current_log_q = policy.log_prob(X, original)
    current, cached, accepted = mh_accept(X, original, swapped, current_log_q, policy, prior, "permutation")
    if order == "fixed" and n > 1:
        assert not accepted.any()
    for proposal, move in [(propose_dag_block(current, prior, 1000), "dag"), (prior.sample(12), "global")]:
        proposal.validate()
        current, cached, _ = mh_accept(X, current, proposal, cached, policy, prior, move)
        torch.testing.assert_close(cached, policy.log_prob(X, current))
        assert torch.isfinite(prior.log_prob(current)).all()
    assert torch.equal(original.permutation, before.permutation)
    assert torch.equal(original.adjacency, before.adjacency)


def test_block_refresh_uses_frozen_prior_and_only_selected_eligible_edges():
    prior = StructuralLatentDistribution(3, edge_prob=.5)
    B = 6000
    original = Structures(torch.arange(3).expand(B, -1), torch.zeros(B, 3, 3, dtype=torch.bool))
    proposal = propose_dag_block(original, prior, 1).validate()
    # One of three eligible edges, refreshed with probability 1/2.
    assert (proposal.adjacency.sum((1, 2)) <= 1).all()
    for src, dst in [(0,1), (0,2), (1,2)]:
        assert abs(proposal.adjacency[:, src, dst].float().mean().item() - 1/6) < .025
    assert not original.adjacency.any()


def test_cross_context_ppo_reference_and_frozen_graph_prior(monkeypatch):
    # importlib avoids the package-exported class with the same name.
    module = importlib.import_module("eda_strategies.OLCO")
    cfg = Config(n=3, graph_mode="learned", cross_training="posterior", ppo_epochs=1, batch_size=8,
                 posterior_perm_moves=2, posterior_dag_moves=2, posterior_global_moves=1)
    strategy = OLCO(cfg, 2, "cpu")
    X = strategy.sample_solutions()
    original = copy.deepcopy(strategy._rollout[1])
    behavior = strategy._behavior
    frozen_prior = strategy._frozen_distribution
    frozen_states = [copy.deepcopy(model.state_dict()) for model in [behavior, frozen_prior]]
    assert all(not p.requires_grad for model in [behavior, frozen_prior] for p in model.parameters())
    assert not behavior.training and not frozen_prior.training
    seen = []
    graph_loss = module.graph_policy_loss

    def checked_graph(distribution, structures, advantages, config):
        assert torch.equal(structures.permutation, original.permutation)
        assert torch.equal(structures.adjacency, original.adjacency)
        return graph_loss(distribution, structures, advantages, config)

    def deterministic_relabel(chains, config):
        chains.structures = propose_adjacent_swap(chains.structures, torch.zeros(len(X), dtype=torch.long))
        return chains.structures

    estimate = strategy.estimator.estimate

    def checked_estimate(policy, batch, config):
        if not seen:
            assert not torch.equal(batch.structures.permutation, original.permutation)
            current = policy.action_log_probs(batch.X, batch.structures)
            torch.testing.assert_close((current - batch.old_action_log_probs).exp(), torch.ones_like(current))
            torch.testing.assert_close(batch.old_distribution_log_probs,
                                       behavior.action_logits(batch.X, batch.structures).log_softmax(-1))
            assert not batch.old_distribution_log_probs.requires_grad
        result = estimate(policy, batch, config)
        if not seen:
            assert abs(result.diagnostics["ppo_exact_kl"]) < 1e-7
        seen.append(True)
        return result

    monkeypatch.setattr(module, "graph_policy_loss", checked_graph)
    monkeypatch.setattr(PosteriorChains, "step", deterministic_relabel)
    monkeypatch.setattr(strategy.estimator, "estimate", checked_estimate)
    strategy.updateDistribution(X, torch.arange(len(X)).float())
    for model, state in zip([behavior, frozen_prior], frozen_states):
        for key, value in state.items():
            torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
        assert all(p.grad is None for p in model.parameters())
    assert strategy._rollout is strategy._behavior is strategy._frozen_distribution is None


@pytest.mark.parametrize("perm,dag", [(2,0), (0,2), (0,0)])
def test_move_ablation_controls(perm, dag):
    cfg = Config(n=3, posterior_perm_moves=perm, posterior_dag_moves=dag, posterior_global_moves=0)
    strategy = OLCO(cfg, 2, "cpu")
    X = strategy.sample_solutions(10)
    original = copy.deepcopy(strategy._rollout[1])
    chains = PosteriorChains(X, original, strategy._behavior, strategy._frozen_distribution)
    final = chains.step(cfg)
    result = chains.diagnostics()
    if not perm:
        assert torch.equal(final.permutation, original.permutation)
        assert result["posterior_perm_accept_rate"] == 0
    if not dag:
        assert result["posterior_dag_accept_rate"] == 0
    if not perm and not dag:
        assert torch.equal(final.adjacency, original.adjacency)
        assert result["joint_changed_fraction"] == result["dag_hamming"] == 0


def test_coverage_joint_requires_both_changes():
    prior = StructuralLatentDistribution(3)
    original = Structures(torch.arange(3).repeat(4, 1), torch.zeros(4, 3, 3, dtype=torch.bool))
    policy = make_policy(Config(n=3), 2, "cpu")
    chains = PosteriorChains(torch.zeros(4, 3, dtype=torch.long), original, policy, prior)
    final = copy.deepcopy(original)
    final.permutation[[0,2]] = torch.tensor([1,0,2])
    final.adjacency[1,0,1] = True
    final.adjacency[2,1,0] = True
    chains.structures = final.validate()
    metrics = chains.diagnostics()
    assert metrics["perm_changed_fraction"] == metrics["dag_changed_fraction"] == .5
    assert metrics["joint_changed_fraction"] == .25
    assert metrics["dag_hamming"] == .5


def test_one_hundred_mh_moves_do_not_query_objective(tmp_path, monkeypatch):
    calls = []
    evaluate = QUBO.evaluate

    def tracked(benchmark, X):
        calls.append(len(X))
        return evaluate(benchmark, X)

    monkeypatch.setattr(QUBO, "evaluate", tracked)
    out = tmp_path / "posterior"
    summary = train(Config(n=3, cross_training="posterior", budget=10, batch_size=10, ppo_epochs=4,
                           posterior_perm_moves=10, posterior_dag_moves=10, posterior_global_moves=5,
                           dense_hidden=4, sparse_hidden=3, pervar_layers=1, out=str(out), device="cpu"))
    assert calls == [10]
    assert summary["fe"] == summary["objective_evaluations"] == 10
    assert summary["generator_updates"] == 4
    assert summary["cross_training"] == "posterior"
    assert all(0 <= summary[k] <= 1 for k in POSTERIOR_FIELDS if k.endswith("rate") or k.endswith("fraction"))
    assert "posterior_perm_accept_rate=" in (out / "metrics.txt").read_text()
    assert json.loads((out / "config.json").read_text())["cross_training"] == "posterior"


@pytest.mark.parametrize("graph", ["fixed", "learned"])
@pytest.mark.parametrize("adam", ["reset", "persistent"])
@pytest.mark.parametrize("reward", ["raw", "rank"])
def test_none_matches_frozen_pre_change_reference(graph, adam, reward):
    spec = importlib.util.spec_from_file_location("legacy_olco", Path(__file__).parent / "fixtures/olco_pre_posterior.py")
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    cfg = Config(n=4, cross_training="none", graph_mode=graph, adam_state=adam, reward=reward,
                 ppo_epochs=2, ppo_minibatch_size=3, dense_hidden=4, sparse_hidden=3, pervar_layers=1)

    def run(cls):
        torch.manual_seed(123)
        strategy = cls(cfg, 2, "cpu")
        outputs, random_states = [], []
        for size in [4, 3]:
            X = strategy.sample_solutions(size)
            result = strategy.updateDistribution(X, X.float().sum(1))
            outputs.append((X.clone(), result))
            random_states.append(torch.get_rng_state().clone())
        return strategy, outputs, random_states

    old, before, old_rng = run(legacy.OLCO)
    new, after, new_rng = run(OLCO)
    for (X0, metrics0), (X1, metrics1), rng0, rng1 in zip(before, after, old_rng, new_rng):
        assert torch.equal(X0, X1) and torch.equal(rng0, rng1)
        assert metrics0 == {key: metrics1[key] for key in metrics0}
        assert all(metrics1[key] == 0 for key in POSTERIOR_FIELDS)
    for key, value in old.policy.state_dict().items():
        torch.testing.assert_close(value, new.policy.state_dict()[key], rtol=0, atol=0)
    for key, value in old.distribution.state_dict().items():
        torch.testing.assert_close(value, new.distribution.state_dict()[key], rtol=0, atol=0)
    for group0, group1 in zip(old.optimizer.state.values(), new.optimizer.state.values()):
        for key in group0:
            torch.testing.assert_close(group0[key], group1[key], rtol=0, atol=0)
    assert old.processor.value == new.processor.value
    assert old.generator_updates == new.generator_updates and old.graph_updates == new.graph_updates
    if graph == "learned":
        for group0, group1 in zip(old.graph_optimizer.state.values(), new.graph_optimizer.state.values()):
            for key in group0:
                torch.testing.assert_close(group0[key], group1[key], rtol=0, atol=0)


def test_defaults_validation_and_failure_cleanup(monkeypatch):
    assert Config().resolved_cross_training == "posterior"
    assert Config(policy_arch="shared-v1").resolved_cross_training == "none"
    assert Config(policy_arch="pervar-legacy").resolved_cross_training == "none"
    assert Config(optimizer="reinforce").resolved_cross_training == "none"
    assert parser().parse_args(["--cross-training", "none"]).cross_training == "none"
    for kwargs in [dict(cross_training="bad"), dict(posterior_perm_moves=-1), dict(posterior_dag_moves=-1),
                   dict(posterior_global_moves=-1), dict(posterior_dag_block_size=0),
                   dict(cross_training="posterior", optimizer="reinforce")]:
        with pytest.raises(ValueError):
            Config(**kwargs).validate()
    strategy = OLCO(Config(n=3), 2, "cpu")
    X = strategy.sample_solutions(2)

    def fail(*args):
        raise RuntimeError("relabel failure")

    monkeypatch.setattr(PosteriorChains, "step", fail)
    with pytest.raises(RuntimeError, match="relabel failure"):
        strategy.updateDistribution(X, torch.zeros(2))
    assert strategy._rollout is strategy._behavior is strategy._frozen_distribution is None
