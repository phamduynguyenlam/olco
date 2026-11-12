"""Independent-prior sampling, frozen contexts, and cross-mode regressions."""
import copy
from collections import Counter
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from eda_strategies.OLCO import OLCO
from environment import QUBO
from environment.runner import train
from main_olco import Config, parser
from utils.checkpoints import load_checkpoint
from utils.estimators import RolloutBatch
from utils.posterior_relabeling import PosteriorChains
from utils.structure_utils import Structures
from utils.training_structures import TRAIN_STRUCTURE_FIELDS, training_structure_diagnostics


def tiny_config(**kwargs):
    return Config(**{**dict(n=3, cross_training="prior", ppo_epochs=3, batch_size=6,
                           ppo_minibatch_size=4, dense_hidden=4, sparse_hidden=3, pervar_layers=1), **kwargs})


def fail(*args, **kwargs):
    pytest.fail("Prior mode invoked MH, behavior sampling, or live-prior sampling")


@pytest.mark.parametrize("graph", ["fixed", "learned"])
@pytest.mark.parametrize("alphabet", [2, 3])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_prior_resamples_frozen_structures_and_rebuilds_contexts(graph, alphabet, device, monkeypatch):
    module = importlib.import_module("eda_strategies.OLCO")
    cfg = tiny_config(graph_mode=graph, graph_lr=.5, reward="rank", device=device)
    strategy = OLCO(cfg, alphabet, device)
    X = strategy.sample_solutions()
    original = copy.deepcopy(strategy._rollout[1])
    generation_by_variable = strategy._rollout[2].gather(1, original.permutation.argsort(1))
    generation_distributions = strategy._rollout[3].gather(
        1, original.permutation.argsort(1).unsqueeze(-1).expand_as(strategy._rollout[3]))
    behavior, prior = strategy._behavior, strategy._frozen_distribution
    p0 = prior.graph_prior.probabilities.detach().clone()
    frozen_states = [copy.deepcopy(m.state_dict()) for m in [behavior, prior]]
    assert not behavior.training and not prior.training
    assert all(not p.requires_grad for m in [behavior, prior] for p in m.parameters())
    calls, estimates, graph_calls = [], [], []
    sample, estimate, graph_loss = prior.sample, strategy.estimator.estimate, module.graph_policy_loss
    select = RolloutBatch.select

    def checked_select(batch, indices):
        expected = generation_by_variable.gather(1, batch.structures.permutation)
        torch.testing.assert_close(batch.old_action_log_probs, expected, rtol=0, atol=0)
        expected_all = generation_distributions.gather(
            1, batch.structures.permutation.unsqueeze(-1).expand_as(generation_distributions))
        torch.testing.assert_close(batch.old_distribution_log_probs, expected_all, rtol=0, atol=0)
        selected = select(batch, indices)
        torch.testing.assert_close(selected.old_action_log_probs, expected[indices], rtol=0, atol=0)
        torch.testing.assert_close(selected.old_distribution_log_probs, expected_all[indices], rtol=0, atol=0)
        return selected

    def sampled(size, sample_device=None):
        assert size == len(X)
        torch.testing.assert_close(prior.graph_prior.probabilities, p0, rtol=0, atol=0)
        if graph == "learned":
            assert not torch.equal(strategy.distribution.graph_prior.probabilities, p0)
        state = sample(size, sample_device).validate()
        calls.append(copy.deepcopy(state))
        return state

    def checked_estimate(policy, batch, config):
        assert not batch.old_distribution_log_probs.requires_grad
        result = estimate(policy, batch, config)
        reference = torch.distributions.kl_divergence(
            torch.distributions.Categorical(logits=batch.old_distribution_log_probs),
            torch.distributions.Categorical(logits=policy.action_logits(batch.X, batch.structures))).mean()
        assert result.diagnostics["ppo_exact_kl"] == pytest.approx(reference.item(), abs=1e-7)
        estimates.append(True)
        return result

    def checked_graph(distribution, structures, advantages, config):
        assert torch.equal(structures.permutation, original.permutation)
        assert torch.equal(structures.adjacency, original.adjacency)
        graph_calls.append(True)
        return graph_loss(distribution, structures, advantages, config)

    monkeypatch.setattr(PosteriorChains, "__init__", fail)
    monkeypatch.setattr(PosteriorChains, "step", fail)
    monkeypatch.setattr(behavior, "sample", fail)
    monkeypatch.setattr(behavior, "log_prob", fail)
    monkeypatch.setattr(strategy.distribution, "sample", fail)
    monkeypatch.setattr(prior, "sample", sampled)
    monkeypatch.setattr(strategy.estimator, "estimate", checked_estimate)
    monkeypatch.setattr(RolloutBatch, "select", checked_select)
    monkeypatch.setattr(module, "graph_policy_loss", checked_graph)
    result = strategy.updateDistribution(X, torch.arange(len(X), device=device).float())
    assert len(calls) == cfg.ppo_epochs and len(graph_calls) == 1
    assert result["generator_updates"] == cfg.ppo_epochs * math.ceil(len(X) / cfg.ppo_minibatch_size)
    assert result["graph_updates"] == (1 if graph == "learned" else 0)
    expected = training_structure_diagnostics(original, calls[-1])
    assert {key: result[key] for key in TRAIN_STRUCTURE_FIELDS} == expected
    assert all(result[key] is None for key in ["posterior_perm_accept_rate", "posterior_dag_accept_rate",
                                               "posterior_global_accept_rate", "relabel_time"])
    for model, saved in zip([behavior, prior], frozen_states):
        for key, value in saved.items():
            torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
        assert all(p.grad is None for p in model.parameters())
    assert strategy._behavior is strategy._frozen_distribution is strategy._rollout is None


def test_training_permutations_uniform_and_independent_of_fitness_and_likelihood():
    cfg = tiny_config(batch_size=1200, ppo_epochs=4, ppo_minibatch_size=1200, reward="rank")
    base = OLCO(cfg, 2, "cpu")
    base.sample_solutions()
    rng = torch.get_rng_state().clone()
    captures = []
    likelihoods = []
    for variant in [0, 1]:
        strategy = copy.deepcopy(base)
        if variant:
            with torch.no_grad():
                for model in [strategy.policy, strategy._behavior]:
                    for parameter in model.parameters():
                        parameter.add_(.3)
        X, original, *_ = strategy._rollout
        likelihoods.append(strategy._behavior.log_prob(X, original).detach())
        sampled = []
        sample = strategy._frozen_distribution.sample

        def capture(size, device=None):
            state = sample(size, device).validate()
            sampled.append(copy.deepcopy(state))
            return state

        strategy._frozen_distribution.sample = capture
        scores = torch.arange(len(X)).float()
        if variant:
            scores = scores.flip(0)
        torch.set_rng_state(rng)
        strategy.updateDistribution(X, scores)
        assert len(sampled) == cfg.ppo_epochs
        captures.append(sampled)
    assert not torch.allclose(*likelihoods)
    for a, b in zip(*captures):
        # Same RNG and prior give identical latent draws despite reversed fitness
        # and different behavior likelihoods. No accept/reject depends on them.
        assert torch.equal(a.permutation, b.permutation)
        assert torch.equal(a.adjacency, b.adjacency)
    for epoch in captures[0]:
        # Statistical uniformity over all 3! states, also within fitness groups.
        for permutations in [epoch.permutation, epoch.permutation[:600], epoch.permutation[600:]]:
            counts = Counter(map(tuple, permutations.tolist()))
            assert len(counts) == math.factorial(cfg.n)
            expected = len(permutations) / math.factorial(cfg.n)
            chi_square = sum((count - expected)**2 / expected for count in counts.values())
            assert chi_square < 35  # df=5; generous deterministic non-flaky bound.


@pytest.mark.parametrize("order,expected", [([0,1,2,3],0.), ([1,0,2,3],1/6), ([3,2,1,0],1.)])
def test_normalized_kendall_distance(order, expected):
    original = Structures(torch.arange(4)[None], torch.zeros(1,4,4,dtype=torch.bool))
    other = Structures(torch.tensor([order]), original.adjacency.clone())
    result = training_structure_diagnostics(original, other)
    assert result["train_perm_kendall_distance"] == pytest.approx(expected)
    assert result["train_dag_hamming"] == result["train_joint_changed_fraction"] == 0


def test_singleton_and_joint_and_definition():
    one = Structures(torch.zeros(1,1,dtype=torch.long), torch.zeros(1,1,1,dtype=torch.bool))
    assert all(value == 0 for value in training_structure_diagnostics(one, one).values())
    original = Structures(torch.arange(3).repeat(4,1), torch.zeros(4,3,3,dtype=torch.bool))
    final = copy.deepcopy(original)
    final.permutation[[0,2]] = torch.tensor([1,0,2])
    final.adjacency[1,0,1] = final.adjacency[2,1,0] = True
    result = training_structure_diagnostics(original, final.validate())
    assert result["train_perm_changed_fraction"] == result["train_dag_changed_fraction"] == .5
    assert result["train_joint_changed_fraction"] == .25
    assert result["train_dag_hamming"] == .5


def test_budget_metadata_checkpoint_and_terminal_mirror(tmp_path, monkeypatch, capsys):
    calls = []
    evaluate = QUBO.evaluate

    def tracked(benchmark, X):
        calls.append(len(X))
        return evaluate(benchmark, X)

    monkeypatch.setattr(QUBO, "evaluate", tracked)
    out = tmp_path / "prior"
    result = train(tiny_config(n=4, budget=7, batch_size=4, ppo_minibatch_size=3,
                              reward="rank", device="cpu", out=str(out)))
    terminal = capsys.readouterr().out
    assert calls == [4,3]
    assert result["fe"] == result["objective_evaluations"] == 7
    assert result["generator_updates"] == 9
    assert result["cross_training"] == "prior"
    assert result["cross_training_posterior_consistent"] is False
    assert result["ppo_ratio_reference"] == "generation" and result["ppo_kl_reference"] == "generation"
    assert "cross_training=prior" in terminal and "posterior_consistent=False" in terminal
    assert "posterior_perm_accept_rate=NA" in terminal
    assert (out / "metrics.txt").read_text(encoding="utf-8") == terminal
    config = json.loads((out / "config.json").read_text())
    assert config["cross_training"] == "prior" and not config["cross_training_posterior_consistent"]
    with (out / "metrics.csv").open(newline="",encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert all(row["posterior_perm_accept_rate"] == row["posterior_dag_accept_rate"] == row["posterior_global_accept_rate"] == "" for row in rows)
    assert all(set(TRAIN_STRUCTURE_FIELDS) <= set(row) for row in rows)
    checkpoint = out / "checkpoint.pt"
    before = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    _, payload = load_checkpoint(checkpoint)
    assert payload["resolved_config"].resolved_cross_training == payload["cross_training"] == "prior"
    assert payload["cross_training_posterior_consistent"] is False
    assert payload["ppo_ratio_reference"] == "generation" and payload["ppo_kl_reference"] == "generation"
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == before


@pytest.mark.parametrize("mode", ["none", "posterior"])
@pytest.mark.parametrize("graph", ["fixed", "learned"])
@pytest.mark.parametrize("reward", ["raw", "rank"])
def test_previous_modes_reproduce_pre_prior_implementation(mode, graph, reward):
    spec = importlib.util.spec_from_file_location("before_prior", Path(__file__).parent / "fixtures/olco_before_prior.py")
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    cfg = tiny_config(cross_training=mode, graph_mode=graph, reward=reward, ppo_epochs=2)

    def run(cls):
        torch.manual_seed(119)
        strategy = cls(cfg, 2, "cpu")
        outputs = []
        for size in [5,3]:
            X = strategy.sample_solutions(size)
            metrics = strategy.updateDistribution(X, X.float().sum(1))
            outputs.append((X, metrics, torch.get_rng_state().clone()))
        return strategy, outputs

    before, a = run(legacy.OLCO)
    after, b = run(OLCO)
    for (X0,m0,rng0), (X1,m1,rng1) in zip(a,b):
        assert torch.equal(X0,X1) and torch.equal(rng0,rng1)
        # Wall-clock timing is not a deterministic algorithm output.
        assert {k:v for k,v in m0.items() if k != "relabel_time"} == {k:m1[k] for k in m0 if k != "relabel_time"}
    for old, new in [(before.policy,after.policy), (before.distribution,after.distribution)]:
        for key, value in old.state_dict().items():
            torch.testing.assert_close(value,new.state_dict()[key],rtol=0,atol=0)
    for opt0,opt1 in [(before.optimizer,after.optimizer), (before.graph_optimizer,after.graph_optimizer)]:
        if opt0 is not None:
            for state0,state1 in zip(opt0.state.values(),opt1.state.values()):
                for key in state0:
                    torch.testing.assert_close(state0[key],state1[key],rtol=0,atol=0)


def test_cli_defaults_validation_and_sweep(tmp_path):
    assert parser().parse_args(["--cross-training","prior"]).cross_training == "prior"
    assert Config().resolved_cross_training == "posterior"
    for arch in ["shared-v1","pervar-legacy"]:
        assert Config(policy_arch=arch).resolved_cross_training == "none"
    with pytest.raises(ValueError,match="requires --optimizer ppo"):
        tiny_config(optimizer="reinforce").validate()
    with pytest.raises(ValueError,match="requires --order-mode random"):
        tiny_config(order_mode="fixed").validate()
    from utils.run_naming import run_directory_name
    assert run_directory_name(tiny_config()).startswith("olco-pervar-dag-prior_")
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable,str(root/"scripts/sweep_phase1.py"),"--dry-run",
                             "--instances","1","--seeds","0","--ablations","pervar-dag-hybrid",
                             "--cross-training","prior","--out",str(tmp_path/"plan")],
                            check=True,capture_output=True,text=True)
    assert "--cross-training prior" in result.stdout and "olco-pervar-dag-prior_" in result.stdout
    assert not (tmp_path/"plan").exists()
