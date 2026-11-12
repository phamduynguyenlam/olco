"""Generation-reference ratios and cross-context categorical KL."""
import torch
import pytest

from eda_strategies.OLCO import OLCO
from main_olco import Config
from utils.estimators import PPOEstimator, RolloutBatch
from utils.structure_utils import Structures


class ConstantPolicy(torch.nn.Module):
    def __init__(self, probabilities):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.tensor(probabilities).log())

    def action_logits(self, X, structures):
        return self.logits.expand(len(X), X.shape[1], -1)

    def gate_regularization(self, config):
        return self.logits.new_zeros(())


@pytest.mark.parametrize("advantage,expected", [(1.,-.75), (-1.,.8)])
def test_initial_ratio_and_cross_context_kl(advantage, expected):
    policy = ConstantPolicy([.6,.4])
    X = torch.zeros(1,1,dtype=torch.long)
    structures = Structures(torch.zeros_like(X), torch.zeros(1,1,1,dtype=torch.bool))
    generation = torch.tensor([[.8]]).log().requires_grad_()
    generation_all = torch.tensor([[[.8,.2]]]).log().requires_grad_()
    batch = RolloutBatch(X,structures,torch.tensor([advantage]),generation,generation_all)
    result = PPOEstimator().estimate(policy,batch,Config(cross_training="prior"))
    reference = .8 * torch.log(torch.tensor(.8/.6)) + .2 * torch.log(torch.tensor(.2/.4))
    assert result.diagnostics["ppo_exact_kl"] == pytest.approx(reference.item(),abs=1e-7)
    assert result.diagnostics["ppo_exact_kl"] > .09  # Nonzero already at theta=theta_old.
    # q_current(a|h_new)=.6 and q_old(a|h_generation)=.8: r=.75, not 1.
    torch.testing.assert_close(result.loss,torch.tensor(expected)+reference)
    result.loss.backward()
    assert generation.grad is None and generation_all.grad is None
    expected_gradient = [-.5,.5] if advantage > 0 else [-.2,.2]
    torch.testing.assert_close(policy.logits.grad,torch.tensor(expected_gradient))


def test_tiny_training_probability_does_not_become_ratio_denominator():
    policy = ConstantPolicy([.001,.999])
    X = torch.zeros(1,1,dtype=torch.long)
    structures = Structures(torch.zeros_like(X),torch.zeros(1,1,1,dtype=torch.bool))
    training_action = torch.tensor([[1e-35]]).log()
    generation = torch.tensor([[.8]]).log()
    generation_all = torch.tensor([[[.8,.2]]]).log()
    batch = RolloutBatch(X,structures,torch.tensor([-1.]),generation,generation_all)
    estimator,config = PPOEstimator(),Config(cross_training="prior")
    result = estimator.estimate(policy,batch,config)
    result.loss.backward()
    assert torch.isfinite(result.loss)
    assert torch.isfinite(policy.logits.grad).all() and policy.logits.grad.norm() < 2
    # Same logits/advantage with the former denominator produce a huge ratio
    # and an unbounded negative-advantage branch, despite unchanged exact KL.
    old_batch = RolloutBatch(X,structures,batch.advantages,training_action,generation_all)
    old = estimator.estimate(policy,old_batch,config)
    assert old.loss.item() > 1e25
    assert old.diagnostics["ppo_exact_kl"] == pytest.approx(result.diagnostics["ppo_exact_kl"])


def test_generation_probabilities_align_by_variable_not_step(monkeypatch):
    config = Config(n=3,cross_training="prior",ppo_epochs=1,ppo_minibatch_size=10,
                    dense_hidden=4,sparse_hidden=3,pervar_layers=1)
    strategy = OLCO(config,2,"cpu")
    X = strategy.sample_solutions(2)
    # Hand-specified source/target orders and cached selected probabilities.
    # Row 0 natural [a,b,c]=[.8,.5,.2]; row 1 [.3,.6,.9].
    source = Structures(torch.tensor([[2,0,1],[1,2,0]]),torch.zeros(2,3,3,dtype=torch.bool))
    target = Structures(torch.tensor([[1,2,0],[2,0,1]]),torch.zeros(2,3,3,dtype=torch.bool))
    generation = torch.tensor([[.2,.8,.5],[.6,.9,.3]]).log()
    expected = torch.tensor([[.5,.2,.8],[.9,.3,.6]]).log()
    # Full categorical distributions follow the same variable mapping, not
    # just the selected action used in the ratio denominator.
    generation_all = torch.stack([generation.exp(),1-generation.exp()],dim=-1).log()
    expected_all = torch.stack([generation_all[0,[2,0,1]],generation_all[1,[1,2,0]]])
    strategy._rollout = (X,source,generation,generation_all)
    monkeypatch.setattr(strategy._frozen_distribution,"sample",lambda *args:target)
    select = RolloutBatch.select
    checked = []

    def check(batch,indices):
        torch.testing.assert_close(batch.old_action_log_probs,expected,rtol=0,atol=0)
        torch.testing.assert_close(batch.old_distribution_log_probs,expected_all,rtol=0,atol=0)
        selected = select(batch,indices)
        torch.testing.assert_close(selected.old_action_log_probs,expected[indices],rtol=0,atol=0)
        checked.append(True)
        return selected

    monkeypatch.setattr(RolloutBatch,"select",check)
    result = strategy.updateDistribution(X,torch.tensor([1.,2.]))
    assert checked and result["generator_updates"] == 1
