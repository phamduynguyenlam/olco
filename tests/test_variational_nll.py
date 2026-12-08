import math

import pytest
import torch

from conditional_transfer.improvement_teacher import uniform_mixture_log_prob, variational_weights
from conditional_transfer.strategy import ConditionalOLCO
from environment.runner import train
from main_olco import Config
from utils.checkpoints import load_checkpoint
from utils.logging_utils import EvaluationCounter


def test_uniform_mixture_and_corrected_target():
    snapshot = torch.tensor([.75,.25],dtype=torch.double)
    log_uniform = -math.log(2)
    torch.testing.assert_close(uniform_mixture_log_prob(snapshot.log(),log_uniform,0.),snapshot.log())
    log_proposal = uniform_mixture_log_prob(snapshot.log(),log_uniform,.2)
    torch.testing.assert_close(log_proposal.exp(),torch.tensor([.7,.3],dtype=torch.double))
    # Enumerate a panel with exactly the proposal's relative multiplicities.
    panel = torch.tensor([0]*7+[1]*3)
    scores = torch.tensor([[.2,.8],[.7,.3]],dtype=torch.double,requires_grad=True)
    weights = variational_weights(scores[:,panel],log_proposal[panel].requires_grad_(),log_uniform,2.)
    masses = weights.new_zeros(2,2).scatter_add_(1,panel.expand(2,-1),weights)
    torch.testing.assert_close(masses,(2*scores.detach()).softmax(1))
    assert not weights.requires_grad


def test_behavior_prior_cancels_only_with_same_proposal():
    scores = torch.tensor([[.2,.8],[.7,.3]],dtype=torch.double,requires_grad=True)
    direct = variational_weights(scores,None,None,5.)
    torch.testing.assert_close(direct,(5*scores.detach()).softmax(1))
    old = torch.tensor([.8,.2],dtype=torch.double).log().requires_grad_()
    proposal = torch.tensor([.3,.7],dtype=torch.double).log().requires_grad_()
    corrected = variational_weights(scores,proposal,old,5.)
    torch.testing.assert_close(corrected,(old.detach()-proposal.detach()+5*scores.detach()).softmax(1))
    assert not direct.requires_grad and not corrected.requires_grad


@pytest.mark.parametrize(('prior','proposal'),[('uniform','auto'),('behavior','auto'),('behavior','snapshot-mixture')])
def test_variational_fits_before_oracle_and_restores_round(tmp_path,monkeypatch,prior,proposal):
    config = Config(actor_objective='variational-nll',transfer_teacher='classifier',n=6,epistasis=1,
                    budget=13,batch_size=4,hidden=5,layers=1,ppo_epochs=2,device='cpu',
                    classifier_steps=2,classifier_warmup_fe=4,classifier_batch_size=5,teacher_candidates=8,
                    teacher_prior=prior,variational_proposal=proposal,variational_refreshes=2,
                    variational_steps_per_refresh=2,out=str(tmp_path/'run')).validate()
    assert (config.teacher_prior,config.teacher_score_power,config.lr)==(prior,10.,.0001)
    if proposal=='auto':
        assert config.variational_proposal==('behavior' if prior=='behavior' else 'snapshot-mixture')
    calls = []
    evaluate = EvaluationCounter.evaluate
    sample = ConditionalOLCO.sample_solutions
    update = ConditionalOLCO.updateDistribution
    observed = []

    def record_evaluation(counter,X):
        calls.append(X)
        return evaluate(counter,X)

    def record_sample(strategy,*args):
        assert strategy.classifier.past_fe==sum(map(len,calls))
        X = sample(strategy,*args)
        count,_ = strategy._variational
        if count is not None:
            assert count==4
            assert all(int(state['step'])==4 for state in strategy.optimizer.state.values())
        return X

    def record_update(strategy,X,rewards,**kwargs):
        assert calls[-1] is X
        count,_ = strategy._variational
        parameters = [p.detach().clone() for p in strategy.policy.parameters()]
        result = update(strategy,X,rewards,**kwargs)
        if count is not None:
            for before,current in zip(parameters,strategy.policy.parameters(),strict=True):
                torch.testing.assert_close(before,current,rtol=0,atol=0)
        observed.append(count)
        return result

    monkeypatch.setattr(EvaluationCounter,'evaluate',record_evaluation)
    monkeypatch.setattr(ConditionalOLCO,'sample_solutions',record_sample)
    monkeypatch.setattr(ConditionalOLCO,'updateDistribution',record_update)
    summary = train(config)
    assert [len(X) for X in calls]==[4,4,4,1]
    assert observed==[None,4,4,4]
    assert summary['fe']==summary['objective_evaluations']==13
    assert summary['generator_updates']==14 and summary['variational_candidate_draws']==16
    assert 'teacher_audit_pairs_total' not in summary
    _,payload = load_checkpoint(tmp_path/'run/checkpoint.pt')
    assert payload['restored_classifier'].past_fe==13
    restored = ConditionalOLCO(config,2,'cpu')
    restored.load_round_state(payload)
    first = restored.sample_solutions(2)
    parameters = [p.detach().clone() for p in restored.policy.parameters()]
    restored.load_round_state(payload)
    torch.testing.assert_close(restored.sample_solutions(2),first)
    for before,current in zip(parameters,restored.policy.parameters(),strict=True):
        torch.testing.assert_close(before,current,rtol=0,atol=0)
