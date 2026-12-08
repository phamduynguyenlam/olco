from itertools import product

import pytest
import torch

from conditional_transfer.classifier import PairwiseClassifierTeacher, validation_key
from conditional_transfer.improvement_teacher import AcquisitionPanel, acquisition_index_weights
from conditional_transfer.strategy import ConditionalOLCO
from environment.runner import train
from main_olco import Config
from utils.checkpoints import load_checkpoint
from utils.logging_utils import EvaluationCounter
from utils.loss import acquisition_ppo_actor, joint_teacher_pg_terms


@pytest.mark.parametrize('clip', [None,.2])
def test_index_correction_matches_direct_behavior_surrogate(clip):
    qb = torch.tensor([.3,.7],dtype=torch.double)
    live = torch.tensor([.65,.35],dtype=torch.double,requires_grad=True)
    rewards = torch.tensor([-.75,.5],dtype=torch.double)
    selector = torch.tensor([.95,.1],dtype=torch.double)
    expected = (qb*joint_teacher_pg_terms(live/qb,rewards,clip)).sum()
    acquired = live.new_zeros(())
    for panel in product(range(2),repeat=2):
        columns = torch.tensor(panel)
        probs = selector[columns]/selector[columns].sum()
        for index,solution in enumerate(panel):
            w = acquisition_index_weights(probs[None],torch.tensor([index]))
            term = acquisition_ppo_actor(live[solution:solution+1]/qb[solution],rewards[solution:solution+1],w,clip)
            acquired = acquired+qb[columns].prod()*probs[index]*term
    torch.testing.assert_close(acquired,expected)
    torch.testing.assert_close(torch.autograd.grad(acquired,live)[0],torch.autograd.grad(expected,live)[0])


@pytest.mark.parametrize('sampler', ['panel','rejection'])
def test_acquisition_spends_fe_on_selected_endpoints_and_restores_state(tmp_path,monkeypatch,sampler):
    cfg = Config(actor_objective='acquisition-ppo',transfer_teacher='classifier',n=6,epistasis=1,
                 budget=13,batch_size=4,hidden=5,layers=1,ppo_epochs=2,device='cpu',
                 classifier_steps=2,classifier_warmup_fe=4,classifier_batch_size=5,teacher_candidates=8,
                 acquisition_sampler=sampler,acquisition_max_blocks=2 if sampler=='rejection' else 8,
                 out=str(tmp_path/'run')).validate()
    evaluate = EvaluationCounter.evaluate
    fit = PairwiseClassifierTeacher.fit
    select = AcquisitionPanel.select
    calls,selected,past = [],[],[]
    probe = []

    def observe_fit(teacher,*args):
        assert teacher.past_fe==sum(map(len,calls))
        assert len(teacher.fitness_history)==teacher.past_fe
        assert all(not validation_key(k) for k,_ in teacher.training)
        assert all(validation_key(k) for k,_ in teacher.validation)
        past.append(teacher.past_fe)
        return fit(teacher,*args)

    def observe_select(teacher,*args):
        assert teacher.past_fe==sum(map(len,calls))
        context = select(teacher,*args)
        probe.append(context)
        selected.append(context.endpoints.detach().clone())
        return context

    def observe_evaluate(counter,X):
        calls.append(X.detach().clone())
        if probe:
            assert X is probe.pop().endpoints
        return evaluate(counter,X)

    monkeypatch.setattr(PairwiseClassifierTeacher,'fit',observe_fit)
    monkeypatch.setattr(AcquisitionPanel,'select',staticmethod(observe_select))
    monkeypatch.setattr(EvaluationCounter,'evaluate',observe_evaluate)
    result = train(cfg)
    assert [len(x) for x in calls]==[4,4,4,1]
    assert past==[0,4,8,12] and len(selected)==3
    assert result['fe']==result['objective_evaluations']==13
    assert result['teacher_audit_oracle_evaluations_total']==9
    assert result['teacher_audit_pairs_total']==9
    assert cfg.teacher_score_transform=='exponential' and cfg.teacher_score_power==100
    assert 0<=result['acquisition_score_p10']<=result['acquisition_score_p99']<=1
    if sampler=='rejection':
        assert 1<=result['acquisition_rejection_blocks']<=2
    assert 0<=result['teacher_audit_accuracy_overall']<=1
    assert result['generator_updates']==8
    for actual,expected in zip(calls[1:],selected,strict=True):
        torch.testing.assert_close(actual,expected)
    assert 'acquisition_weight_ess=' in (tmp_path/'run/metrics.txt').read_text()

    _,payload = load_checkpoint(tmp_path/'run/checkpoint.pt')
    classifier = payload['restored_classifier']
    assert len(classifier.fitness_history)==13 and classifier.optimizer.state
    classifier.fitness_history = [1.,2.,2.,3.]
    torch.testing.assert_close(classifier.rank_rewards(torch.tensor([0.,2.,4.])),
                               torch.tensor([-1.,0.,1.],dtype=torch.double))
    restored = ConditionalOLCO(cfg,2,'cpu')
    restored.load_round_state(payload)
    first = restored.sample_solutions(2)
    first_weights = restored._acquisition.weights.clone()
    restored.load_round_state(payload)
    torch.testing.assert_close(restored.sample_solutions(2),first)
    torch.testing.assert_close(restored._acquisition.weights,first_weights)
