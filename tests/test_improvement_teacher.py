"""Teacher-panel weighting, sampled gradients and algorithm-level checks."""
import csv
from dataclasses import replace
import math

import pytest
import torch

from conditional_transfer.classifier import PairwiseClassifierTeacher
from conditional_transfer.improvement_teacher import (SampledTeacherContext, log_teacher_score,
    normalized_teacher_weights, whole_solution_mixture)
from environment.runner import train
from main_olco import Config
from utils.checkpoints import load_checkpoint
from utils.logging_utils import EvaluationCounter
from utils.loss import sampled_endpoint_nll


def test_proposal_correction_mixture_and_matching_cancel():
    behavior = torch.tensor([.75,.25],dtype=torch.double)
    scores = torch.tensor([[.2,.8],[.7,.3]],dtype=torch.double)
    logits = scores.logit().requires_grad_()
    log_scores = log_teacher_score(logits,'exponential',2.,0.)
    proposal = whole_solution_mixture(behavior.log(),-math.log(2),.2)
    torch.testing.assert_close(proposal.exp(),torch.tensor([.7,.3],dtype=torch.double))
    panel = torch.tensor([0]*7+[1]*3)
    _,weights = normalized_teacher_weights(log_scores[:,panel],-math.log(2),proposal[panel])
    combined = weights.new_zeros(2,2).scatter_add_(1,panel.expand(2,-1),weights)
    torch.testing.assert_close(combined,(2*scores).softmax(1))
    _,direct = normalized_teacher_weights(log_scores)
    torch.testing.assert_close(direct,(2*scores).softmax(1))
    _,cancel = normalized_teacher_weights(log_scores,behavior.log(),behavior.log())
    torch.testing.assert_close(direct,cancel)
    assert not weights.requires_grad and logits.grad is None


def test_zero_mass_skips_rows_and_score_transforms():
    logits = torch.tensor([[-torch.inf,-torch.inf],[0.,1.]],dtype=torch.double)
    score = log_teacher_score(logits,'identity',1.,0.)
    rows,weights = normalized_teacher_weights(score)
    assert rows.tolist()==[1]
    torch.testing.assert_close(weights[0],logits[1].sigmoid()/logits[1].sigmoid().sum())
    rows,weights = normalized_teacher_weights(score,credible=torch.tensor([True,False]))
    assert rows.numel()==0 and weights.shape==(0,2)
    torch.testing.assert_close(log_teacher_score(logits[1],'power',3.,0.).exp(),logits[1].sigmoid().pow(3))


def test_expected_sampled_nll_gradient_equals_full_panel():
    theta = torch.tensor([.2,-.3],dtype=torch.double,requires_grad=True)
    logs = theta.log_softmax(0)
    candidates = torch.tensor([0,1,1])
    weights = torch.tensor([[.3,.5,.2],[.6,.1,.3]],dtype=torch.double)
    exact = -(weights*logs[candidates]).sum(1).mean()
    expected_sampling = theta.new_zeros(())
    for i in range(3):
        for j in range(3):
            endpoint_loss = sampled_endpoint_nll(logs[candidates[[i,j]]])
            expected_sampling += weights[0,i]*weights[1,j]*endpoint_loss
    torch.testing.assert_close(expected_sampling,exact)
    torch.testing.assert_close(torch.autograd.grad(expected_sampling,theta,retain_graph=True)[0],
                               torch.autograd.grad(exact,theta)[0])


def test_pairwise_inference_uses_encodings_and_margin_only():
    cfg = Config(algorithm='teacher-nll',classifier_type='pairwise',n=3)
    clf = PairwiseClassifierTeacher(cfg,(2,)*3,'cpu')
    anchors = torch.tensor([[1,0,1],[0,1,0]])
    candidates = torch.tensor([[0,0,0],[1,1,1],[1,0,0]])
    logits = clf.model.panel_logits(candidates,anchors,.2)
    assert logits.shape==(2,3)
    expected = torch.stack([clf.model(candidates,y.expand_as(candidates),.2) for y in anchors])
    torch.testing.assert_close(logits,expected)


@pytest.mark.parametrize('classifier_type',['threshold','pairwise'])
def test_population_budget_and_resampling(tmp_path,monkeypatch,classifier_type):
    cfg = Config(algorithm='teacher-nll',classifier_type=classifier_type,n=8,epistasis=1,hidden=5,
        classifier_warmup_fe=5,classifier_steps=2,classifier_batch_size=6,classifier_margin_schedule='fixed',
        teacher_candidates=12,budget=16,batch_size=5,ppo_epochs=3,teacher_audit=False,
        device='cpu',out=str(tmp_path/'run'))
    sample = SampledTeacherContext.sample_indices
    calls = []

    def record(panel,count,rng):
        calls.append((panel,rng))
        return sample(panel,count,rng)

    monkeypatch.setattr(SampledTeacherContext,'sample_indices',record)
    objective = EvaluationCounter.evaluate
    sizes = []
    def evaluate(counter,X):
        sizes.append(len(X))
        return objective(counter,X)
    monkeypatch.setattr(EvaluationCounter,'evaluate',evaluate)
    result = train(cfg)
    assert sizes==[5,5,5,1]
    assert result['fe']==result['objective_evaluations']==16
    assert result['teacher_train_endpoints']==6 and result['generator_updates']==12
    assert len(calls)==12
    for group in (calls[:4],calls[4:8],calls[8:]):
        assert all(panel is group[0][0] for panel,_ in group)
        assert group[0][1] is not group[1][1]
        assert all(rng is group[1][1] for _,rng in group[1:])
    _,payload = load_checkpoint(tmp_path/'run'/'checkpoint.pt')
    assert payload['restored_classifier'].past_fe==16


@pytest.mark.parametrize('algorithm',['replay-ct-nll','teacher-nll'])
def test_runner_resume_reproduces_uninterrupted_rounds(tmp_path,monkeypatch,algorithm):
    import environment.continuous_runner as runner
    cfg = Config(algorithm=algorithm,n=6,epistasis=1,budget=13,batch_size=4,hidden=5,
        ppo_epochs=2,classifier_steps=2,classifier_warmup_fe=4,classifier_batch_size=6,teacher_candidates=12,
        classifier_margin_schedule='fixed',save_every=2,device='cpu',out=str(tmp_path/'reference'))
    reference = train(cfg)
    save = runner.save_checkpoint
    def interrupt(path,payload):
        save(path,payload)
        if payload['step']==2:
            raise InterruptedError('test interruption after checkpoint')
    with monkeypatch.context() as patch:
        patch.setattr(runner,'save_checkpoint',interrupt)
        with pytest.raises(InterruptedError):
            train(replace(cfg,out=str(tmp_path/'interrupted')))
    _,payload = load_checkpoint(tmp_path/'interrupted'/'checkpoint.pt')
    resumed = train(replace(cfg,out=str(tmp_path/'resumed')),payload)
    assert resumed['fe']==reference['fe'] and resumed['best_solution']==reference['best_solution']
    assert resumed['generator_updates']==reference['generator_updates']
    expected,_ = load_checkpoint(tmp_path/'reference'/'checkpoint.pt')
    actual,_ = load_checkpoint(tmp_path/'resumed'/'checkpoint.pt')
    for left,right in zip(expected.parameters(),actual.parameters(),strict=True):
        torch.testing.assert_close(left,right,rtol=0,atol=0)
    with (tmp_path/'resumed'/'metrics.csv').open() as f:
        assert [row['fe'] for row in csv.DictReader(f)]==['12','13']
