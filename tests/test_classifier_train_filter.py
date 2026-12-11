"""Distance selects supervised pairs; it is never a negative fitness label."""
from dataclasses import replace
import csv
import json

import pytest
import torch

from conditional_transfer.classifier import PairwiseClassifierTeacher
from environment.runner import train
from main_olco import Config


def config(**kw):
    return Config(**(dict(algorithm='sequential-ct-nll',n=6,epistasis=1,hidden=5,layers=1,
        classifier_hidden=8,classifier_min_distance=3,classifier_distance_mode='train-filter',
        classifier_batch_size=256,classifier_steps=2,classifier_warmup_fe=0,
        margin_mode='zero',device='cpu')|kw)).validate()


def test_filter_keeps_only_distant_pairs_and_fitness_labels():
    cfg=config()
    teacher=PairwiseClassifierTeacher(cfg,(2,)*6,'cpu')
    teacher.s0=1.
    solutions=torch.tensor([[int(b) for b in f'{i:06b}'] for i in range(64)])
    split=[(bytes(x),float(sum(x))) for x in solutions.tolist()]
    captured={}
    original=teacher.model.forward
    def forward(x,y,*args,**kwargs):
        captured.update(x=x,y=y)
        return original(x,y,*args,**kwargs)
    teacher.model.forward=forward
    def bce(logits,labels):
        captured['labels']=labels
        return torch.nn.functional.binary_cross_entropy_with_logits(logits,labels)
    teacher.bce=bce
    teacher._pair_metrics(split,None,torch.Generator().manual_seed(0),None)
    x,y=captured['x'],captured['y']
    assert 0<len(x)<256
    assert ((x!=y).sum(-1)>=3).all()
    torch.testing.assert_close(captured['labels'],(x.sum(-1)>y.sum(-1)).float())
    assert captured['labels'].sum()>0 and (captured['labels']==0).any()


def test_empty_filter_skips_fit_and_validation_without_nan():
    teacher=PairwiseClassifierTeacher(config(),(2,)*6,'cpu')
    teacher.training=[(bytes([0]*6),0.),(bytes([1,0,0,0,0,0]),1.)]
    teacher.validation=teacher.training.copy()
    before={k:v.clone() for k,v in teacher.model.state_dict().items()}
    metrics=teacher.fit(None,torch.Generator().manual_seed(0),torch.Generator().manual_seed(1))
    assert not metrics['transfer_classifier_ready']
    assert metrics['transfer_classifier_status']=='no-eligible-training-pairs'
    assert metrics['transfer_classifier_steps']==0
    assert metrics['transfer_classifier_filtered_train_pairs']==0
    assert metrics['transfer_classifier_filtered_validation_pairs']==0
    assert metrics['transfer_classifier_validation_bce'] is None
    assert all(torch.equal(v,before[k]) for k,v in teacher.model.state_dict().items())


def test_checkpoint_mode_and_old_default():
    teacher=PairwiseClassifierTeacher(config(),(2,)*6,'cpu')
    state=teacher.state_dict()
    restored=PairwiseClassifierTeacher(config(),(2,)*6,'cpu')
    restored.load_state_dict(state)
    old=PairwiseClassifierTeacher(replace(config(),classifier_distance_mode='label'),(2,)*6,'cpu')
    with pytest.raises(ValueError,match='distance mode'):
        old.load_state_dict(state)
    assert 'classifier_distance_mode' not in Config().to_dict()


def test_sequential_filter_metadata_and_budget(tmp_path):
    cfg=config(budget=16,batch_size=4,ppo_epochs=2,sequential_nll_epochs=2,
               teacher_candidates=16,out=str(tmp_path/'run'),teacher_audit=True)
    result=train(cfg)
    assert result['fe']==result['objective_evaluations']==16
    saved=json.loads((tmp_path/'run/config.json').read_text())
    assert saved['improvement_label']=="f(x')>f(x)+tau"
    assert saved['classifier_training_filter']=="hamming(x',x)>=3"
    rows=list(csv.DictReader((tmp_path/'run/metrics.csv').open()))
    assert any(float(r['transfer_classifier_filtered_train_pairs'] or 0)>0 for r in rows)


@pytest.mark.parametrize('changes',[dict(classifier_type='threshold'),dict(classifier_min_distance=0),
    dict(classifier_distance_schedule='adaptive'),dict(classifier_signal='rank')])
def test_invalid_filter_configuration(changes):
    with pytest.raises(ValueError,match='train-filter'):
        config(**changes)
