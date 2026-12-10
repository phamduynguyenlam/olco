"""--classifier-min-distance: close improvements are negatives for the pairwise classifier."""
import csv
import json

import pytest
import torch

from conditional_transfer.classifier import PairwiseClassifierTeacher, PairwiseImprovementClassifier, far_enough
from conditional_transfer.improvement_teacher import SampledTeacherContext
from environment.runner import train
from main_olco import Config, parser
from utils.olco_utils import make_policy, policy_metadata


def config(**overrides):
    settings = dict(algorithm='sequential-ct-nll',n=6,epistasis=1,hidden=5,classifier_warmup_fe=0,margin_mode='zero',
                    classifier_batch_size=256,teacher_candidates=16,device='cpu',classifier_min_distance=3)
    settings.update(overrides)
    return Config(**settings).validate()


def test_flag_defaults_off_and_is_hidden_from_existing_configs():
    for algorithm in ('sequential-ct-nll','classifier-ct-nll','acquisition-ppo','teacher-nll','replay-ct-nll'):
        settings = Config(algorithm=algorithm).validate().to_dict()
        assert 'classifier_min_distance' not in settings
    assert config().to_dict()['classifier_min_distance']==3
    assert parser().parse_args(['--classifier-min-distance','8']).classifier_min_distance==8


@pytest.mark.parametrize('overrides',[dict(classifier_min_distance=-1),dict(classifier_min_distance=7),
                                      dict(algorithm='replay-ct-nll'),dict(algorithm='teacher-nll')])
def test_invalid_settings_are_rejected(overrides):
    with pytest.raises(ValueError):
        config(**overrides)


def test_far_enough():
    a = torch.tensor([[0,0,0,0,0,0]])
    x = torch.tensor([[1,0,0,0,0,0],[1,1,1,0,0,0],[1,1,1,1,1,1]])
    assert far_enough(x,a,3).tolist()==[False,True,True]
    assert far_enough(x,a,0).all()


def test_close_improvements_are_negative_labels():
    cfg = config()
    classifier = PairwiseClassifierTeacher(cfg,(2,)*6,'cpu')
    classifier.s0 = 1.
    # Fitness = number of ones, so every pair with more ones improves.
    solutions = [tuple(int(b) for b in f'{v:06b}') for v in range(64)]
    split = [(bytes(s),float(sum(s))) for s in solutions]
    captured = {}

    def bce(logits, labels):
        captured['labels'] = labels
        return logits.sum()*0
    classifier.bce = bce
    classifier._pair_metrics(split,None,torch.Generator().manual_seed(0),None)
    rows = torch.randint(64,(2,256),generator=torch.Generator().manual_seed(0)).flatten().tolist()
    x = torch.tensor([solutions[i] for i in rows[:256]])
    y = torch.tensor([solutions[i] for i in rows[256:]])
    improve = x.sum(1)>y.sum(1)
    far = (x!=y).sum(1)>=3
    expected = (improve&far).float()
    torch.testing.assert_close(captured['labels'],expected)
    assert (improve&~far).any() and expected.sum()<improve.sum()  # close improvements were relabeled


def test_model_sees_the_distance_and_panel_matches_pairs():
    model = PairwiseImprovementClassifier((2,)*6,7,distance_feature=True)
    assert model.head[0].in_features==2*7+2
    candidates = torch.randint(2,(5,6),generator=torch.Generator().manual_seed(1))
    anchors = torch.randint(2,(3,6),generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        panel = model.panel_logits(candidates,anchors,.1)
        pairs = torch.stack([model(candidates,anchor.expand(5,-1),.1) for anchor in anchors])
    torch.testing.assert_close(panel,pairs)
    # Off: the head keeps its original width (same parameter initialization as before).
    off = PairwiseClassifierTeacher(config(classifier_min_distance=0),(2,)*6,'cpu').model
    assert off.head[0].in_features==2*128+1 and not off.distance_feature


def test_empirical_teacher_skips_close_improvements():
    cfg = config(sequential_teacher='empirical',latent_dim=0)
    classifier = PairwiseClassifierTeacher(cfg,(2,)*6,'cpu')
    pool = torch.tensor([[1,0,0,0,0,0],[1,1,1,0,0,0]])
    for row,fitness in zip(pool.tolist(),(1.,3.)):
        classifier.known_fitness[bytes(row)] = fitness
    policy = make_policy(cfg,2,'cpu')
    policy.sample = lambda latent,generator=None: pool.repeat(8,1)
    panel = SampledTeacherContext.from_known_fitness(classifier,policy,torch.zeros(1,6,dtype=torch.long),
                                                     torch.tensor([0.]),torch.Generator())
    # Both candidates improve on the all-zero anchor, but only the 3-bit move is far enough.
    weights = panel.weights[0].view(8,2)
    assert (weights[:,0]==0).all() and (weights[:,1]>0).all()


def test_sequential_run_with_min_distance(tmp_path):
    cfg = config(n=8,classifier_min_distance=2,budget=24,batch_size=4,ppo_epochs=2,sequential_nll_epochs=2,
                 sequential_kl_samples=3,classifier_steps=2,classifier_warmup_fe=4,classifier_batch_size=6,
                 teacher_candidates=16,margin_mode='positive',classifier_margin_schedule='warmup-range',
                 out=str(tmp_path/'run'))
    result = train(cfg)
    assert result['fe']==24
    with (tmp_path/'run'/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert any(row['teacher_status']=='active' for row in rows)
    saved = json.loads((tmp_path/'run'/'config.json').read_text())
    assert saved['classifier_min_distance']==2 and saved['improvement_label'].endswith('>=2')
    meta = policy_metadata(make_policy(cfg,2,'cpu'),cfg)
    assert meta['classifier_distance_feature'].startswith('normalized-hamming')
