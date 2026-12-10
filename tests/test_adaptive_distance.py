"""--classifier-distance-schedule adaptive: D grows with FE and with search stalls, scaled by n."""
import csv
import json

import pytest
import torch

from conditional_transfer.classifier import DISTANCE_FIELDS, PairwiseClassifierTeacher
from environment.runner import train
from main_olco import Config, parser
from utils.olco_utils import make_policy, policy_metadata


def config(**overrides):
    settings = dict(algorithm='sequential-ct-nll',n=100,epistasis=1,hidden=5,classifier_warmup_fe=0,
                    margin_mode='zero',classifier_batch_size=64,teacher_candidates=16,device='cpu',budget=1000,
                    classifier_distance_schedule='adaptive',classifier_distance_step_fraction=.05,
                    classifier_distance_max_fraction=.2,classifier_distance_fe_fraction=.1,
                    classifier_distance_stall_fe=100)
    settings.update(overrides)
    return Config(**settings).validate()


def teacher(cfg):
    return PairwiseClassifierTeacher(cfg,(2,)*cfg.n,'cpu')


def feed(classifier, best, count=50):
    rewards = torch.full((count,),float(best))
    rewards[0] = best
    rewards[1:] = best-1
    solutions = torch.randint(2,(count,classifier.config.n),generator=torch.Generator().manual_seed(classifier.past_fe))
    classifier.observe(solutions,rewards)


def test_flags_default_off_and_hidden():
    for algorithm in ('sequential-ct-nll','classifier-ct-nll','acquisition-ppo','replay-ct-nll'):
        saved = Config(algorithm=algorithm).validate().to_dict()
        assert not any(key.startswith('classifier_distance_') for key in saved)
    saved = config().to_dict()
    assert saved['classifier_distance_schedule']=='adaptive' and saved['classifier_distance_stall_fe']==100
    args = parser().parse_args(['--classifier-distance-schedule','adaptive','--classifier-distance-stall-fe','200'])
    assert args.classifier_distance_schedule=='adaptive' and args.classifier_distance_stall_fe==200


@pytest.mark.parametrize('overrides',[dict(classifier_min_distance=3),dict(algorithm='replay-ct-nll'),
                                      dict(classifier_distance_step_fraction=0),dict(classifier_distance_max_fraction=0),
                                      dict(classifier_distance_fe_fraction=1.5),dict(classifier_distance_stall_fe=0)])
def test_invalid_settings_are_rejected(overrides):
    with pytest.raises(ValueError):
        config(**overrides)


def test_distance_scales_with_n():
    small,large = teacher(config(n=20)),teacher(config(n=200))
    assert (small.distance_step,small.distance_cap)==(1,4)
    assert (large.distance_step,large.distance_cap)==(10,40)
    for classifier in (small,large):
        classifier.past_fe = 1000
    assert (small.distance_from_fe,large.distance_from_fe)==(2,20)


def test_fe_ramp_starts_at_zero_and_reaches_fraction_of_n():
    classifier = teacher(config())
    assert classifier.min_distance==0
    classifier.past_fe = 500
    assert classifier.min_distance==5
    classifier.past_fe = 5000  # past the budget: the ramp stays at fe_fraction * n
    assert classifier.min_distance==10


def test_stall_raises_distance_and_improvement_resets_it():
    classifier = teacher(config(classifier_distance_fe_fraction=0))
    feed(classifier,1.)                              # FE 50: first best
    assert classifier.stall_level==0 and classifier.min_distance==0
    feed(classifier,1.)                              # FE 100: stalled 50 FE
    assert classifier.stall_level==0
    feed(classifier,1.)                              # FE 150: stalled 100 FE -> raise
    assert classifier.stall_level==1 and classifier.min_distance==5
    feed(classifier,1.)                              # FE 200: 50 FE since raise
    assert classifier.stall_level==1
    for level in (2,3,4,5):
        feed(classifier,1.)
        feed(classifier,1.)
        assert classifier.stall_level==level
    assert classifier.min_distance==20                # capped at max_fraction * n
    feed(classifier,2.)                              # new best
    assert classifier.stall_level==0 and classifier.min_distance==0
    assert classifier.last_improvement_fe==classifier.past_fe


def test_head_receives_distance_and_level_inputs():
    classifier = teacher(config(n=10))
    model = classifier.model
    assert model.distance_feature and model.min_distance_feature
    assert model.head[0].in_features==2*classifier.config.classifier_hidden+3
    classifier.stall_level = 2
    assert classifier.distance_inputs()==dict(normalized_min_distance=classifier.min_distance/10)
    x = torch.randint(2,(4,10),generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        low = model(x,x.flip(0),.1,normalized_min_distance=0.)
        high = model(x,x.flip(0),.1,normalized_min_distance=.5)
    assert not torch.allclose(low,high)


def test_labels_use_current_distance():
    classifier = teacher(config(n=6,classifier_distance_step_fraction=.5,classifier_distance_max_fraction=1.,
                                classifier_distance_fe_fraction=0))
    classifier.s0 = 1.
    classifier.stall_level = 1  # D = 3
    assert classifier.min_distance==3
    solutions = [tuple(int(b) for b in f'{v:06b}') for v in range(64)]
    split = [(bytes(s),float(sum(s))) for s in solutions]
    captured = {}

    def bce(logits, labels):
        captured['labels'] = labels
        return logits.sum()*0
    classifier.bce = bce
    classifier._pair_metrics(split,None,torch.Generator().manual_seed(0),None)
    rows = torch.randint(64,(2,64),generator=torch.Generator().manual_seed(0)).flatten().tolist()
    x = torch.tensor([solutions[i] for i in rows[:64]])
    y = torch.tensor([solutions[i] for i in rows[64:]])
    expected = ((x.sum(1)>y.sum(1))&((x!=y).sum(1)>=3)).float()
    torch.testing.assert_close(captured['labels'],expected)


def test_schedule_state_round_trips():
    classifier = teacher(config(classifier_distance_fe_fraction=0))
    for _ in range(3):
        feed(classifier,1.)
    restored = teacher(config(classifier_distance_fe_fraction=0))
    restored.load_state_dict(classifier.state_dict())
    assert (restored.best_fitness,restored.last_improvement_fe,restored.last_raise_fe,restored.stall_level)==\
        (classifier.best_fitness,classifier.last_improvement_fe,classifier.last_raise_fe,1)
    state = classifier.state_dict()
    del state['distance_schedule']
    with pytest.raises(ValueError):
        teacher(config(classifier_distance_fe_fraction=0)).load_state_dict(state)


def test_sequential_run_logs_distance(tmp_path):
    cfg = config(n=8,budget=40,batch_size=4,ppo_epochs=2,sequential_nll_epochs=2,sequential_kl_samples=3,
                 classifier_steps=2,classifier_warmup_fe=4,classifier_batch_size=6,teacher_candidates=16,
                 margin_mode='positive',classifier_margin_schedule='warmup-range',classifier_distance_stall_fe=8,
                 out=str(tmp_path/'run'))
    assert train(cfg)['fe']==40
    with (tmp_path/'run'/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert set(DISTANCE_FIELDS)<=set(rows[0])
    assert any(row['teacher_status']=='active' for row in rows)
    assert all(row['transfer_classifier_min_distance']!='' for row in rows)
    saved = json.loads((tmp_path/'run'/'config.json').read_text())
    assert saved['improvement_label'].endswith('D_t') and 'stall_level' in saved['classifier_distance_rule']
    meta = policy_metadata(make_policy(cfg,2,'cpu'),cfg)
    assert 'D_t/n' in meta['classifier_distance_feature']
