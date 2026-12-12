"""RL-EDA style random generation orders and the diversity-oriented teacher panel options."""
import csv
import json

import pytest
import torch

from conditional_transfer.classifier import EXTRA_CANDIDATE_FIELDS, PANEL_CAP_FIELDS, PairwiseClassifierTeacher
from environment.runner import train
from main_olco import Config, parser
from utils.continuous_policy import ContinuousARPolicy
from utils.olco_utils import make_policy, policy_metadata


def config(**overrides):
    settings = dict(algorithm='sequential-ct-nll',n=8,epistasis=1,hidden=5,device='cpu',budget=40,batch_size=4,
                    ppo_epochs=2,sequential_nll_epochs=2,sequential_kl_samples=3,classifier_steps=2,
                    classifier_warmup_fe=4,classifier_batch_size=6,teacher_candidates=16,margin_mode='positive',
                    classifier_margin_schedule='warmup-range')
    settings.update(overrides)
    return Config(**settings).validate()


# --- random generation order ---------------------------------------------------------------

@pytest.mark.parametrize('latent_dim',[0,3])
def test_sampled_log_probs_match_scoring_under_the_row_order(latent_dim):
    torch.manual_seed(0)
    policy = ContinuousARPolicy(7,latent_dim,9,1,4,uniform_mix=.01,random_order=True)
    assert policy.conditioning_dim==latent_dim+7
    U = torch.randn(12,policy.conditioning_dim)
    X,logs = policy.sample(U,return_action_log_probs=True)
    scored = policy.action_logits(X,U).log_softmax(-1).gather(-1,X[...,None]).squeeze(-1)
    torch.testing.assert_close(logs,scored)
    torch.testing.assert_close(policy.log_prob(X,U),scored.sum(-1).double())


def test_increasing_keys_reproduce_the_natural_order():
    torch.manual_seed(1)
    natural = ContinuousARPolicy(6,2,8,1,4,uniform_mix=.01)
    shuffled = ContinuousARPolicy(6,2,8,1,4,uniform_mix=.01,random_order=True)
    shuffled.load_state_dict(natural.state_dict())
    U = torch.randn(5,2)
    X = torch.randint(2,(5,6))
    keys = torch.arange(6.).expand(5,-1)
    torch.testing.assert_close(shuffled.action_logits(X,torch.cat([U,keys],1)),natural.action_logits(X,U))
    torch.testing.assert_close(shuffled.sample(torch.cat([U,keys],1),generator=torch.Generator().manual_seed(3)),
                               natural.sample(U,generator=torch.Generator().manual_seed(3)))


def test_order_changes_the_conditionals():
    torch.manual_seed(2)
    policy = ContinuousARPolicy(6,0,8,1,4,uniform_mix=.01,random_order=True)
    X = torch.randint(2,(1,6))
    forward,backward = torch.arange(6.)[None],torch.arange(6.).flip(0)[None]
    a,b = policy.action_logits(X,forward),policy.action_logits(X,backward)
    # The first variable of each order sees nothing, so only its column is order-independent of the prefix.
    assert not torch.allclose(a,b)


def test_natural_policy_is_unchanged_by_the_option():
    cfg = Config(algorithm='sequential-ct-nll',n=6).validate()
    policy = make_policy(cfg,2)
    assert not policy.random_order and policy.conditioning_dim==0
    assert 'generation_order' not in cfg.to_dict()
    assert policy_metadata(policy,cfg)['order']=='fixed-natural'


@pytest.mark.parametrize('overrides',[dict(algorithm='replay-ct-nll'),dict(algorithm='acquisition-nll'),
                                      dict(teacher_prior_temperature=.5)])
def test_random_order_rejected_where_unsupported(overrides):
    with pytest.raises(ValueError):
        config(generation_order='random',**overrides)


def test_random_order_enables_cross_training_without_a_latent():
    cfg = config(generation_order='random',cross_training='prior',latent_refresh_every=1,sequential_latent='fresh')
    saved = cfg.to_dict()
    assert saved['generation_order']=='random' and saved['sequential_latent']=='fresh'
    assert parser().parse_args(['--generation-order','random']).generation_order=='random'
    with pytest.raises(ValueError):
        config(cross_training='prior')  # neither a latent nor random order


def test_sequential_run_with_random_order_cross_training(tmp_path):
    cfg = config(generation_order='random',cross_training='prior',latent_refresh_every=1,sequential_latent='fresh',
                 out=str(tmp_path/'run'))
    assert train(cfg)['fe']==40
    with (tmp_path/'run'/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert any(row['teacher_status']=='active' for row in rows)
    assert all(float(row['latent_refreshes'])==2 and float(row['training_latent_l2'])>0 for row in rows)
    saved = json.loads((tmp_path/'run'/'config.json').read_text())
    assert saved['order'].startswith('random-per-sample') and saved['training_latent']=='prior'


# --- diversity-oriented panel options -------------------------------------------------------

def teacher(**overrides):
    cfg = config(**overrides)
    classifier = PairwiseClassifierTeacher(cfg,(2,)*cfg.n,'cpu')
    solutions = torch.tensor([[int(b) for b in f'{v:08b}'] for v in range(0,256,7)])
    classifier.observe(solutions,solutions.sum(1).double())
    return classifier


def test_best_neighbours_are_unevaluated_one_flips_of_the_best():
    classifier = teacher(teacher_best_neighbors=True)
    extras,info = classifier.panel_extras(torch.Generator().manual_seed(0))
    best = classifier.elite_solutions(1)[0]
    assert info['teacher_best_neighbor_candidates']==len(extras)>0
    assert ((extras!=best).sum(1)==1).all()
    keys = {bytes(row.tolist()) for row in extras}
    assert not keys & set(classifier.known_fitness)


def test_perturbations_flip_exactly_max_1_d_bits_of_an_elite():
    classifier = teacher(teacher_perturb_candidates=20,classifier_min_distance=3)
    extras,info = classifier.panel_extras(torch.Generator().manual_seed(0))
    assert len(extras)==20 and info['teacher_perturb_bits']==3
    elites = classifier.elite_solutions(classifier.ELITE_BASES)
    distances = (extras[:,None]!=elites[None]).sum(-1)
    assert (distances==3).any(1).all()


def test_adaptive_perturbations_wait_for_a_stall():
    classifier = teacher(teacher_perturb_candidates=5,classifier_distance_schedule='adaptive')
    extras,info = classifier.panel_extras(torch.Generator().manual_seed(0))
    assert extras is None and info['teacher_perturb_candidates']==0
    classifier.stall_level = 1
    extras,info = classifier.panel_extras(torch.Generator().manual_seed(0))
    assert len(extras)==5 and info['teacher_perturb_bits']==max(1,classifier.min_distance)


def test_categorical_best_neighbours_enumerate_all_alternatives_and_exclude_archive():
    classifier = PairwiseClassifierTeacher(config(n=3,teacher_best_neighbors=True),(2,3,3),'cpu')
    classifier.observe(torch.tensor([[0,2,1],[1,2,1]]),torch.tensor([2.,1.]))
    extras,info = classifier.panel_extras(torch.Generator().manual_seed(0))
    assert {tuple(row.tolist()) for row in extras}=={(0,0,1),(0,1,1),(0,2,0),(0,2,2)}
    assert info['teacher_best_neighbor_candidates']==4


@pytest.mark.parametrize('distance',[1,6,26])
def test_nas_perturbations_change_exact_distance_and_respect_support(distance):
    sizes = (2,)*21+(3,)*5
    classifier = PairwiseClassifierTeacher(config(n=26,classifier_min_distance=distance,
        teacher_perturb_candidates=128),sizes,'cpu')
    base = torch.tensor([[0]*21+[2]*5])
    classifier.observe(base,torch.tensor([1.]))
    extras,info = classifier.panel_extras(torch.Generator().manual_seed(9))
    assert ((extras!=base).sum(1)==min(distance,26)).all()
    assert (extras>=0).all() and (extras<torch.tensor(sizes)).all()
    assert info['teacher_perturb_bits']==min(distance,26)


def test_binary_perturbations_preserve_legacy_draws():
    classifier = teacher(teacher_perturb_candidates=20,classifier_min_distance=3)
    rng = torch.Generator().manual_seed(11)
    elites = classifier.elite_solutions(classifier.ELITE_BASES)
    expected = elites[torch.randint(len(elites),(20,),generator=rng)].clone()
    flips = torch.rand(20,8,generator=rng).argsort(-1)[:,:3]
    expected.scatter_(1,flips,1-expected.gather(1,flips))
    actual,_ = classifier.panel_extras(torch.Generator().manual_seed(11))
    assert torch.equal(actual,expected)


def test_panel_quantile_caps_the_distance():
    classifier = teacher(classifier_min_distance=6,classifier_distance_panel_quantile=.5)
    assert classifier.min_distance==6 and classifier.model.min_distance_feature
    anchors = torch.zeros(2,8,dtype=torch.long)
    pool = torch.tensor([[1]*k+[0]*(8-k) for k in (1,2,3,4)])
    classifier.observe_panel(pool,anchors)
    assert classifier.panel_distance_cap==2 and classifier.min_distance==2 and classifier.scheduled_distance==6
    assert classifier.distance_inputs()==dict(normalized_min_distance=2/8)
    restored = teacher(classifier_min_distance=6,classifier_distance_panel_quantile=.5)
    restored.load_state_dict(classifier.state_dict())
    assert restored.panel_distance_cap==2


@pytest.mark.parametrize('overrides',[dict(classifier_distance_panel_quantile=.5),
                                      dict(classifier_distance_panel_quantile=1.5,classifier_min_distance=2),
                                      dict(teacher_perturb_candidates=-1),
                                      dict(teacher_perturb_candidates=4,sequential_teacher='empirical'),
                                      dict(teacher_best_neighbors=True,algorithm='acquisition-nll'),
                                      dict(teacher_best_neighbors=True,latent_dim=2,sequential_latent='panel')])
def test_invalid_panel_options_are_rejected(overrides):
    with pytest.raises(ValueError):
        config(**overrides)


def test_options_are_hidden_when_off():
    saved = Config(algorithm='sequential-ct-nll').validate().to_dict()
    for name in ('classifier_distance_panel_quantile','teacher_perturb_candidates','teacher_best_neighbors'):
        assert name not in saved


def test_sequential_run_with_all_panel_options(tmp_path):
    cfg = config(generation_order='random',classifier_distance_schedule='adaptive',classifier_distance_stall_fe=4,
                 classifier_distance_panel_quantile=.9,teacher_perturb_candidates=6,teacher_best_neighbors=True,
                 out=str(tmp_path/'run'))
    assert train(cfg)['fe']==40
    with (tmp_path/'run'/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert set(PANEL_CAP_FIELDS)|set(EXTRA_CANDIDATE_FIELDS)<=set(rows[0])
    active = [row for row in rows if row['teacher_status']=='active']
    assert active and any(int(row['teacher_best_neighbor_candidates'])>0 for row in active)
    saved = json.loads((tmp_path/'run'/'config.json').read_text())
    assert 'teacher_best_neighbors' in saved and 'classifier_distance_cap' in saved
