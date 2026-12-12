"""Anchor-conditioned improvement kernel K(x'|x) with a conditional LoRA adapter."""
import csv
import itertools
import json

import pytest
import torch

from conditional_transfer.classifier import PairwiseClassifierTeacher
from conditional_transfer.kernel import (KERNEL_EVALUATE_FIELDS, KERNEL_FIELDS, KERNEL_TRAIN_FIELDS,
                                         ImprovementKernel)
from environment.runner import train
from main_olco import Config, parser
from utils.olco_utils import make_policy, policy_metadata


def config(**overrides):
    settings = dict(algorithm='sequential-ct-nll',problem='nk',n=8,epistasis=1,hidden=5,device='cpu',budget=40,
                    batch_size=4,ppo_epochs=2,sequential_nll_epochs=2,sequential_kl_samples=3,classifier_steps=2,
                    classifier_warmup_fe=4,classifier_batch_size=6,margin_mode='positive',
                    classifier_margin_schedule='warmup-range',kernel_mode='distill',kernel_candidates=6,
                    kernel_steps=3,kernel_batch_size=5,kernel_rank=2)
    settings.update(overrides)
    return Config(**settings).validate()


def all_solutions(n):
    return torch.tensor(list(itertools.product((0,1),repeat=n)))


def build(**overrides):
    cfg = config(**overrides)
    torch.manual_seed(0)
    policy = make_policy(cfg,2)
    return cfg,policy,ImprovementKernel(cfg,policy,'cpu')


# --- kernel distribution --------------------------------------------------------------------

def test_untrained_kernel_without_copy_bias_is_the_policy():
    _,policy,kernel = build()
    kernel.gamma = 0.
    X = all_solutions(8)[::7]
    anchors = torch.randint(2,X.shape,generator=torch.Generator().manual_seed(1))
    empty = torch.empty(len(X),0)
    torch.testing.assert_close(kernel.log_probs(policy,X,anchors).double(),policy.log_prob(X,empty))


@pytest.mark.parametrize('train_mode',['none','archive'])
def test_kernel_is_a_normalized_distribution_for_each_anchor(train_mode):
    _,policy,kernel = build(n=5,kernel_train=train_mode)
    kernel.gamma = 1.3
    if kernel.adapter is not None:
        torch.nn.init.normal_(kernel.adapter.up,std=.5)
    X = all_solutions(5)
    for anchor in ([0,1,1,0,1],[1,1,1,1,1]):
        anchors = torch.tensor(anchor).expand(len(X),-1)
        mass = kernel.log_probs(policy,X,anchors).double().exp().sum()
        torch.testing.assert_close(mass,torch.tensor(1.,dtype=torch.double))


def test_sampling_matches_kernel_probabilities():
    _,policy,kernel = build(n=3,kernel_train='archive')
    kernel.gamma = .7
    torch.nn.init.normal_(kernel.adapter.up,std=.5)
    anchor = torch.tensor([[1,0,1]])
    draws,_ = kernel.sample(policy,anchor,20000,torch.Generator().manual_seed(0))
    X = all_solutions(3)
    expected = kernel.log_probs(policy,X,anchor.expand(len(X),-1)).exp()
    observed = torch.stack([(draws==row).all(1).double().mean() for row in X])
    assert (observed-expected.double()).abs().max()<.015


def test_copy_bias_keeps_draws_on_the_anchor_and_adapts_to_the_target():
    cfg,policy,kernel = build()
    kernel.gamma = 20.
    anchors = torch.tensor([[1,0,1,1,0,0,1,0]])
    draws,_ = kernel.sample(policy,anchors,50,torch.Generator().manual_seed(0))
    # Only the uniform mixture (0.5% per bit) can move a draw away from the anchor.
    assert (draws!=anchors).sum(1).double().mean()<.5
    kernel._adapt_gamma(mean_distance=6.,target=2)
    assert kernel.gamma==20.
    kernel.gamma = 3.
    kernel._adapt_gamma(mean_distance=0.,target=2)
    assert kernel.gamma<3.
    assert kernel.target_distance(PairwiseClassifierTeacher(cfg,(2,)*8,'cpu'))==max(1,round(.02*8))


# --- verified pairs and adapter training ---------------------------------------------------

def test_observe_stores_near_and_far_directed_improving_pairs():
    _,_,kernel = build()
    X = torch.tensor([[0]*8,[1]+[0]*7,[1,1]+[0]*6,[1]*8])
    kernel.observe(X,torch.tensor([1.,2.,2.,9.]),generator=torch.Generator())
    pairs = set(zip(kernel.pair_source.tolist(),kernel.pair_target.tolist()))
    # Ties are excluded; even the distance-8 improvement is retained.
    assert pairs=={(0,1),(0,2),(0,3),(1,3),(2,3)}
    assert kernel.pair_distance.tolist()==[1,2,8,7,6]
    assert kernel.pair_gap.tolist()==[1.,1.,8.,7.,7.]
    kernel.observe(X[:2],torch.tensor([1.,2.]),generator=torch.Generator())
    assert len(kernel.pair_gap)==5 and len(kernel.solutions)==4


def test_training_updates_only_the_adapter_and_fits_the_pairs():
    _,policy,kernel = build(kernel_steps=60,kernel_lr=.05)
    kernel.gamma = 1.
    base = {name:value.clone() for name,value in policy.state_dict().items()}
    X = torch.tensor([[0]*8,[1]*8])
    kernel.observe(X,torch.tensor([0.,2.]),generator=torch.Generator())
    metrics = kernel.train(policy.eval().requires_grad_(False),margin=.5,
                           generator=torch.Generator().manual_seed(0))
    assert metrics['kernel_pairs_eligible']==len(kernel.pair_gap)>0
    assert metrics['kernel_nll_after']<metrics['kernel_nll_before'] and metrics['kernel_adapter_norm']>0
    for name,value in policy.state_dict().items():
        torch.testing.assert_close(value,base[name])
    restored = build(kernel_steps=60,kernel_lr=.05)[2]
    restored.load_state_dict(kernel.state_dict())
    assert restored.gamma==kernel.gamma and restored.keys==kernel.keys
    torch.testing.assert_close(restored.adapter.up,kernel.adapter.up)


def test_margin_filters_training_pairs():
    _,policy,kernel = build()
    kernel.gamma = 1.
    X = torch.tensor([[0]*8,[1]+[0]*7])
    kernel.observe(X,torch.tensor([0.,.1]),generator=torch.Generator())
    metrics = kernel.train(policy.eval().requires_grad_(False),margin=.5,generator=torch.Generator())
    assert metrics['kernel_pairs']==1 and metrics['kernel_pairs_eligible']==0 and metrics['kernel_train_steps']==0


# --- configuration ------------------------------------------------------------------------

@pytest.mark.parametrize('overrides',[dict(kernel_mode='off',kernel_rank=4),dict(latent_dim=2),
                                      dict(generation_order='random'),dict(algorithm='acquisition-nll'),
                                      dict(sequential_teacher='empirical'),dict(problem='nk3'),
                                      dict(teacher_prior_temperature=.5),dict(teacher_best_neighbors=True),
                                      dict(kernel_mode='evaluate',kernel_q_rows=4),
                                      dict(kernel_mode='evaluate',dedup_evaluations='reuse'),
                                      dict(kernel_q_rows=2),dict(kernel_distance=9),dict(kernel_rank=0)])
def test_invalid_kernel_options_are_rejected(overrides):
    with pytest.raises(ValueError):
        config(**overrides)


def test_kernel_options_are_hidden_when_off_and_tagged_when_on():
    off = Config(algorithm='sequential-ct-nll').validate().to_dict()
    assert not any(name.startswith('kernel_') for name in off)
    distill = config().to_dict()
    assert distill['kernel_mode']=='distill' and 'kernel_q_rows' not in distill and 'sequential_nll_epochs' in distill
    evaluate = config(kernel_mode='evaluate',kernel_train='none',kernel_q_rows=2).to_dict()
    assert evaluate['kernel_q_rows']==2 and evaluate['kernel_ppo_rows']=='behavior'
    assert 'kernel_rank' not in evaluate and 'sequential_nll_epochs' not in evaluate and 'teacher_audit' not in evaluate
    args = parser().parse_args(['--kernel-mode','evaluate','--kernel-ppo-rows','all','--kernel-q-rows','3'])
    assert (args.kernel_mode,args.kernel_ppo_rows,args.kernel_q_rows)==('evaluate','all',3)


# --- end-to-end runs -------------------------------------------------------------------------

def rows_of(path):
    with (path/'metrics.csv').open() as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize('train_mode',['none','archive'])
def test_distill_run(tmp_path,train_mode):
    cfg = config(kernel_train=train_mode,dedup_evaluations='archive',out=str(tmp_path/'run'))
    assert train(cfg)['fe']==40
    rows = rows_of(tmp_path/'run')
    expected = set(KERNEL_FIELDS)|(set(KERNEL_TRAIN_FIELDS) if train_mode=='archive' else set())
    assert expected<=set(rows[0]) and not set(KERNEL_EVALUATE_FIELDS)&set(rows[0])
    active = [row for row in rows if row['teacher_status']=='active']
    assert active and all(int(row['teacher_pool_draws'])==4*6 for row in active)
    assert all(row['teacher_audit_pairs'] for row in active)
    if train_mode=='archive':
        assert any(int(row['kernel_train_steps'] or 0)==3 for row in rows)
    saved = json.loads((tmp_path/'run'/'config.json').read_text())
    assert saved['kernel_id']=='anchor-lora-kernel-v1' and saved['teacher_panel']=='kernel-candidates-per-evaluated-anchor'


def test_distill_can_skip_ppo_and_train_nll_and_lora(tmp_path):
    cfg = config(kernel_skip_ppo=True,teacher_audit=False,dedup_evaluations='archive',
                 out=str(tmp_path/'run'))
    assert train(cfg)['fe']==40
    rows = rows_of(tmp_path/'run')
    assert all(int(row['sequential_ppo_updates'])==0 for row in rows)
    assert any(int(row['sequential_nll_updates'])==2 for row in rows)
    assert any(int(row['kernel_train_steps'] or 0)==3 for row in rows)
    assert rows[-1]['generator_updates']==str(sum(int(row['sequential_nll_updates']) for row in rows))
    saved = json.loads((tmp_path/'run'/'config.json').read_text())
    assert saved['kernel_skip_ppo'] and saved['training_phases']=='kernel-nll-only'


def test_kernel_skip_ppo_only_applies_to_distill():
    with pytest.raises(ValueError):
        config(kernel_mode='evaluate',kernel_skip_ppo=True)
    with pytest.raises(ValueError):
        config(kernel_mode='off',kernel_skip_ppo=True)


@pytest.mark.parametrize('ppo_rows',['behavior','all'])
def test_evaluate_run_spends_kernel_rows(tmp_path,ppo_rows):
    cfg = config(kernel_mode='evaluate',kernel_q_rows=2,kernel_ppo_rows=ppo_rows,dedup_evaluations='archive',
                 out=str(tmp_path/'run'))
    summary = train(cfg)
    assert summary['fe']==40 and summary['duplicates']==0
    rows = rows_of(tmp_path/'run')
    assert set(KERNEL_EVALUATE_FIELDS)<=set(rows[0]) and 'teacher_audit_pairs' not in rows[0]
    kernel_rows = [row for row in rows if row['teacher_status']=='kernel-evaluate']
    assert kernel_rows and all(int(row['kernel_rows'])+int(row['kernel_fallback_rows'])==2 for row in kernel_rows)
    expected = 4 if ppo_rows=='all' else None
    for row in kernel_rows:
        assert int(row['sequential_nll_updates'])==0
        if expected is not None:
            assert int(row['kernel_ppo_rows'])==expected
        else:
            assert int(row['kernel_ppo_rows'])==2+int(row['kernel_fallback_rows'])
    saved = json.loads((tmp_path/'run'/'config.json').read_text())
    assert saved['training_phases']=='ppo-only'


def test_evaluate_checkpoint_carries_the_kernel(tmp_path):
    cfg = config(kernel_mode='evaluate',kernel_q_rows=2,save_every=1,out=str(tmp_path/'run'))
    train(cfg)
    payload = torch.load(tmp_path/'run'/'checkpoint.pt',weights_only=False)
    state = payload['improvement_kernel']
    assert state['version']==1 and state['gamma'] is not None and len(state['solutions'])>0
    cfg2,policy,kernel = build(kernel_mode='evaluate',kernel_q_rows=2)
    kernel.load_state_dict(state)
    assert len(kernel.keys)==len(state['solutions'])


def test_metadata_describes_the_kernel():
    cfg = config(kernel_mode='evaluate',kernel_train='none',kernel_q_rows=2)
    meta = policy_metadata(make_policy(cfg,2),cfg)
    assert meta['kernel_adapter_training'].startswith('none') and 'LoRA' not in meta['kernel_model']
    assert meta['kernel_ppo_rows']=='behavior rows only'
