import copy
import itertools
from dataclasses import replace
import pytest
import torch
from main_olco import Config
from utils.continuous_policy import ContinuousARPolicy
from utils.estimators import ContinuousRLEDAEstimator
from eda_strategies.ContinuousOLCO import ContinuousOLCO,select_latents


def config(**kwargs):
    return replace(Config(policy_arch='continuous-ar',optimizer='rl-eda',n=4,
        hidden=5,layers=1,embedding_dim=2,batch_size=3,latent_candidates=6,latent_dim=4,
        ppo_epochs=6,device='cpu'),**kwargs).validate()


def test_rollout_teacher_forcing_normalization_prefix_and_latent_gradients():
    torch.manual_seed(12)
    p = ContinuousARPolicy(4,3,hidden=5,layers=1,embedding_dim=2).double()
    U = torch.randn(7,3,dtype=torch.double)
    X,logged = p.sample(U,return_action_log_probs=True)
    all_log = p.action_logits(X,U).log_softmax(-1)
    observed = all_log.gather(-1,X.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(observed,logged,atol=1e-12,rtol=1e-12)
    assert p.latent_weight.norm()>0
    for j in range(4):
        changed = X.clone(); changed[:,j:] = 1-changed[:,j:]
        torch.testing.assert_close(p.action_logits(changed,U)[:,j],p.action_logits(X,U)[:,j])
    space = torch.tensor(list(itertools.product([0,1],repeat=4)))
    matrix = p.log_prob_matrix(space,U[:2])
    assert matrix.shape==(16,2)
    torch.testing.assert_close(matrix.exp().sum(0),torch.ones(2,dtype=torch.double))
    observed.sum().backward()
    assert p.latent_weight.grad.norm()>0
    assert all(param.grad is not None for param in p.backbone.parameters())


def test_filter_all_positive_scores_stable_ties_and_actual_final_batch():
    ell = torch.tensor([[-1.,-2.,-5.,-6.],[-6.,-5.,-2.,-1.]])
    selected,scores = select_latents(ell,2,'low-pop-likelihood')
    assert (scores>0).all() and len(selected)==2
    assert selected.tolist()==scores.argsort(stable=True)[:2].tolist()
    selected,_ = select_latents(torch.zeros(1,6),1,'low-pop-likelihood')
    assert selected.tolist()==[0]
    assert config(cross_training='prior',batch_size=64,budget=2,latent_candidates=2).validate()


def test_bank_and_assignment_rng_frozen_snapshot_and_generation_cache():
    def setup(mode):
        torch.manual_seed(24)
        s = ContinuousOLCO(config(cross_training=mode),2,'cpu')
        X = s.sample_solutions()
        return s,X
    prior,X = setup('prior')
    filtered,Y = setup('low-pop-likelihood')
    assert torch.equal(X,Y)
    torch.testing.assert_close(prior._rollout[1],filtered._rollout[1])
    old_cache = tuple(t.clone() for t in filtered._rollout[1:])
    with torch.no_grad():
        for param in filtered.policy.parameters():param.add_(10)
    before = torch.get_rng_state().clone()
    prior.training_latents(X,0); filtered.training_latents(Y,0)
    assert torch.equal(before,torch.get_rng_state())
    a,b = prior.latent_records[0],filtered.latent_records[0]
    assert a['candidate_bank_sha256']==b['candidate_bank_sha256']
    assert a['assignment']==b['assignment'] and sorted(a['assignment'])==[0,1,2]
    for a,b in zip(old_cache,filtered._rollout[1:]):torch.testing.assert_close(a,b)
    prior.training_latents(X,5)
    assert prior.latent_records[0]['candidate_bank_sha256']!=prior.latent_records[1]['candidate_bank_sha256']


def test_rl_eda_exact_loss_gradient_and_detached_generation_references():
    torch.manual_seed(8)
    c = config(ppo_kl_coef=.7)
    p = ContinuousARPolicy(4,4,hidden=5,layers=1,embedding_dim=2).double()
    old = copy.deepcopy(p)
    U = torch.randn(3,4,dtype=torch.double)
    V = torch.randn(3,4,dtype=torch.double)
    X = old.sample(U)
    gen = old.action_logits(X,U).log_softmax(-1).detach().requires_grad_()
    actions = gen.detach().gather(-1,X.unsqueeze(-1)).squeeze(-1).requires_grad_()
    weights = torch.tensor([-1.,0.,1.],dtype=torch.double,requires_grad=True)
    live = p.action_logits(X,V).log_softmax(-1)
    selected = live.gather(-1,X.unsqueeze(-1)).squeeze(-1)
    expected = -(weights.detach()[:,None]*(selected-actions.detach()).exp()).mean()
    expected += .7*(gen.detach().exp()*(gen.detach()-live)).sum(-1).mean()
    result = ContinuousRLEDAEstimator().estimate(p,X,V,weights,actions,gen,c)
    torch.testing.assert_close(result.loss,expected)
    params = tuple(p.parameters())
    for a,b in zip(torch.autograd.grad(result.loss,params,retain_graph=True),torch.autograd.grad(expected,params)):
        torch.testing.assert_close(a,b)
    result = ContinuousRLEDAEstimator().estimate(p,X,V,weights,actions,gen,c)
    result.loss.backward()
    assert actions.grad is None and gen.grad is None and weights.grad is None


@pytest.mark.parametrize('mode',['none','prior','low-pop-likelihood'])
def test_full_batch_adam_resets_once_and_exact_updates(mode):
    s = ContinuousOLCO(config(cross_training=mode),2,'cpu')
    for B in [3,1]:
        X = s.sample_solutions(B)
        s.updateDistribution(X,torch.arange(B,dtype=torch.float))
        assert all(int(state['step'])==6 for state in s.optimizer.state.values())
        assert len(s.latent_records)==(0 if mode=='none' else 2)
        assert all(r['batch_size']==B for r in s.latent_records)
    assert s.generator_updates==12


@pytest.mark.parametrize('changes',[{'optimizer':'ppo'},{'cross_training':'posterior'},
    {'adam_state':'persistent'},{'problem':'nk3'},{'cache':True},
    {'cross_training':'prior','latent_candidates':2}])
def test_reject_unsupported_continuous_settings(changes):
    with pytest.raises(ValueError):config(**changes)


@pytest.mark.parametrize('mode',['prior','low-pop-likelihood'])
@pytest.mark.parametrize('kl_reference',['generation','training'])
@pytest.mark.parametrize('pairing',['random','hungarian'])
def test_kl_reference_cached_at_refresh_and_ratio_stays_generation(mode,kl_reference,pairing):
    torch.manual_seed(39)
    s = ContinuousOLCO(config(cross_training=mode,kl_reference=kl_reference,latent_pairing=pairing),2,'cpu')
    with torch.no_grad():s.policy.latent_weight.fill_(.5)
    X = s.sample_solutions()
    old_actions,old_all = s._rollout[2:4]
    frozen = s._behavior
    original = s.estimator.estimate
    records = []
    def capture(policy,X,U,weights,actions,reference,c):
        torch.testing.assert_close(actions,old_actions)
        expected = (frozen.action_logits(X,U).log_softmax(-1) if kl_reference=='training' else old_all)
        torch.testing.assert_close(reference,expected)
        assert not reference.requires_grad and not actions.requires_grad
        result = original(policy,X,U,weights,actions,reference,c)
        records.append((reference, U.clone(),result.diagnostics['kl']))
        return result
    s.estimator.estimate = capture
    s.updateDistribution(X,torch.tensor([1.,3.,2.]))
    assert len(records)==7  # six updates, one final measurement
    assert all(records[i][0] is records[0][0] for i in range(5))
    assert records[5][0] is records[6][0]
    if kl_reference=='training':
        assert records[5][0] is not records[0][0]
        assert records[0][2]==pytest.approx(0.,abs=1e-7)
    else:
        assert records[0][2]>1e-6
    assert not torch.equal(records[0][1],records[5][1])


def test_none_equivalent_for_both_kl_references_and_old_continuous_checkpoint(tmp_path):
    from environment.runner import train
    from utils.checkpoints import load_checkpoint
    from utils.logging_utils import load_checkpoint_data
    summaries=[]
    states=[]
    for reference in ['generation','training']:
        out=tmp_path/reference
        summaries.append(train(config(cross_training='none',kl_reference=reference,budget=4,
                                      batch_size=3,out=str(out))))
        policy,payload=load_checkpoint(out/'checkpoint.pt')
        states.append(policy.state_dict())
        assert payload['ppo_ratio_reference']=='generation'
        assert payload['ppo_kl_reference']==reference
    for key in states[0]:torch.testing.assert_close(states[0][key],states[1][key],rtol=0,atol=0)
    assert summaries[0]['best']==summaries[1]['best']
    payload=load_checkpoint_data(tmp_path/'generation/checkpoint.pt')
    payload['config'].pop('kl_reference')
    payload['config'].pop('probability_floor')
    payload['config'].pop('latent_pairing')
    payload['config'].pop('latent_pairing_cost')
    for key in list(payload['config']):
        if key.startswith('lookahead_'):payload['config'].pop(key)
    torch.save(payload,tmp_path/'old.pt')
    _,loaded=load_checkpoint(tmp_path/'old.pt')
    assert loaded['resolved_config'].kl_reference=='generation'
    assert loaded['resolved_config'].probability_floor==0.
    assert loaded['resolved_config'].latent_pairing=='random'
    assert loaded['resolved_config'].latent_pairing_cost=='logprob'


def test_probability_floor_saturation_teacher_forcing_normalization_and_gradient():
    p = ContinuousARPolicy(3,1,hidden=4,layers=1,embedding_dim=2,probability_floor=.001).double()
    with torch.no_grad():
        for param in p.backbone.parameters():param.zero_()
        p.latent_weight.copy_(torch.tensor([[20.],[-20.],[0.]]))
    U = torch.ones(16,1,dtype=torch.double)
    X,recorded = p.sample(U,return_action_log_probs=True)
    logs = p.action_logits(X,U).log_softmax(-1)
    expected_p = torch.tensor([.999,.001,.5],dtype=torch.double).expand(16,-1)
    torch.testing.assert_close(logs.exp()[...,1],expected_p,atol=1e-12,rtol=1e-12)
    torch.testing.assert_close(recorded,logs.gather(-1,X.unsqueeze(-1)).squeeze(-1),atol=1e-12,rtol=1e-12)
    space = torch.tensor(list(itertools.product([0,1],repeat=3)))
    joint = p.log_prob_matrix(space,U[:2])
    torch.testing.assert_close(joint.exp().sum(0),torch.ones(2,dtype=torch.double))
    assert torch.isfinite(joint).all()
    loss = -p.action_logits(torch.zeros(4,3,dtype=torch.long),U[:4]).log_softmax(-1)[...,0].sum()
    loss.backward()
    assert not p.latent_weight.grad[:2].any()  # no straight-through gradient
    assert p.latent_weight.grad[2].abs().sum()>0


def test_probability_floor_zero_preserves_original_policy_exactly():
    torch.manual_seed(15)
    original = ContinuousARPolicy(4,2,hidden=5,layers=1,embedding_dim=2)
    torch.manual_seed(15)
    disabled = ContinuousARPolicy(4,2,hidden=5,layers=1,embedding_dim=2,probability_floor=0.)
    assert original.state_dict().keys()==disabled.state_dict().keys()
    U = torch.randn(12,2)
    torch.manual_seed(16); a,la = original.sample(U,True)
    torch.manual_seed(16); b,lb = disabled.sample(U,True)
    assert torch.equal(a,b) and torch.equal(la,lb)


@pytest.mark.parametrize('floor',[-.001,.5,float('nan'),float('inf')])
def test_probability_floor_validation(floor):
    with pytest.raises(ValueError):config(probability_floor=floor)
