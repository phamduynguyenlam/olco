import copy
from dataclasses import replace
import itertools
import math
import pytest
import torch
from main_olco import Config
from eda_strategies.ContinuousOLCO import ContinuousOLCO
from utils.continuous_lookahead import (weighted_bestof_proxy,bestof_proxy,probe_conditional_kl,
                                      build_assignment_candidates,select_assignment)
from test_virtual_adam import assert_tree_equal


def config(**kwargs):
    return replace(Config(policy_arch='continuous-ar',optimizer='rl-eda',cross_training='prior',
        latent_pairing='lookahead',latent_pairing_cost='alignment',kl_reference='training',
        n=3,latent_dim=2,batch_size=3,latent_candidates=5,hidden=4,layers=1,embedding_dim=2,
        ppo_epochs=6,device='cpu'),**kwargs).validate()


@pytest.mark.parametrize('N',[1,2,3,10])
def test_cdf_bestof_matches_direct_sum_with_diagonal_ties_and_shift(N):
    torch.manual_seed(N)
    rewards=torch.randint(-3,4,(N,)).double()
    lw=torch.randn(N,dtype=torch.double,requires_grad=True)
    score,diag=weighted_bestof_proxy(rewards,lw)
    p=lw.softmax(0)
    direct=(p[:,None]*p[None,:]*torch.maximum(rewards[:,None],rewards[None,:])).sum()
    torch.testing.assert_close(score,direct)
    torch.testing.assert_close(torch.autograd.grad(score,lw,retain_graph=True)[0],torch.autograd.grad(direct,lw)[0])
    shifted,_=weighted_bestof_proxy(rewards,lw.detach()+100000.)
    torch.testing.assert_close(score,shifted,atol=1e-10,rtol=1e-10)
    assert 1-1e-10<=diag['ess']<=N+1e-10
    extreme,_=weighted_bestof_proxy(rewards,torch.linspace(-1e6,1e6,N,dtype=torch.double))
    assert torch.isfinite(extreme)
    perm=torch.randperm(N)
    torch.testing.assert_close(score,weighted_bestof_proxy(rewards[perm],lw.detach()[perm])[0])


def test_nonlinear_and_linear_ranking_can_differ_and_incumbent_is_degenerate():
    rewards=torch.tensor([0.,0.,1.,1.,2.,2.],dtype=torch.double)
    theta=torch.zeros(6,dtype=torch.double,requires_grad=True)
    score,_=weighted_bestof_proxy(rewards,theta)
    gradient,=torch.autograd.grad(score,theta)
    a=torch.tensor([0.,0.,0.,0.,2.,2.],dtype=torch.double)
    b=torch.tensor([-3.,-3.,0.,0.,0.,0.],dtype=torch.double)
    sa,da=weighted_bestof_proxy(rewards,a);sb,db=weighted_bestof_proxy(rewards,b)
    assert sa>sb and gradient@a<gradient@b
    assert da['ess']>=3 and db['ess']>=3
    # Adding incumbent to max would remove every incentive on this panel.
    incumbent=4.
    for logweights in [a,b]:
        degenerate,_=weighted_bestof_proxy(rewards.clamp_min(incumbent),logweights)
        assert degenerate.item()==pytest.approx(incumbent)


def test_candidate_bijections_dedup_private_rng_and_small_batch_coverage():
    state=torch.get_rng_state().clone()
    for B in [1,2,3,10]:
        base=torch.arange(B)
        candidates=build_assignment_candidates(base,B,8,torch.Generator().manual_seed(3))
        assert candidates[0].tolist()==base.tolist()
        assert len(candidates)<=min(8,math.factorial(B))
        assert len({tuple(p.tolist()) for p in candidates})==len(candidates)
        assert all(sorted(p.tolist())==list(range(B)) for p in candidates)
        if B<=2:assert len(candidates)==math.factorial(B)
    assert torch.equal(state,torch.get_rng_state())


def prepare(c):
    torch.manual_seed(5)
    strategy=ContinuousOLCO(c,2,'cpu');X=strategy.sample_solutions()
    _,U,actions,old,_=strategy._rollout
    bank=torch.randn(c.batch_size,c.latent_dim,generator=torch.Generator().manual_seed(11))
    return strategy,X,U,actions,old,bank


def call(strategy,X,U,actions,old,bank,c,rewards=None):
    rewards=torch.arange(len(X)).float() if rewards is None else rewards
    weights=strategy.processor.advantages(rewards)
    return select_assignment(strategy.policy,strategy.optimizer,strategy._behavior,strategy.estimator,
        X,bank,weights,actions,old,U,rewards,torch.arange(len(X)),c,
        torch.Generator().manual_seed(99),actions.double().sum(-1))


def test_same_candidate_virtual_states_gates_both_selectors_live_untouched():
    c=config(lookahead_max_probe_kl=1.)
    s,X,U,actions,old,bank=prepare(c)
    # Live Adam has state and nonempty live grads, as at a later refresh.
    result=s.estimator.estimate(s.policy,X,U,torch.tensor([-1.,0.,1.]),actions,old,c)
    result.loss.backward();s.optimizer.step()
    saved=copy.deepcopy(s.policy.state_dict());opt=copy.deepcopy(s.optimizer.state_dict())
    grads=[p.grad.clone() for p in s.policy.parameters()]
    rng=torch.get_rng_state().clone()
    outputs=[]
    for selector in ['nonlinear','linear']:
        assignment,record=call(s,X,U,actions,old,bank,replace(c,lookahead_selector=selector))
        assert sorted(assignment.tolist())==[0,1,2]
        outputs.append(record)
        assert_tree_equal(saved,s.policy.state_dict());assert_tree_equal(opt,s.optimizer.state_dict())
        for p,g in zip(s.policy.parameters(),grads):torch.testing.assert_close(p.grad,g,rtol=0,atol=0)
        assert torch.equal(rng,torch.get_rng_state())
        assert s.generator_updates==0
        assert record['virtual_steps']==len(record['candidates'])*c.lookahead_steps
    for a,b in zip(outputs[0]['candidates'],outputs[1]['candidates']):
        for key in ['assignment','proxy_score','linear_score','ess','probe_kl','valid','virtual_loss','virtual_steps']:
            assert a[key]==b[key]


def test_fallbacks_and_generation_probe_context(monkeypatch):
    c=config();s,X,U,actions,old,bank=prepare(c)
    original=s.policy.action_logits
    seen=[]
    def logits(x,u):seen.append(u.clone());return original(x,u)
    monkeypatch.setattr(s.policy,'action_logits',logits)
    score,diag=bestof_proxy(s.policy,X,U,torch.arange(3).float(),actions.double().sum(-1))
    torch.testing.assert_close(seen[0],U)
    assert diag['ess']==pytest.approx(3.,abs=1e-10)
    kl=probe_conditional_kl(old,s.policy,X,U)
    assert kl==pytest.approx(0.,abs=1e-12)
    # Use untouched strategy for scratch tests (avoid copying a bound test hook).
    s,X,U,actions,old,bank=prepare(c)
    a,r=call(s,X,U,actions,old,bank,c,torch.ones(3))
    assert a.tolist()==[0,1,2] and r['fallback_reason']=='equal_rewards' and r['virtual_steps']==0
    strict=replace(c,lookahead_ess_ratio=1.,lookahead_max_probe_kl=0.)
    _,r=call(s,X,U,actions,old,bank,strict)
    assert r['fallback_reason']=='all_invalid'
    assert not r['baseline_valid']
    one=config(batch_size=1);s,X,U,actions,old,bank=prepare(one)
    _,r=call(s,X,U,actions,old,bank,one)
    assert r['fallback_reason']=='batch_lt_two' and r['virtual_steps']==0


def test_baseline_ties_and_invalid_baseline_do_not_create_improvement_claim(monkeypatch):
    from utils import continuous_lookahead as module
    c=config(lookahead_max_probe_kl=10.)
    s,X,U,actions,old,bank=prepare(c)
    count=[0];reject_baseline=[False]
    def proxy(model,*args,**kwargs):
        count[0]+=1
        zero=sum(p.sum()*0 for p in model.parameters()).double()
        ess=1. if reject_baseline[0] and count[0]==2 else 3.
        return zero+2.,{'ess':ess,'max_weight':1/ess,'log_weight_min':0.,'log_weight_max':0.}
    monkeypatch.setattr(module,'bestof_proxy',proxy)
    a,r=call(s,X,U,actions,old,bank,c)
    assert a.tolist()==[0,1,2] and r['fallback_reason']=='baseline_no_significant_gain'
    assert r['score_gain']==0 and r['baseline_valid']
    count[0]=0;reject_baseline[0]=True
    _,r=call(s,X,U,actions,old,bank,c)
    assert not r['baseline_valid'] and r['selected_index']!=0
    assert r['score_gain'] is None and r['proxy_gain'] is None


def test_nonfinite_candidate_gradients_rejected_without_live_side_effects(monkeypatch):
    from utils.estimators import GradientResult
    c=config();s,X,U,actions,old,bank=prepare(c)
    saved=copy.deepcopy(s.policy.state_dict());opt=copy.deepcopy(s.optimizer.state_dict())
    def invalid(model,*args):
        p=next(model.parameters())
        return GradientResult((p-p.detach()).sqrt().sum())
    monkeypatch.setattr(s.estimator,'estimate',invalid)
    def forbidden(*args,**kwargs):raise AssertionError('Matcher must not sample or evaluate the oracle')
    monkeypatch.setattr(s.policy,'sample',forbidden)
    monkeypatch.setattr(s._behavior,'sample',forbidden)
    _,r=call(s,X,U,actions,old,bank,c)
    assert r['fallback_reason']=='all_invalid' and r['virtual_steps']==0
    assert r['virtual_backwards']==r['actual_candidate_count']
    assert_tree_equal(saved,s.policy.state_dict());assert_tree_equal(opt,s.optimizer.state_dict())


@pytest.mark.parametrize('reference',['generation','training'])
def test_virtual_horizon_keeps_generation_denominator_and_frozen_candidate_kl(reference,monkeypatch):
    c=config(kl_reference=reference,lookahead_steps=5)
    s,X,U,actions,old,bank=prepare(c)
    original=s.estimator.estimate;seen=[]
    def capture(model,x,train_u,weights,denominator,target,cfg):
        torch.testing.assert_close(denominator,actions)
        expected=s._behavior.action_logits(X,train_u).log_softmax(-1) if reference=='training' else old
        torch.testing.assert_close(target,expected)
        assert not target.requires_grad and not denominator.requires_grad and not weights.requires_grad
        seen.append(target)
        return original(model,x,train_u,weights,denominator,target,cfg)
    monkeypatch.setattr(s.estimator,'estimate',capture)
    _,r=call(s,X,U,actions,old,bank,c)
    assert len(seen)==r['candidates_evaluated']*5
    for start in range(0,len(seen),5):
        assert all(seen[i] is seen[start] for i in range(start,start+5))


@pytest.mark.parametrize('changes',[{'latent_pairing_cost':'logprob'},{'lookahead_bestof':10},
    {'lookahead_steps':0},{'lookahead_candidates':0},{'lookahead_ess_ratio':1.1},
    {'lookahead_max_probe_kl':-1.},{'cross_training':'none'}])
def test_lookahead_configuration_validation(changes):
    with pytest.raises(ValueError):config(**changes)


@pytest.mark.parametrize('selector',['nonlinear','linear'])
@pytest.mark.parametrize('kl_reference',['generation','training'])
def test_runner_fifty_real_updates_partial_batch_checkpoint_and_log_schema(tmp_path,monkeypatch,selector,kl_reference,capsys):
    import csv,json
    from environment.runner import train
    from environment import make_benchmark
    from environment import continuous_runner
    from utils.checkpoints import load_checkpoint
    c=config(lookahead_selector=selector,kl_reference=kl_reference,ppo_epochs=50,
             lookahead_candidates=3,budget=7,log_every=2,out=str(tmp_path/'run'))
    benchmark=make_benchmark(c)
    evaluate=type(benchmark).evaluate
    queries=[]
    def counted(self,X):queries.append(len(X));return evaluate(self,X)
    monkeypatch.setattr(type(benchmark),'evaluate',counted)
    monkeypatch.setattr(continuous_runner,'make_benchmark',lambda _:benchmark)
    result=train(c)
    assert sum(queries)==result['fe']==result['objective_evaluations']==7
    assert queries==[3,3,1] and result['generator_updates']==150
    rows=list(csv.DictReader((tmp_path/'run/metrics.csv').open()))
    assert [int(r['generator_updates']) for r in rows]==[50,100,150]
    records=[json.loads(s) for s in (tmp_path/'run/latents.jsonl').read_text().splitlines()]
    assert len(records)==30
    assert [r['epoch'] for r in records[:10]]==list(range(0,50,5))
    assert all(r['batch_size']==1 and r['lookahead']['virtual_steps']==0 for r in records[-10:])
    total=sum(r['lookahead']['virtual_steps'] for r in records)
    assert int(rows[-1]['lookahead_virtual_steps_total'])==total
    assert result['lookahead_virtual_steps_total']==total
    _,payload=load_checkpoint(tmp_path/'run/checkpoint.pt')
    assert payload['lookahead_virtual_steps_total']==total
    assert payload['resolved_config'].lookahead_selector==selector
    assert payload['architecture_id']=='continuous-ar-v1'
    assert all(int(state['step'])==50 for state in payload['generator_optimizer']['state'].values())
    output=capsys.readouterr().out
    assert (tmp_path/'run/metrics.txt').read_text().splitlines()==[s for s in output.splitlines() if s.startswith(('CONFIG ','TRAIN ','DONE '))]
    assert len([s for s in output.splitlines() if s.startswith('TRAIN ')])==2
