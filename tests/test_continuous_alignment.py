import copy
import itertools
import pytest
import torch
from main_olco import Config
from utils.continuous_policy import ContinuousARPolicy
from utils.continuous_alignment import reference_gradient,alignment_matrix
from utils.continuous_pairing import hungarian_cost_assignment
from eda_strategies.ContinuousOLCO import ContinuousOLCO


@pytest.mark.parametrize('floor',[0.,.001])
@pytest.mark.parametrize('kl_reference',['generation','training'])
def test_alignment_matches_autograd_output_and_latent_gradients(floor,kl_reference):
    torch.manual_seed(19)
    p=ContinuousARPolicy(4,2,hidden=5,layers=1,embedding_dim=2,probability_floor=floor).double()
    with torch.no_grad():
        p.latent_weight[0].fill_(30.)  # saturated coordinates exercise floor gradients
    X=torch.tensor([[0,1,0,1],[1,0,1,0],[1,1,0,0]])
    U=torch.tensor([[1.,1.],[-1.,-1.],[1.,1.]],dtype=torch.double)
    bank=torch.tensor([[1.,1.],[-1.,-1.],[.1,-.2]],dtype=torch.double)
    fitness=torch.tensor([2.,-1.,5.],dtype=torch.double)
    ranks=torch.tensor([0.,-1.,1.],dtype=torch.double)
    params=(p.backbone.net[-1].weight,p.backbone.net[-1].bias,p.latent_weight)
    gen=p.action_logits(X,U).log_softmax(-1)
    gen_actions=gen.gather(-1,X.unsqueeze(-1)).squeeze(-1)
    obj=((fitness-fitness.mean())*gen_actions.sum(1)).mean()
    expected_ref=torch.autograd.grad(obj,params)
    ref=reference_gradient(p,X,U,fitness)
    for a,b in zip(ref,expected_ref):torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-9)
    gen=gen.detach();gen_actions=gen_actions.detach()
    cost=alignment_matrix(p,X,bank,ranks,gen_actions,gen,ref,1.3,kl_reference)
    for m in range(3):
        live=p.action_logits(X,bank[m:m+1].expand(3,-1)).log_softmax(-1)
        chosen=live.gather(-1,X.unsqueeze(-1)).squeeze(-1)
        old=live.detach() if kl_reference=='training' else gen
        kl=(old.exp()*(old-live)).sum(-1).mean(1)
        objective=ranks*(chosen-gen_actions).exp().mean(1)-1.3*kl
        for i in range(3):
            grads=torch.autograd.grad(objective[i],params,retain_graph=True)
            expected=-sum((r*g).sum() for r,g in zip(ref,grads))
            torch.testing.assert_close(cost[i,m],expected,atol=1e-10,rtol=1e-8)
    a=hungarian_cost_assignment(cost)
    assert sorted(a.tolist())==[0,1,2]
    assert cost[torch.arange(3),a].sum().item()==pytest.approx(min(
        sum(cost[i,m].item() for i,m in enumerate(cols)) for cols in itertools.permutations(range(3))))


def test_tied_fitness_and_singleton_reference_are_exactly_zero():
    p=ContinuousARPolicy(3,2,hidden=4,layers=1,embedding_dim=2)
    for B in [1,3]:
        X=torch.zeros(B,3,dtype=torch.long);U=torch.ones(B,2)
        ref=reference_gradient(p,X,U,torch.full((B,),7.))
        assert all(not t.any() for t in ref)


@pytest.mark.parametrize('mode',['prior','low-pop-likelihood'])
@pytest.mark.parametrize('kl_reference',['generation','training'])
def test_alignment_integration_keeps_caches_rows_and_training_targets(mode,kl_reference):
    c=Config(policy_arch='continuous-ar',optimizer='rl-eda',cross_training=mode,
        latent_pairing='hungarian',latent_pairing_cost='alignment',kl_reference=kl_reference,
        n=4,batch_size=3,latent_candidates=6,hidden=5,layers=1,embedding_dim=2,ppo_epochs=6,device='cpu').validate()
    torch.manual_seed(11)
    s=ContinuousOLCO(c,2,'cpu');X=s.sample_solutions()
    frozen=s._behavior;actions=s._rollout[2].clone();old=s._rollout[3].clone()
    saved_X=X.clone();original=s.estimator.estimate
    def capture(policy,x,U,w,denom,target,config):
        assert torch.equal(x,saved_X)
        torch.testing.assert_close(denom,actions)
        expected=frozen.action_logits(x,U).log_softmax(-1) if kl_reference=='training' else old
        torch.testing.assert_close(target,expected)
        assert not target.requires_grad
        return original(policy,x,U,w,denom,target,config)
    s.estimator.estimate=capture
    result=s.updateDistribution(X,torch.tensor([1.,4.,2.]))
    assert result['generator_updates']==6 and s._alignment_context is None
    assert len(s.latent_records)==2
    for r in s.latent_records:
        assert r['pairing_cost']=='alignment' and r['pairing_gain']>=-1e-8
        assert r['alignment_reference_norm']>0


def test_random_alignment_diagnostics_do_not_change_training_or_rng():
    def run(cost):
        torch.manual_seed(20)
        c=Config(policy_arch='continuous-ar',optimizer='rl-eda',cross_training='prior',
            latent_pairing='random',latent_pairing_cost=cost,kl_reference='training',
            n=4,batch_size=3,latent_candidates=6,hidden=5,layers=1,embedding_dim=2,ppo_epochs=6,device='cpu').validate()
        s=ContinuousOLCO(c,2,'cpu');records=[]
        for B in [3,1]:
            X=s.sample_solutions(B)
            s.updateDistribution(X,X.sum(1).float())
            records.extend(s.latent_records)
        return s.policy.state_dict(),records,torch.get_rng_state()
    a,ra,rnga=run('logprob');b,rb,rngb=run('alignment')
    for key in a:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
    assert torch.equal(rnga,rngb)
    assert [r['candidate_bank_sha256'] for r in ra]==[r['candidate_bank_sha256'] for r in rb]
    assert [r['assignment'] for r in ra]==[r['assignment'] for r in rb]
