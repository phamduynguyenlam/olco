"""Independent pairwise oracles, one-hot limits and detached soft transport."""
import copy
from types import SimpleNamespace
import pytest
import torch
from utils.soft_coupling import sinkhorn,normalize_plan
from scripts.rl_eda_pairing import PopulationPairing,SoftContexts,soft_loss


def compare_step(a,b,oa,ob):
    for x,y in zip(a.parameters(),b.parameters()):
        torch.testing.assert_close(x.grad,y.grad,atol=2e-10,rtol=1e-7)
    oa.step();ob.step()
    for x,y in zip(a.parameters(),b.parameters()):
        torch.testing.assert_close(x,y,atol=2e-10,rtol=1e-7)


class BinaryGenerator(torch.nn.Module):
    def __init__(self,runs,n):
        super().__init__()
        self.weight=torch.nn.Parameter(torch.randn(runs,n,n,dtype=torch.double)*.2)
        self.bias=torch.nn.Parameter(torch.randn(runs,n,dtype=torch.double)*.1)
    def forward(self,X,masks,_):
        return ((masks*X[:,:,:,None]*self.weight[:,None]).sum(-2)+self.bias[:,None]).sigmoid()


def baseline(generator):
    return SimpleNamespace(generator=generator,beta=1.3,mask_categorical=None,
        first_threshold=lambda p:p.clamp_min(.001),second_threshold=lambda p:p.clamp_min(-.999))


@pytest.mark.parametrize('runs,batch',[(1,1),(1,3),(2,3)])
@pytest.mark.parametrize('onehot',[True,False])
def test_baseline_pairwise_oracle_all_gradients_adam_and_chunking(runs,batch,onehot):
    torch.manual_seed(41)
    n=4;X=torch.randint(2,(runs,batch,n)).double()
    bank=torch.randint(2,(runs,batch,n,n)).double()
    g=BinaryGenerator(runs,n)
    gen=g(X,bank,None).detach();actions=torch.where(X==1,gen,1-gen)
    weights=torch.linspace(-1,1,batch,dtype=torch.double)
    assignment=torch.stack([torch.randperm(batch) for _ in range(runs)])
    alpha=torch.nn.functional.one_hot(assignment,batch).double() if onehot else torch.full((runs,batch,batch),1/batch,dtype=torch.double)
    states=[]
    for chunk in [1,batch]:
        a,b=copy.deepcopy(g),copy.deepcopy(g)
        oa=torch.optim.Adam(a.parameters(),lr=.001);ob=torch.optim.Adam(b.parameters(),lr=.001)
        loss,kl,actor=soft_loss(baseline(a),X,actions,gen,weights,SoftContexts(bank,alpha),chunk)
        terms=[];kls=[]
        for r in range(runs):
            for i in range(batch):
                for m in range(batch):
                    p=b(X,bank[:,m:m+1].expand(-1,batch,-1,-1),None)[r,i].clamp(.001,.999)
                    observed=torch.where(X[r,i]==1,p,1-p)
                    divergence=torch.distributions.kl_divergence(torch.distributions.Bernoulli(gen[r,i]),torch.distributions.Bernoulli(p)).mean()
                    terms.append(alpha[r,i,m]*(-weights[i]*(observed/actions[r,i]).mean()+1.3*divergence)/(runs*batch))
                    kls.append(alpha[r,i,m]*divergence/(runs*batch))
        manual=sum(terms);manual.backward()
        assert loss.item()==pytest.approx(manual.item(),abs=1e-10)
        assert kl.item()==pytest.approx(sum(kls).item(),abs=1e-10)
        assert actor==pytest.approx(manual.item()-1.3*kl.item(),abs=1e-10)
        compare_step(a,b,oa,ob)
        states.append([p.detach().clone() for p in a.parameters()])
    for a,b in zip(*states):torch.testing.assert_close(a,b,atol=2e-10,rtol=1e-7)


def test_solver_residuals_dense_rows_distinct_runs_and_errors():
    costs=[torch.tensor([[0.,1.],[1.,0.]]),torch.tensor([[1.,0.],[0.,1.]])]
    for cost in costs:
        plan,error,it=sinkhorn(cost,.5)
        alpha,info=normalize_plan(plan,cost,.5,it)
        torch.testing.assert_close(plan.sum(0),torch.full((2,),.5,dtype=torch.double))
        torch.testing.assert_close(alpha.sum(1),torch.ones(2,dtype=torch.double))
        assert (alpha>0).all() and not alpha.requires_grad
        assert info['pairing_effective_contexts']>1 and info['pairing_converged']
        assert torch.equal(alpha.argmax(1),cost.argmin(1))
    cost=torch.tensor([[0.,0.],[0.,1.]])
    plan,_,it=sinkhorn(cost,.001,1)
    with pytest.raises(RuntimeError,match='residual=.*epsilon=.*iterations=1'):
        normalize_plan(plan,cost,.001,it)
    for eps in [0.,float('nan'),float('inf')]:
        with pytest.raises(ValueError):sinkhorn(cost,eps)


@pytest.mark.parametrize('refresh',['population','epoch'])
def test_baseline_hard_soft_identical_banks_costs_plans_private_rng(refresh):
    torch.manual_seed(14)
    X=torch.randint(2,(2,3,4)).double();s=baseline(BinaryGenerator(2,4))
    hard=PopulationPairing('sinkhorn',seed=4,refresh=refresh,candidates=6,bank_filter='low-pop-likelihood')
    soft=PopulationPairing('sinkhorn-soft',seed=4,refresh=refresh,candidates=6,bank_filter='low-pop-likelihood')
    hard.begin_population(s);soft.begin_population(s)
    rng=torch.get_rng_state().clone()
    epoch=0 if refresh=='epoch' else None
    _,a=hard.match(s,X,epoch)
    contexts,b=soft.match(s,X,epoch)
    assert torch.equal(rng,torch.get_rng_state())
    for key in ['pairing_bank_sha256','pairing_candidate_bank_sha256','pairing_bank_selected_columns','pairing_mean_cost','pairing_iters_per_run']:
        assert a[key]==b[key]
    costs=torch.stack([torch.stack([s.generator(X,contexts.bank[:,m:m+1].expand(-1,3,-1,-1),None) for m in range(3)],2)])[0]
    observed=torch.where(X[:,:,None,:]==1,costs,1-costs)
    for r in range(2):
        expected,_,_=sinkhorn(observed[r].log().mean(-1),.1)
        torch.testing.assert_close(torch.tensor(b['pairing_plan'][r]),expected.float())
    assert b['pairing_columns'] is None and b['pairing_columns_valid'] is None
    if refresh=='epoch': assert soft.finish_epochs()['pairing_converged']


@pytest.mark.parametrize('runs,batch',[(1,1),(2,1),(1,3),(2,3)])
def test_upstream_linear_selected_variable_preserves_run_and_batch_axes(runs,batch):
    import ast,math
    from pathlib import Path
    source=Path('baseline/RL-EDA/source_code/utils/rl_eda_utils.py').read_text(encoding='utf-8')
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='LinearCustom')
    namespace={'torch':torch,'math':math,'Parameter':torch.nn.Parameter}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<upstream LinearCustom>','exec'),namespace)
    cls=namespace['LinearCustom']
    X=torch.randn(runs,batch,4);variables=torch.zeros(runs,batch,dtype=torch.long)
    hidden=cls(runs,4,4,3,batch)(X,variables)
    assert hidden.shape==(runs,batch,3)
    out=cls(runs,4,3,1,batch)(hidden,variables)
    assert out.shape==(runs,batch)
