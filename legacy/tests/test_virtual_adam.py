import copy
import random
import numpy as np
import pytest
import torch
from legacy.latent.virtual_adam import VirtualAdam


def assert_tree_equal(a,b):
    if isinstance(a,torch.Tensor):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:assert_tree_equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):assert_tree_equal(x,y)
    else:assert a==b


@pytest.mark.parametrize('steps',[1,5])
@pytest.mark.parametrize('warm',[0,3])
def test_scratch_matches_real_adam_groups_moments_steps_and_clipping(steps,warm):
    torch.manual_seed(13)
    live=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.Tanh(),torch.nn.Linear(4,1)).double()
    groups=[{'params':list(live[0].parameters()),'lr':.03},
            {'params':list(live[2].parameters()),'lr':.007}]
    optimizer=torch.optim.Adam(groups,betas=(.8,.95),eps=1e-7,weight_decay=.02,amsgrad=True)
    X=torch.randn(5,3,dtype=torch.double)
    def loss(model):return (model(X).square()+2*model(X)).mean()
    for _ in range(warm):
        optimizer.zero_grad();loss(live).backward()
        torch.nn.utils.clip_grad_norm_(live.parameters(),.07);optimizer.step()
    expected=copy.deepcopy(live)
    expected_groups=[{**{k:v for k,v in g.items() if k!='params'},'params':list(expected[j].parameters())}
                     for g,j in zip(optimizer.param_groups,[0,2])]
    real=torch.optim.Adam(expected_groups,**copy.deepcopy(optimizer.defaults))
    real.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    virtual=VirtualAdam(live,optimizer)
    before_params=copy.deepcopy(live.state_dict());before_optimizer=copy.deepcopy(optimizer.state_dict())
    before_grads=[None if p.grad is None else p.grad.clone() for p in live.parameters()]
    rng=torch.get_rng_state().clone()
    got=virtual.run(loss,steps,.07)
    for _ in range(steps):
        real.zero_grad(set_to_none=True);loss(expected).backward()
        torch.nn.utils.clip_grad_norm_(expected.parameters(),.07,error_if_nonfinite=True);real.step()
    assert_tree_equal(got.state_dict(),expected.state_dict())
    assert_tree_equal(virtual.optimizer.state_dict(),real.state_dict())
    assert_tree_equal(live.state_dict(),before_params)
    assert_tree_equal(optimizer.state_dict(),before_optimizer)
    for p,g in zip(live.parameters(),before_grads):
        if g is None:assert p.grad is None
        else:torch.testing.assert_close(p.grad,g,rtol=0,atol=0)
    assert torch.equal(rng,torch.get_rng_state())
    assert virtual.last_steps==virtual.last_backwards==steps
    first=copy.deepcopy(got.state_dict())
    virtual.run(loss,steps,.07)
    assert_tree_equal(first,virtual.policy.state_dict())


def test_virtual_rng_buffers_and_nonfinite_rejection():
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__();self.weight=torch.nn.Parameter(torch.ones(2))
            self.register_buffer('calls',torch.zeros(()))
            self.register_buffer('temporary',torch.zeros(()),persistent=False)
        def forward(self):
            self.calls.add_(1);self.temporary.add_(1)
            random.random();np.random.random()
            return (self.weight*torch.rand(2)).sum()
    p=Policy();opt=torch.optim.Adam(p.parameters(),lr=.1);v=VirtualAdam(p,opt)
    rng=torch.get_rng_state().clone();python=random.getstate();numpy=np.random.get_state()
    v.run(lambda model:model(),5,1.)
    state=copy.deepcopy(v.policy.state_dict())
    assert p.calls==p.temporary==0 and v.policy.temporary==5
    v.run(lambda model:model(),5,1.)
    assert_tree_equal(state,v.policy.state_dict());assert v.policy.temporary==5
    assert torch.equal(rng,torch.get_rng_state()) and random.getstate()==python
    np.testing.assert_equal(np.random.get_state(),numpy)
    with pytest.raises(FloatingPointError):v.run(lambda model:model.weight.sum()*float('nan'))
    assert torch.equal(rng,torch.get_rng_state()) and not opt.state
    with pytest.raises(FloatingPointError):
        v.run(lambda model:(model.weight-model.weight.detach()).sqrt().sum())
    assert v.last_backwards==1 and v.last_steps==0
