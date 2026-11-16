import math
import pytest
import torch

from scripts.rl_eda_cost import population_bank_scores
from scripts.rl_eda_pairing import PopulationPairing
from test_rl_eda_pairing import strategy


def test_bank_scores_use_whole_solution_mixture_not_mean_bit_mixture():
    nll = torch.tensor([[[.1, .7, 1.2], [.9, .3, .8]]],dtype=torch.double)
    log_q = -64*nll
    expected = (log_q-(log_q.exp().mean(2,keepdim=True)).log()).amax(1)
    torch.testing.assert_close(population_bank_scores(nll,64),expected)
    wrong = (-nll-(torch.logsumexp(-nll,2,keepdim=True)-math.log(3))).amax(1)
    assert not torch.allclose(expected,wrong)
    assert torch.isfinite(population_bank_scores(nll*10000,64)).all()


def test_filter_keeps_full_bank_when_all_scores_positive_and_is_independent_of_matching(monkeypatch):
    from scripts import rl_eda_pairing as module
    log_q = torch.tensor([[[-1.,-2.,-5.,-6.],[-6.,-5.,-2.,-1.]],
                          [[-2.,-1.,-6.,-5.],[-5.,-6.,-1.,-2.]]],dtype=torch.double)
    scores = population_bank_scores(-log_q/3,3)
    assert (scores>0).all()
    calls = []
    def cost(name,generator,X,masks,strategy,context=None):
        assert name=='nll'
        calls.append(1)
        return (log_q/3)[:,:, (len(calls)-1)%4].to(X)
    monkeypatch.setattr(module,'column_cost',cost)
    X = torch.zeros(2,2,3,dtype=torch.double)
    rng = torch.get_rng_state().clone()
    filtered = PopulationPairing('random-bank',seed=8,candidates=4,bank_filter='low-pop-likelihood')
    control = PopulationPairing('random-bank',seed=8,candidates=4)
    _, info = filtered.match(strategy(),X)
    _, baseline = control.match(strategy(),X)
    _, hungarian = PopulationPairing('hungarian',seed=8,candidates=4,bank_filter='low-pop-likelihood').match(strategy(),X)
    expected = scores.argsort(dim=1,stable=True)[:,:2]
    assert info['pairing_bank_selected_columns']==expected.tolist()
    assert info['pairing_bank_selected_columns']==hungarian['pairing_bank_selected_columns']
    assert baseline['pairing_bank_selected_columns']==[[0,1],[0,1]]
    assert info['pairing_candidate_bank_sha256']==baseline['pairing_candidate_bank_sha256']
    assert info['pairing_bank_sha256']==hungarian['pairing_bank_sha256']
    assert info['pairing_columns']==baseline['pairing_columns']  # same matching RNG
    assert info['pairing_candidates_negative_score']==[0,0]
    assert all(v>0 for v in info['pairing_bank_max_score'])
    assert all(sorted(p)==[0,1] for p in info['pairing_columns'])
    assert len(calls)==12  # M forwards each; no additional B scoring forwards
    assert torch.equal(rng,torch.get_rng_state())


def test_filter_stable_ties_and_default_none_preserves_original_bank():
    class ConstantGenerator(torch.nn.Module):
        def forward(self,X,masks,dummy):
            return torch.full_like(X,.5)
    s = strategy()
    s.generator = ConstantGenerator()
    X = torch.zeros(2,3,4)
    pairing = PopulationPairing('random-bank',seed=2,bank_filter='low-pop-likelihood',candidates=5)
    _, info = pairing.match(s,X)
    assert info['pairing_bank_selected_columns']==[[0,1,2],[0,1,2]]
    assert max(abs(v) for v in info['pairing_bank_max_score'])<1e-12
    default = PopulationPairing('random-bank',seed=2)
    masks, info = default.match(s,X)
    orders = torch.rand(2,3,4,generator=PopulationPairing('random-bank',seed=2).rng(1)).argsort(-1)
    P = torch.nn.functional.one_hot(orders,4).float()
    original = P.transpose(-1,-2)@torch.ones(4,4).triu(1)@P
    columns = torch.tensor(info['pairing_columns'])
    torch.testing.assert_close(masks,original.gather(1,columns[:,:,None,None].expand(-1,-1,4,4)))


def test_filter_uses_population_snapshot_and_candidate_validation():
    class Generator(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(.3))
        def forward(self,X,masks,dummy):
            return (self.weight+(masks*X[:,:,:,None]).sum(-2)).sigmoid()
    s = strategy()
    s.generator = Generator()
    X = torch.tensor([[[0.,1.,0.],[1.,0.,1.]]])
    a = PopulationPairing('random-bank',refresh='epoch',bank_filter='low-pop-likelihood',candidates=5)
    b = PopulationPairing('random-bank',refresh='epoch',bank_filter='low-pop-likelihood',candidates=5)
    a.begin_population(s)
    b.begin_population(s)
    with torch.no_grad():s.generator.weight.fill_(99.)
    _, info = a.match(s,X,epoch=0)
    _, other = b.match(s,X,epoch=0,cost_generator=b.cost_generator)
    assert info['pairing_bank_max_score']==other['pairing_bank_max_score']
    assert info['pairing_bank_selected_columns']==other['pairing_bank_selected_columns']
    for m,filter_mode in [(1,'none'),(2,'low-pop-likelihood')]:
        with pytest.raises(ValueError):
            PopulationPairing('random-bank',candidates=m,bank_filter=filter_mode).match(s,X)
