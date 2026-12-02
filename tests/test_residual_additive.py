import csv
from itertools import product

import torch
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector

from environment.runner import train
from main_olco import Config
from utils.checkpoints import load_checkpoint
from utils.residual_additive import Geometry,ResidualARPolicy,geometry_batch,residual_direction,score_matrix


def test_geometry_and_scores_match_autograd_under_exact_enumeration():
    torch.manual_seed(7)
    policy = ResidualARPolicy(3,4,2,2).double()
    X = torch.tensor(list(product((0,1),repeat=3)))
    logits = policy.logits(X)
    selected = F.logsigmoid((2*X-1)*logits)
    probability = selected.sum(1).exp()
    parameters = tuple(policy.parameters())

    def grad(value):
        return parameters_to_vector(torch.autograd.grad(value,parameters,retain_graph=True))

    expected_scores = torch.stack([grad(row.sum()) for row in selected])
    torch.testing.assert_close(score_matrix(policy,X),expected_scores,atol=1e-12,rtol=0)
    marginal = (probability[:,None]*X).sum(0)
    expected_a = torch.stack([grad(value) for value in marginal])
    center = torch.tensor([.2,.5,.7],dtype=torch.double)
    estimates = [geometry_batch(policy,row[None],center) for row in X]
    a = sum(weight*row[0] for weight,row in zip(probability.detach(),estimates))
    expected_f = sum(probability[i]*(logits[i,j].sigmoid()*(1-logits[i,j].sigmoid()))*grad(logits[i,j]).square()
                     for i in range(len(X)) for j in range(policy.dimension))
    fisher = sum(weight*row[1] for weight,row in zip(probability.detach(),estimates))
    torch.testing.assert_close(a,expected_a,atol=1e-12,rtol=0)
    torch.testing.assert_close(fisher,expected_f,atol=1e-12,rtol=0)


def test_projection_annihilates_additive_direction_and_ablation_recovers_full_gradient():
    generator = torch.Generator().manual_seed(8)
    a = torch.randn(2,9,generator=generator,dtype=torch.double)
    a = torch.cat([a,a[:1]])
    h = torch.rand(9,generator=generator,dtype=torch.double)+.25
    geometry = Geometry.build(a,h)
    scores = torch.randn(5,9,generator=generator,dtype=torch.double)
    residual = torch.arange(5,dtype=torch.double)
    coefficients = torch.tensor([1.,2.,-3.],dtype=torch.double)
    dependency = geometry.dependency(scores)
    torch.testing.assert_close(dependency@a.T,torch.zeros(5,3,dtype=torch.double),atol=1e-12,rtol=0)
    torch.testing.assert_close(geometry.dependency(coefficients@a),torch.zeros_like(h),atol=1e-12,rtol=0)
    combined,diagnostics = residual_direction(geometry,scores,residual,coefficients,2.,preconditioned=True)
    torch.testing.assert_close(combined,(residual@scores/len(scores)+coefficients@a)/h,atol=1e-12,rtol=0)
    assert diagnostics['residual_geometry_rank']==2
    _,singleton = residual_direction(geometry,scores[:1],residual[:1],coefficients,2.)
    assert singleton['residual_alpha']==0 and singleton['residual_noise'] is None


def test_residual_runner_counts_only_rewarded_samples_and_loads_checkpoint(tmp_path):
    out = tmp_path/'run'
    config = Config(policy_arch='residual-ar',objective='residual-additive',n=4,hidden=8,layers=1,
        residual_init_fe=5,residual_geometry_samples=13,residual_kl_samples=9,
        residual_archive_size=7,residual_chunk_size=4,batch_size=3,budget=12,device='cpu',out=str(out))
    summary = train(config)
    assert summary['fe']==summary['objective_evaluations']==12
    assert summary['residual_alpha']==0 and summary['residual_noise'] is None
    assert 0<summary['generator_updates']<=3 and summary['kl']<=config.residual_kl_delta
    with (out/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row['fe']) for row in rows]==[5,8,11,12]
    assert [int(row['residual_geometry_samples']) for row in rows]==[0,13,13,13]
    assert rows[0]['residual_phase']=='warmup' and rows[0]['generator_updates']=='0'
    assert [int(row['residual_archive_size']) for row in rows]==[0,5,7,7]
    policy,payload = load_checkpoint(out/'checkpoint.pt')
    assert policy.policy_arch=='residual-ar' and payload['generator_optimizer'] is None
    assert len(payload['residual_archive'])==7 and payload['residual_initial_evaluations']==5
    defaults = Config(policy_arch='residual-ar',objective='residual-additive',n=128).validate()
    assert defaults.batch_size==64 and defaults.resolved_residual_geometry_samples==4096
