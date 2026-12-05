import copy
from itertools import product

import pytest
import torch

from main_olco import Config
from utils.continuous_policy import ContinuousARPolicy
from legacy.latent.estimators import ContinuousJointRatioEstimator,clip_joint_grad_norm
from utils.rewards import HistoricalFitness


def test_joint_loss_and_gradient_match_exact_objective_under_generation_proposal():
    torch.manual_seed(17)
    policy = ContinuousARPolicy(3, latent_dim=2).double()
    old = copy.deepcopy(policy).requires_grad_(False)
    with torch.no_grad():
        policy.latent_weight.add_(.25)
        policy.backbone.net[-1].bias.add_(torch.tensor([-.2,.2]))
    X = torch.tensor(list(product(range(2),repeat=3)))
    G = torch.tensor([[-1.,.2]],dtype=torch.double).expand(len(X),-1)
    T = torch.tensor([[.4,1.]],dtype=torch.double).expand(len(X),-1)
    old_gen = old.log_prob(X,G)
    old_train = old.log_prob(X,T)
    paired = old.log_prob_matrix(X,T[:1])[:,0]
    torch.testing.assert_close(paired,old_train)
    proposal = old_gen.exp()
    utility = X.double() @ torch.tensor([1.,-2.,3.],dtype=torch.double)
    estimator = ContinuousJointRatioEstimator()
    beta = .3
    # Integrate the singleton estimator against the actual generation proposal.
    actual = sum(proposal[i]*estimator.estimate(policy,X[i:i+1],T[i:i+1],
        utility[i:i+1],old_gen[i:i+1],old_train[i:i+1],beta).loss for i in range(len(X)))
    live = policy.log_prob(X,T)
    exact = (live.exp()*(-utility+beta*(live-old_train))).sum()
    torch.testing.assert_close(actual,exact)
    params = tuple(policy.parameters())
    for a,b in zip(torch.autograd.grad(actual,params),torch.autograd.grad(exact,params)):
        torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-9)

    # At the snapshot the reference is T, even though the denominator is G.
    snapshot = copy.deepcopy(old).requires_grad_(True)
    result = estimator.estimate(snapshot,X,T,torch.zeros_like(utility),old_gen,old_train,1.)
    assert result.diagnostics['estimated_reverse_kl']==0.
    for grad in torch.autograd.grad(result.loss,tuple(snapshot.parameters())):
        assert not grad.any()


def test_reverse_kl_product_is_finite_when_delta_underflows():
    from types import SimpleNamespace

    live = torch.tensor([-1000.],dtype=torch.double,requires_grad=True)
    zero = torch.zeros_like(live)
    policy = SimpleNamespace(log_prob=lambda X,Z:live)
    result = ContinuousJointRatioEstimator().estimate(policy,None,None,zero,zero,zero,1.)
    assert result.loss.item()==1.
    assert torch.autograd.grad(result.loss,live)[0].item()==0.


def test_joint_norm_clips_large_finite_float32_gradients():
    param = torch.nn.Parameter(torch.zeros(2))
    param.grad = torch.tensor([3e20,4e20])
    norm = clip_joint_grad_norm([param],10.)
    assert norm.item()==pytest.approx(5e20)
    torch.testing.assert_close(param.grad,torch.tensor([6.,8.]))


def test_utility_only_uses_prior_fitness_and_handles_singletons():
    history = HistoricalFitness()
    rewards = torch.tensor([10.],requires_grad=True)
    utility,stats = history.utility(rewards)
    assert utility.item()==10. and not utility.requires_grad
    assert stats['utility_history_count']==0 and stats['utility_std']==0.
    history.observe(rewards)
    history.observe(torch.tensor([14.,18.]))
    utility,stats = history.utility(torch.tensor([22.]))
    assert stats['utility_baseline']==14.
    assert stats['utility_scale']==pytest.approx((32/3)**.5)
    assert utility.item()==pytest.approx(8/(32/3)**.5)
    assert history.state_dict()=={'count':3,'mean':14.,'m2':32.}


@pytest.mark.parametrize('kwargs',[{'cross_training':'none'},
    {'cross_training':'low-pop-likelihood'},{'latent_pairing':'sinkhorn-soft'},
    {'latent_pairing_cost':'alignment'},{'mi_coef':.1},{'permutation_mode':'independent'}])
def test_joint_rejects_incompatible_training_modes(kwargs):
    with pytest.raises(ValueError,match='joint-ratio'):
        Config(objective='joint-ratio',**kwargs).validate()


def test_joint_run_checkpoint_and_plot_metadata(tmp_path):
    import csv
    from environment.runner import train
    from plot import read_runs,problem_group
    from utils.checkpoints import load_checkpoint

    out = tmp_path/'joint'
    config = Config(objective='joint-ratio',reward='raw',n=4,budget=7,batch_size=3,
        latent_candidates=1,ppo_epochs=3,latent_refresh_every=2,device='cpu',out=str(out))
    summary = train(config)
    assert summary['fe']==summary['objective_evaluations']==7
    assert summary['generator_updates']==9
    assert not (out/'latents.jsonl').exists()
    _,payload = load_checkpoint(out/'checkpoint.pt')
    assert payload['architecture_id']=='continuous-ar-v1'
    assert payload['objective_id']=='joint-ratio-reverse-kl-v1'
    assert payload['resolved_config'].reward=='raw'
    assert payload['resolved_config'].kl_reference=='training'
    assert payload['reward_history']['count']==7
    with (out/'metrics.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert [row['utility_history_count'] for row in rows]==['0','3','6']
    assert float(rows[-1]['ratio_ess'])==1.
    plotted = read_runs([out])[0]['config']
    assert plotted['reward']=='raw'
    assert problem_group(plotted)!=problem_group({**plotted,'objective_id':'rl-eda-per-bit-v1'})
