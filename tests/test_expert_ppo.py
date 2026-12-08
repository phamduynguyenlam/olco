import torch

from environment.runner import train
from main_olco import Config
from utils.checkpoints import load_checkpoint
from utils.expert_policy import ExpertARPolicy


def test_mixture_probabilities_match_rollout_and_mask():
    policy = ExpertARPolicy(3,latent_dim=0,hidden=4,action_sizes=(2,3,2),uniform_mix=.1)
    latent = torch.empty(12,0)
    X,rollout = policy.sample(latent,True)
    old,neural = policy.score_behavior(X,latent)
    torch.testing.assert_close(old,policy.action_logits(X,latent).log_softmax(-1))
    torch.testing.assert_close(rollout,old.gather(-1,X.unsqueeze(-1)).squeeze(-1))
    uniform = torch.tensor([[.5,.5,0.],[1/3,1/3,1/3],[.5,.5,0.]])
    torch.testing.assert_close(old.exp(),.9*(.5*uniform+.5*neural.exp())+.1*uniform)


def test_expert_updates_use_frozen_mixture_denominator():
    import copy

    policy = ExpertARPolicy(1,latent_dim=0,hidden=4,uniform_mix=.2)
    behavior = copy.deepcopy(policy)
    X = torch.tensor([[0],[1]])
    old,neural = behavior.score_behavior(X,torch.empty(2,0))
    adv = torch.tensor([1.,-1.])
    weight = adv/old.exp()[torch.arange(2),0,X[:,0]].detach()
    expected_value = .1*.25*weight
    expected_gate = .1*torch.stack((weight*.5,weight*neural.exp()[torch.arange(2),0,X[:,0]].detach())).mean(-1)
    policy.update_experts(behavior,X,adv,old,neural,.1,.1)
    torch.testing.assert_close(policy.value_log_weights[0],expected_value-expected_value.max())
    torch.testing.assert_close(policy.gate_log_weights[0],expected_gate-expected_gate.max())
    assert not behavior.value_log_weights.any() and not behavior.gate_log_weights.any()


def test_expert_ppo_budget_and_checkpoint(tmp_path):
    config = Config(training_objective='expert-ppo',n=6,epistasis=1,hidden=5,layers=1,budget=11,
                    batch_size=5,ppo_epochs=2,device='cpu',out=str(tmp_path/'expert'))
    result = train(config)
    assert result['objective_evaluations']==11 and result['generator_updates']==6
    policy,payload = load_checkpoint(tmp_path/'expert'/'checkpoint.pt')
    assert payload['objective_id']=='expert-ppo-v1'
    assert policy.value_log_weights.abs().sum()>0
    assert policy.gate_log_weights.abs().sum()>0
