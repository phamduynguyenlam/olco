import torch

from environment.runner import train
from main_olco import Config
from utils.checkpoints import load_checkpoint
from utils.continuous_policy import ContinuousARPolicy


def test_per_variable_mlp_masks_prefix_and_keeps_output_heads_independent():
    policy = ContinuousARPolicy(4,latent_dim=2,hidden=8,uniform_mix=.005).double()
    z = torch.randn(6,2,dtype=torch.double)
    x,rollout = policy.sample(z,return_action_log_probs=True)
    logits = policy.action_logits(x,z).log_softmax(-1)
    torch.testing.assert_close(rollout,logits.gather(-1,x.unsqueeze(-1)).squeeze(-1))
    altered = x.clone()
    altered[:,2:] = 1-altered[:,2:]
    torch.testing.assert_close(policy.action_logits(altered,z)[:,:3],policy.action_logits(x,z)[:,:3])
    with torch.no_grad():
        policy.backbone.net[-1].bias[2,1].add_(2.)
    updated = policy.action_logits(x,z).log_softmax(-1)
    torch.testing.assert_close(updated[:,[0,1,3]],logits[:,[0,1,3]])
    assert not torch.allclose(updated[:,2],logits[:,2])


def test_per_variable_mlp_conditional_transfer_and_checkpoint(tmp_path):
    cfg = Config(reward='raw',n=4,hidden=8,latent_dim=2,
                 ppo_epochs=2,budget=7,batch_size=3,device='cpu',out=str(tmp_path/'per-variable'))
    summary = train(cfg)
    assert summary['fe']==summary['objective_evaluations']==7 and summary['generator_updates']==6
    policy,payload = load_checkpoint(tmp_path/'per-variable'/'checkpoint.pt')
    assert policy.combiner_type.startswith('per-variable-prefix-mlp')
    assert payload['generator_optimizer']['param_groups'][0]['lr']==.001
    assert payload['effective_reward']=='raw'
    assert policy.backbone.net[0].weight.shape[0]==cfg.n
