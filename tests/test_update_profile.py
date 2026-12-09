from dataclasses import replace

import torch

from conditional_transfer.strategy import ConditionalOLCO
from main_olco import Config


def test_cpu_profile_preserves_updates_and_measures_each_stage():
    cfg = Config(n=4,hidden=5,layers=1,ppo_epochs=3)
    reference = None
    for enabled in (False,True):
        torch.manual_seed(17)
        strategy = ConditionalOLCO(replace(cfg,profile_updates=enabled),2,'cpu')
        strategy.replay_buffer.add(torch.zeros(1,4,dtype=torch.long),torch.tensor([100.]),torch.empty(1,0),0)
        X = strategy.sample_solutions(3)
        metrics = strategy.updateDistribution(X,torch.arange(3).float())
        parameters = [p.detach().clone() for p in strategy.policy.parameters()]
        if not enabled:
            reference = parameters
        else:
            for before,after in zip(reference,parameters,strict=True):
                torch.testing.assert_close(before,after,atol=0,rtol=0)
            assert metrics['profile_steps']==3
            for stage in ('fresh_forward','replay_forward','backward','grad_clip','adam',
                          'grad_norm_fp64','loss_finite_check','grad_norm_finite_check'):
                assert metrics[f'profile_{stage}_wall_ms']>0
                assert metrics[f'profile_{stage}_cuda_ms'] is None
            assert metrics['profile_gpu_telemetry_status']=='cpu'
