import math

import pytest
import torch

from main_olco import Config
from utils.posterior_ppo import PosteriorChain,categorical_ppo,leave_one_out_advantage,propose_reveals
from utils.olco_utils import make_policy


def test_local_ppo_loss_has_both_clip_directions_and_old_to_live_kl():
    old = torch.full((2,1,2),.5,dtype=torch.double).log().requires_grad_()
    raw = torch.tensor([[[.8,.2]],[[.2,.8]]],dtype=torch.double).log().requires_grad_()
    live = raw.log_softmax(-1)
    endpoint = torch.zeros(2,1,dtype=torch.long)
    advantage = leave_one_out_advantage(torch.tensor([500.,100.]),200.)
    torch.testing.assert_close(advantage,torch.tensor([2.,-2.],dtype=torch.double))
    loss,metrics = categorical_ppo(live,old,endpoint,advantage,.2,1.,.01)
    kl = .5*(math.log(.5/.8)+math.log(.5/.2))
    entropy = -(.8*math.log(.8)+.2*math.log(.2))
    assert metrics['ppo_clip_fraction'].item()==1
    assert loss.item()==pytest.approx(-.4+kl-.01*entropy)
    loss.backward()
    assert old.grad is None
    assert raw.grad[0,0,0]>0 and raw.grad[1,0,0]<0
    assert leave_one_out_advantage(torch.tensor([500.]),200.).item()==0


def test_posterior_chain_caches_accepted_rows_and_continues_between_refreshes():
    endpoint = torch.zeros(2,1,dtype=torch.long)
    initial = torch.zeros(2,1)
    steps = []
    rng = torch.Generator().manual_seed(9)
    global_state = torch.random.get_rng_state()
    def score(context):
        logits = torch.cat((context,torch.zeros_like(context)),dim=1)
        return logits[:,None,:].log_softmax(-1)

    def propose(context,generator):
        steps.append(context.clone())
        return context + torch.tensor([[1.],[-1000.]])

    chain = PosteriorChain(endpoint,initial,score(initial),score,propose,rng)
    assert chain.advance(2).item()==2
    assert chain.advance(2).item()==2
    torch.testing.assert_close(steps[2],torch.tensor([[2.],[0.]]))
    torch.testing.assert_close(chain.context,torch.tensor([[4.],[0.]]))
    torch.testing.assert_close(chain.old_logs,score(chain.context))
    assert torch.equal(torch.random.get_rng_state(),global_state)


def test_reveal_proposal_stays_in_prior_support_and_changes_at_most_one_block():
    reveal = torch.ones(16,12,dtype=torch.long)
    candidate = propose_reveals(reveal,torch.Generator().manual_seed(2),16,8)
    assert (candidate!=reveal).sum(1).max().item()==8
    assert ((candidate>=1)&(candidate<=16)).all()
    assert reveal.eq(1).all()


@pytest.mark.parametrize('arch,objective',[('continuous-ar','continuous-posterior-ppo'),
                                            ('masked-diffusion','diffusion-posterior-ppo')])
def test_mixed_sampler_log_prob_matches_training_likelihood(arch,objective):
    config = Config(policy_arch=arch,objective=objective,n=3,latent_dim=2,hidden=8,
                    layers=1,embedding_dim=4,diffusion_steps=4)
    torch.manual_seed(6)
    policy = make_policy(config,2).double()
    with torch.no_grad():
        if arch=='continuous-ar':
            z = torch.randn(6,2,dtype=torch.double)
            endpoint,rollout = policy.sample(z,return_action_log_probs=True)
            logs = policy.action_logits(endpoint,z).log_softmax(-1)
            replayed = logs.gather(-1,endpoint.unsqueeze(-1)).squeeze(-1)
        else:
            endpoint,schedule,rollout = policy.sample(6,return_log_prob=True)
            logs = policy.path_action_log_probs(endpoint,schedule)
            replayed = policy.path_log_prob(endpoint,schedule)
    torch.testing.assert_close(rollout,replayed,atol=1e-12,rtol=1e-12)
    assert logs.exp().min().item()>=.01-1e-12


@pytest.mark.parametrize('arch,objective,changed',[
    ('continuous-ar','continuous-posterior-ppo','posterior_latent_l2'),
    ('masked-diffusion','diffusion-posterior-ppo','posterior_reveal_changed_fraction')])
def test_posterior_runner_and_checkpoint(tmp_path,arch,objective,changed):
    import csv
    from environment.runner import train
    from utils.checkpoints import load_checkpoint

    out = tmp_path/'run'
    config = Config(policy_arch=arch,objective=objective,n=3,hidden=8,layers=1,
        ppo_epochs=6,budget=7,batch_size=3,device='cpu',out=str(out),ppo_clip=.17,ppo_uniform_mix=.03)
    summary = train(config)
    assert summary['fe']==summary['objective_evaluations']==7 and summary['generator_updates']==18
    assert summary['posterior_refreshes']==2 and summary['posterior_proposals']==8
    assert summary['advantage_std']==0 and changed in summary
    with (out/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row['posterior_proposals']) for row in rows]==[24,24,8]
    assert all(0<=float(row['posterior_mh_acceptance'])<=1 for row in rows)
    assert all(float(row['kl'])>=-1e-6 for row in rows)
    policy,payload = load_checkpoint(out/'checkpoint.pt')
    assert policy.uniform_mix==.03 and payload['resolved_config'].ppo_clip==.17
    assert payload['ppo_ratio_reference']==payload['ppo_kl_reference']=='training'
    if arch=='masked-diffusion':
        assert summary['update_denoiser_forwards']==15 and payload['config']['latent_dim'] is None
