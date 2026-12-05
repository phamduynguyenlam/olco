from itertools import product

import pytest
import torch
from torch.nn import functional as F

from main_olco import Config,parser
from utils.loss import per_bit_surrogate_loss,preference_transfer_loss
from legacy.posterior_ppo import PosteriorChain,categorical_ppo,train_posterior_ppo


def categorical(probability):
    p = torch.tensor(probability,dtype=torch.double)
    return torch.stack((1-p,p),dim=-1).log().requires_grad_()


@pytest.mark.parametrize(('ratio_ref','kl_ref'),list(product(('training','generation'),repeat=2)))
def test_independent_references_and_gradients(ratio_ref,kl_ref):
    live = categorical([[.6,.3],[.7,.4]])
    train = categorical([[.5,.8],[.4,.6]])
    generation = categorical([[.2,.5],[.7,.8]])
    actions = torch.tensor([[1,0],[0,1]])
    advantage = torch.tensor([1.,-1.],dtype=torch.double,requires_grad=True)
    old = {'training':train.detach(),'generation':generation.detach()}
    options = dict(ratio_reference=ratio_ref,kl_reference=kl_ref,kl_coef=.7,
                   entropy_coef=.01,clipping=False,clip_epsilon=.2)
    loss,info = per_bit_surrogate_loss(live,train,generation,actions,advantage,**options)
    r = (live.exp()/old[ratio_ref].exp()).gather(-1,actions.unsqueeze(-1)).squeeze(-1)
    kl = (old[kl_ref].exp()*(old[kl_ref]-live)).sum(-1).mean()
    expected = -(r*advantage.detach()[:,None]).mean()+.7*kl+.01*(live.exp()*live).sum(-1).mean()
    torch.testing.assert_close(loss,expected)
    torch.testing.assert_close(info['ratio_mean'],r.mean())
    torch.testing.assert_close(info['ratio_max'],r.max())
    torch.testing.assert_close(info['kl'],kl)
    actual_grad = torch.autograd.grad(loss,(live,train,generation,advantage),allow_unused=True)
    assert actual_grad[1:]==(None,None,None)
    torch.testing.assert_close(actual_grad[0],torch.autograd.grad(expected,live)[0])

    options.update(clipping=True)
    same,_ = per_bit_surrogate_loss(live,train,train,actions,advantage,**options)
    historical,_ = categorical_ppo(live,train,actions,advantage,.2,.7,.01)
    observed = (live-train.detach()).gather(-1,actions.unsqueeze(-1)).squeeze(-1).exp()
    clipped = observed.clamp(.8,1.2)
    signed = advantage.detach()[:,None]
    original = (-torch.minimum(observed*signed,clipped*signed).mean()
                +.7*(train.detach().exp()*(train.detach()-live)).sum(-1).mean()
                +.01*(live.exp()*live).sum(-1).mean())
    torch.testing.assert_close(same,original)
    torch.testing.assert_close(historical,original)
    torch.testing.assert_close(torch.autograd.grad(same,live)[0],torch.autograd.grad(original,live)[0])


def test_mh_refresh_updates_train_reference_for_generation_ratio(monkeypatch):
    import legacy.posterior_ppo as module
    config = Config(objective='continuous-posterior-ppo',ppo_epochs=2,
                    posterior_mh_steps=1,posterior_refresh_every=1,
                    ratio_reference='generation',kl_reference='training',surrogate_clipping='off').validate()
    actions = torch.ones(2,1,dtype=torch.long)
    generation = categorical([[.2],[.3]]).detach()
    proposed = categorical([[.7],[.8]]).detach()
    chain = PosteriorChain(actions,torch.zeros(2,1),generation,lambda _:proposed,
                           lambda z,_:z+1,torch.Generator().manual_seed(1))
    policy = torch.nn.Linear(1,2).double()
    optimizer = torch.optim.Adam(policy.parameters(),lr=.001)
    calls = []

    def observe(live,train,old,actions,advantage,**options):
        calls.append((train.clone(),old.clone(),options))
        return per_bit_surrogate_loss(live,train,old,actions,advantage,**options)

    monkeypatch.setattr(module,'per_bit_surrogate_loss',observe)
    metrics = train_posterior_ppo(policy,optimizer,actions,torch.tensor([1.,2.]),chain,
        lambda z:policy(z.double()).unsqueeze(1).log_softmax(-1),config,
        old_generation_log_probs=generation)
    assert metrics['posterior_mh_acceptance']==1
    assert len(calls)==3
    for train,old,options in calls:
        torch.testing.assert_close(train,proposed)
        torch.testing.assert_close(old,generation)
        assert (options['ratio_reference'],options['kl_reference'])==('generation','training')


def test_preference_joint_normalization_and_detach():
    live = torch.tensor([-4.,-6.],requires_grad=True)
    loser = torch.tensor([-7.,-4.],requires_grad=True)
    old = torch.tensor([-6.,-7.],requires_grad=True)
    old_loser = torch.tensor([-7.,-6.],requires_grad=True)
    loss,info = preference_transfer_loss(live,loser,old,old_loser,dimension=16)
    margin = torch.tensor([2.,-1.])
    torch.testing.assert_close(info['preference_margin'],margin.mean())
    torch.testing.assert_close(loss,-F.logsigmoid(margin).mean()/16)
    loss.backward()
    assert old.grad is None and old_loser.grad is None
    torch.testing.assert_close(live.grad,-(-margin).sigmoid()/32)
    empty = live[:0]
    assert preference_transfer_loss(empty,empty,empty,empty,dimension=16)[0]==0


def test_cli_defaults_and_fixed_paths():
    opts = parser().parse_args(['--objective','continuous-posterior-ppo','--kl-reference','generation'])
    cfg = Config(**vars(opts)).validate()
    assert cfg.resolved_ratio_reference=='training'
    assert cfg.to_dict()['kl_reference']=='generation'
    assert cfg.resolved_surrogate_clipping=='on'
    legacy = Config().validate()
    assert (legacy.resolved_ratio_reference,legacy.resolved_kl_reference,legacy.resolved_surrogate_clipping)==(
        'generation','generation','off')
    with pytest.raises(SystemExit):
        parser().parse_args(['--mlp-sharing','per-variable'])
    with pytest.raises(ValueError,match='ratio-reference'):
        Config(policy_arch='masked-diffusion',objective='diffusion-weighted-elbo',ratio_reference='generation').validate()
    with pytest.raises(ValueError,match='surrogate-clipping'):
        Config(policy_arch='masked-diffusion',objective='diffusion-posterior-ppo',surrogate_clipping='off').validate()


@pytest.mark.parametrize('objective',['diffusion-posterior-ppo','diffusion-posterior-ppo-replay'])
@pytest.mark.parametrize(('ratio_ref','kl_ref'),list(product(('training','generation'),repeat=2)))
def test_diffusion_reference_choices_reach_loss_logs_and_checkpoint(tmp_path,monkeypatch,objective,ratio_ref,kl_ref):
    import csv
    import json

    import legacy.posterior_ppo as module
    from environment.runner import train
    from utils.checkpoints import load_checkpoint

    cfg = Config(policy_arch='masked-diffusion',objective=objective,ratio_reference=ratio_ref,
        kl_reference=kl_ref,replay_variant='preference-transfer' if objective.endswith('-replay') else 'baseline',
        n=4,hidden=8,layers=1,attention_heads=2,ffn_dim=12,diffusion_steps=3,ppo_epochs=2,
        posterior_refresh_every=1,batch_size=3,budget=7,device='cpu',out=str(tmp_path/'run'))
    generation_ref = None
    training_ref = None
    original_advance = PosteriorChain.advance
    changed = False

    def capture_advance(chain,steps):
        nonlocal generation_ref,training_ref,changed
        if not hasattr(chain,'generation_reference'):
            chain.generation_reference = chain.old_logs.clone()
        generation_ref = chain.generation_reference
        accepted = original_advance(chain,steps)
        training_ref = chain.old_logs
        changed = changed or not torch.equal(training_ref,generation_ref)
        return accepted

    def observe(live,old_train,old_generation,actions,advantages,**options):
        torch.testing.assert_close(old_train,training_ref)
        torch.testing.assert_close(old_generation,generation_ref)
        assert old_train.shape==old_generation.shape==(*actions.shape,2)
        assert options['ratio_reference']==ratio_ref and options['kl_reference']==kl_ref
        assert options['clipping'] and options['clip_epsilon']==.2
        return per_bit_surrogate_loss(live,old_train,old_generation,actions,advantages,**options)

    monkeypatch.setattr(PosteriorChain,'advance',capture_advance)
    monkeypatch.setattr(module,'per_bit_surrogate_loss',observe)
    summary = train(cfg)
    assert changed and summary['fe']==7 and summary['generator_updates']==6
    out = tmp_path/'run'
    config = json.loads((out/'config.json').read_text())
    _,payload = load_checkpoint(out/'checkpoint.pt')
    for record in (config,payload):
        assert record['ratio_scope']=='per-token'
        assert (record['ppo_ratio_reference'],record['ppo_kl_reference'])==(ratio_ref,kl_ref)
    assert payload['resolved_config'].ratio_reference==ratio_ref
    assert payload['resolved_config'].kl_reference==kl_ref
    start = (out/'metrics.txt').read_text().splitlines()[0]
    assert f'ppo_ratio_reference={ratio_ref}' in start and f'ppo_kl_reference={kl_ref}' in start
    with (out/'metrics.csv').open() as stream:
        for row in csv.DictReader(stream):
            assert 0<float(row['ratio_mean'])<=float(row['ratio_max'])
