from dataclasses import replace
import csv
import math

import pytest
import torch

from conditional_transfer.strategy import ConditionalOLCO
from environment.runner import train
from main_olco import Config, parser
from utils.checkpoints import load_checkpoint
from conditional_transfer.teacher import ConditionalTransferContext, calibrate_transfer
from utils.loss import conditional_transfer_loss, per_bit_surrogate_loss
from utils.run_naming import run_directory_name


def config(**overrides):
    defaults = dict(n=4,epistasis=1,hidden=5,layers=1,
                    embedding_dim=3,latent_dim=2,likelihood_chunk_size=2,
                    batch_size=10,budget=30,ppo_epochs=3,
                    replay_temperature=2.,replay_coef=.7,device='cpu',
                    transfer_teacher_normalization='raw')
    return Config(**(defaults | overrides)).validate()


X = torch.tensor([[0,0,0,0],[1,0,1,0],[1,0,0,0],[0,1,0,1]])
FITNESS = torch.tensor([3.,1.,7.,0.])


def prepare(cfg, rewards=FITNESS):
    elites = tuple(dict(solution=x,fitness=f) for x,f in zip(X[1:],[2.,4.,6.],strict=True))
    return ConditionalTransferContext.prepare(X,rewards,elites,cfg,torch.Generator().manual_seed(7))


@pytest.mark.parametrize('changes', [
    {'transfer_weight':'other'}, {'transfer_grad_ratio':1.}, {'transfer_grad_ratio':float('nan')},
    {'transfer_delta':-1.}, {'transfer_samples':-1}, {'transfer_samples':1.5},
    {'replay_temperature':0.},
    {'transfer_density_lambda':-1.}, {'transfer_density_bandwidth':0.},
    {'transfer_teacher':'classifier','transfer_density_lambda':.5},
])
def test_validation(changes):
    with pytest.raises(ValueError):
        config(**changes)


def test_conditional_only_requires_fixed_weight():
    with pytest.raises(ValueError,match='requires --transfer-weight fixed'):
        config(fresh_ppo_coef=0.,transfer_weight='grad')


def test_conditional_transfer_defaults_without_latent_and_explicit_latent(monkeypatch):
    arguments = []
    cfg = Config(**vars(parser().parse_args(arguments))).validate()
    assert cfg.latent_dim==0
    assert (cfg.hidden,cfg.layers,cfg.fresh_ppo_coef,cfg.replay_coef,cfg.transfer_weight)==(64,2,1.,1.,'fixed')
    assert (cfg.replay_temperature,cfg.transfer_teacher_normalization)==(.5,'rank')
    assert (cfg.batch_size,cfg.budget,cfg.ppo_epochs,cfg.lr,cfg.resolved_reward)==(10,10_000,50,.001,'rank')
    assert (cfg.ppo_kl_coef,cfg.ppo_clip,cfg.ppo_entropy_coef,cfg.grad_clip)==(1.,.2,0.,10.)
    assert (cfg.transfer_loss,cfg.transfer_samples,cfg.ppo_uniform_mix)==('nll',2,.01)
    assert (cfg.replay_pool_size,cfg.replay_capacity,cfg.replay_selection)==(512,128,'top')
    assert replace(cfg,replay_capacity=4).validate().replay_selection=='top'
    with pytest.raises(ValueError,match='capacity >= topk'):
        replace(cfg,replay_capacity=4,replay_selection='diverse').validate()
    explicit = Config(**vars(parser().parse_args(arguments+['--latent-dim','16']))).validate()
    assert explicit.latent_dim==16
    relative = Config(**vars(parser().parse_args(arguments+['--transfer-loss','relative']))).validate()
    assert (relative.replay_selection,relative.transfer_teacher_normalization,relative.replay_temperature)==('top','rank',.5)
    assert relative.ppo_uniform_mix==.01
    controls = ['--ppo-uniform-mix','0.005','--replay-selection','diverse',
                '--transfer-teacher-normalization','elite-zscore','--replay-temperature','1']
    override = Config(**vars(parser().parse_args(arguments+controls))).validate()
    assert override.ppo_uniform_mix==.005
    assert (override.replay_selection,override.transfer_teacher_normalization,override.replay_temperature)==('diverse','elite-zscore',1.)
    def unexpected(*args,**kwargs):
        pytest.fail('Unconditional transfer requested Gaussian noise')

    monkeypatch.setattr(torch,'randn',unexpected)
    strategy = ConditionalOLCO(replace(cfg,n=4,hidden=5,layers=1,embedding_dim=3,ppo_epochs=2),2,'cpu')
    assert not strategy.policy.latent_parameters()
    strategy.updateDistribution(strategy.sample_solutions(4),torch.ones(4))
    result = strategy.updateDistribution(strategy.sample_solutions(4),torch.zeros(4))
    assert result['transfer_valid_anchors']==4


def test_teacher_zscore_uses_full_elite_view_and_keeps_raw_margin():
    cfg = config(transfer_teacher_normalization='elite-zscore',replay_temperature=1.,
                 transfer_samples=0,transfer_delta=1.)
    panel = prepare(cfg)
    scores = torch.tensor([2.,4.,6.],dtype=torch.double)
    normalized = (scores-scores.mean())/scores.std(unbiased=False)
    expected = normalized.expand_as(panel.weights).masked_fill(~panel.eligible,-torch.inf).softmax(-1)
    torch.testing.assert_close(panel.weights,expected)
    assert panel.anchor_rows.tolist()==[0,1,3] and panel.weights[0].tolist()==[0.,0.,1.]
    transformed = tuple(dict(solution=x,fitness=10+3*f) for x,f in zip(X[1:],[2.,4.,6.],strict=True))
    other = ConditionalTransferContext.prepare(X,10+3*FITNESS,transformed,replace(cfg,transfer_delta=3.),
                                               torch.Generator().manual_seed(7))
    torch.testing.assert_close(other.weights,panel.weights)
    tied = tuple(dict(solution=x,fitness=2.) for x in X[1:])
    equal = ConditionalTransferContext.prepare(X,torch.zeros(4),tied,cfg,torch.Generator().manual_seed(7))
    torch.testing.assert_close(equal.weights,torch.full_like(equal.weights,1/3))


def test_density_prior_uses_nonelite_history_and_preserves_raw_eligibility():
    cfg = config(transfer_samples=0,transfer_density_lambda=.5,transfer_density_bandwidth=4.,transfer_delta=1.)
    archive = torch.tensor([[0,0,0,0],[1,1,1,1],[0,0,0,1],[0,0,1,0]])
    elites = [dict(solution=x,fitness=fitness) for x,fitness in zip(archive[:2],[5.,6.],strict=True)]
    rewards = torch.tensor([3.,4.,5.,8.])
    diagnostics = {}
    panel = ConditionalTransferContext.prepare(X,rewards,elites,cfg,torch.Generator().manual_seed(7),
                                                archive_solutions=archive,prior_diagnostics=diagnostics)
    density = torch.tensor([1+math.exp(-1)+2*math.exp(-.25),1+math.exp(-1)+2*math.exp(-.75)],dtype=torch.double)
    expected = torch.tensor([0.,.5],dtype=torch.double).exp()/density.sqrt()
    expected /= expected.sum()
    assert panel.anchor_rows.tolist()==[0,1]
    torch.testing.assert_close(panel.weights[0],expected)
    assert panel.weights[1].tolist()==[0.,1.]
    assert diagnostics['transfer_prior_ess']==pytest.approx(1/expected.square().sum().item())
    baseline = ConditionalTransferContext.prepare(X,rewards,elites,replace(cfg,transfer_density_lambda=0.),
                                                    torch.Generator().manual_seed(7))
    assert panel.weights[0,1]>baseline.weights[0,1]


def test_teacher_rank_uses_full_elite_view_and_averages_ties():
    cfg = config(transfer_teacher_normalization='rank',replay_temperature=.5,
                 transfer_samples=0,transfer_delta=1.)
    elites = tuple(dict(solution=x,fitness=f) for x,f in zip(X,[9.,2.,9.,5.],strict=True))
    rng = torch.Generator().manual_seed(7)
    prior_metrics = {}
    panel = ConditionalTransferContext.prepare(X,FITNESS,elites,cfg,rng,prior_diagnostics=prior_metrics)
    scores = torch.tensor([2/3,-1.,2/3,-1/3],dtype=torch.double)
    mask = torch.tensor([[True,False,True,True], [True,False,True,True],
                         [True,False,True,False], [True,True,True,True]])
    prior = torch.softmax(scores/.5,dim=0)
    expected = prior*mask
    expected = expected/expected.sum(-1,keepdim=True)
    assert torch.equal(panel.eligible,mask)
    torch.testing.assert_close(panel.weights,expected)
    assert torch.count_nonzero(panel.weights[~mask])==0
    assert prior_metrics['transfer_prior_ess']==pytest.approx(prior.square().sum().reciprocal().item())
    assert panel.metrics['transfer_teacher_ess']==pytest.approx(expected.square().sum(-1).reciprocal().mean().item())
    singleton = ConditionalTransferContext.prepare(X,FITNESS,elites[:1],cfg,rng,prior_diagnostics=prior_metrics)
    torch.testing.assert_close(singleton.weights,torch.ones_like(singleton.weights))
    assert prior_metrics['transfer_prior_ess']==1.
    tied = [{**entry,'fitness':9.} for entry in elites]
    equal = ConditionalTransferContext.prepare(X,FITNESS,tied,cfg,rng,prior_diagnostics=prior_metrics)
    torch.testing.assert_close(equal.weights,torch.full_like(equal.weights,.25))
    assert prior_metrics['transfer_prior_ess']==4.


@pytest.mark.parametrize('samples', [0,2])
def test_conditional_only_trains_with_eligible_teacher(monkeypatch,samples):
    import conditional_transfer.trainer

    def unexpected(*args,**kwargs):
        pytest.fail('Conditional-only update computed fresh PPO or gradient calibration')

    monkeypatch.setattr(conditional_transfer.trainer,'per_bit_surrogate_loss',unexpected)
    monkeypatch.setattr(ConditionalTransferContext,'balance',unexpected)
    cfg = config(fresh_ppo_coef=0.,transfer_weight='fixed',replay_coef=1.,
                 transfer_samples=samples,batch_size=4)
    strategy = ConditionalOLCO(cfg,2,'cpu')
    first = strategy.updateDistribution(strategy.sample_solutions(),torch.arange(7.,11.))
    assert first['generator_updates']==0 and first['transfer_balance_status']=='empty_archive'
    assert first['transfer_prior_ess'] is None and first['transfer_teacher_ess'] is None
    assert not strategy.optimizer.state
    second = strategy.updateDistribution(strategy.sample_solutions(),torch.zeros(4))
    assert second['generator_updates']==cfg.ppo_epochs and second['transfer_valid_anchors']==4
    assert second['transfer_effective_coef']==1. and second['transfer_balance_status']=='fixed'
    assert second['policy_loss']==second['transfer_nll_after']==second['transfer_loss_weighted']
    assert second['fresh_policy_loss'] is None and 'ppo_actor_loss' not in second
    assert strategy.optimizer.state
    third = strategy.updateDistribution(strategy.sample_solutions(),torch.full((4,),20.))
    assert third['generator_updates']==cfg.ppo_epochs and third['transfer_balance_status']=='no_eligible_anchors'
    assert third['policy_loss']==0.
    assert third['transfer_prior_ess']>=1. and third['transfer_teacher_ess'] is None


def test_weights_eligibility_ties_and_empty_teacher():
    cfg = config(transfer_samples=0,transfer_delta=1.)
    teacher = prepare(cfg)
    one,two = math.exp(1),math.exp(2)
    expected = torch.tensor([[0,0,1],[0,1/(1+one),one/(1+one)],
                             [1/(1+one+two),one/(1+one+two),two/(1+one+two)]],dtype=torch.double)
    assert teacher.anchor_rows.tolist()==[0,1,3]
    torch.testing.assert_close(teacher.weights,expected)
    torch.testing.assert_close(teacher.weights.sum(-1),torch.ones(3,dtype=torch.double))
    assert prepare(cfg,torch.full((4,),5.)) is None  # A 6 ties the required improvement threshold.
    assert ConditionalTransferContext.prepare(X,FITNESS,[],cfg,torch.Generator()) is None
    assert run_directory_name(cfg)!=run_directory_name(replace(cfg,transfer_samples=2))


@pytest.mark.parametrize('samples', [0,3])
def test_exact_and_sampled_nll_gradients_with_anchor_latents(samples):
    cfg = config(transfer_samples=samples,transfer_delta=1.)
    policy = ConditionalOLCO(cfg,2,'cpu').policy
    teacher = prepare(cfg)
    latents = torch.arange(8.).reshape(4,2)/10
    teacher.refresh_context(latents)
    before = teacher.columns.clone()
    teacher.refresh_context(latents+1)
    torch.testing.assert_close(teacher.anchor_latents,(latents+1)[[0,1,3]])
    assert torch.equal(before,teacher.columns)
    if samples:
        joint = [policy.log_prob(teacher.solutions[cols],teacher.anchor_latents[i:i+1].expand(samples,-1))
                 for i,cols in enumerate(teacher.columns)]
        expected = -torch.stack(joint).mean()/cfg.n
    else:
        joint = torch.stack([policy.log_prob(teacher.solutions,z[None,:].expand(len(teacher.solutions),-1))
                             for z in teacher.anchor_latents])
        expected = -(teacher.weights*joint).sum(1).mean()/cfg.n
    actual = teacher.loss(policy)
    torch.testing.assert_close(actual,expected)
    for a,b in zip(torch.autograd.grad(actual,tuple(policy.parameters())),
                   torch.autograd.grad(expected,tuple(policy.parameters())),strict=True):
        torch.testing.assert_close(a,b)
    stats = teacher.diagnostics(policy,policy)
    assert stats['transfer_nll_before']==stats['transfer_nll_after']==actual.item()
    assert stats['transfer_teacher_samples']==(3*samples if samples else 6)


def test_loss_detaches_exact_weights_and_accepts_empty_panel():
    probs = torch.tensor([[-2.,-4.]],requires_grad=True)
    weights = torch.tensor([[.2,.8]],requires_grad=True)
    loss = conditional_transfer_loss(probs,dimension=2,weights=weights)
    loss.backward()
    torch.testing.assert_close(probs.grad,torch.tensor([[-.1,-.4]]))
    assert weights.grad is None
    assert conditional_transfer_loss(probs[:0],dimension=2).item()==0


def test_gradient_calibration_limits_and_no_gradient_or_adam_mutation():
    p = torch.nn.Parameter(torch.tensor([1.,2.]))
    unused = torch.nn.Parameter(torch.tensor(1.))
    opt = torch.optim.Adam([p,unused])
    p.grad = torch.ones_like(p)
    actor = (p*torch.tensor([3.,4.])).sum()
    transfer = (p*torch.tensor([4.,-3.])).sum()
    for cap,expected in ((1.,.25),(.1,.1)):
        result = calibrate_transfer(actor,transfer,[p,unused],cap,.25)
        assert result['transfer_actor_grad_norm']==result['transfer_grad_norm']==5.
        assert result['transfer_grad_cosine']==0.
        assert result['transfer_effective_coef']==pytest.approx(expected)
        assert result['transfer_initial_weighted_grad_ratio']==pytest.approx(expected)
        assert result['transfer_balance_status']==('capped' if cap==.1 else 'balanced')
    torch.testing.assert_close(p.grad,torch.ones_like(p))
    assert unused.grad is None and not opt.state
    assert calibrate_transfer(actor*0,transfer,[p],1.,.25)['transfer_balance_status']=='zero_actor_grad'
    assert calibrate_transfer(actor,transfer*0,[p],1.,.25)['transfer_balance_status']=='zero_transfer_grad'
    with pytest.raises(FloatingPointError):
        calibrate_transfer(actor*torch.inf,transfer,[p],1.,.25)


def test_actor_tensor_excludes_kl_and_entropy_and_keeps_clipping():
    old = torch.log(torch.tensor([[[.5,.5]],[[.5,.5]]]))
    current = torch.tensor([[[.1,.9]],[[.2,.8]]]).log().requires_grad_()
    common = dict(clipping=True,clip_epsilon=.2,
                  return_actor=True)
    args = (current,old,torch.ones((2,1),dtype=torch.long),torch.tensor([1.,-1.]))
    loss,info,actor = per_bit_surrogate_loss(*args,kl_coef=1.,entropy_coef=.1,**common)
    _,_,unregularized = per_bit_surrogate_loss(*args,kl_coef=0.,entropy_coef=0.,**common)
    assert info['ppo_clip_fraction'].item()==1 and not info['ppo_actor_loss'].requires_grad
    torch.testing.assert_close(actor,unregularized)
    assert actor.requires_grad and loss.item()!=actor.item()
    torch.testing.assert_close(torch.autograd.grad(actor,current)[0],
                               torch.autograd.grad(unregularized,current)[0])


@pytest.mark.parametrize('mode', ['grad','fixed'])
def test_refresh_uses_same_teacher_panel_and_only_initial_calibration(monkeypatch,mode):
    cfg = config(transfer_weight=mode,batch_size=4)
    strategy = ConditionalOLCO(cfg,2,'cpu')
    strategy.replay_buffer.add(X,FITNESS+10,torch.zeros(4,2),0)
    fresh = strategy.sample_solutions()
    calls = []
    refreshes = []
    score_calls = []
    original_balance = ConditionalTransferContext.balance
    original_refresh = ConditionalTransferContext.refresh_context
    original_loss = ConditionalTransferContext.loss

    def record_refresh(self,latents):
        refreshes.append(latents.clone())
        original_refresh(self,latents)

    def record_balance(self,actor,transfer,policy):
        calls.append(self.anchor_latents.clone())
        original_balance(self,actor,transfer,policy)

    def record_loss(self,policy):
        score_calls.append((self.columns.clone(),self.anchor_latents.clone()))
        return original_loss(self,policy)

    monkeypatch.setattr(ConditionalTransferContext,'refresh_context',record_refresh)
    monkeypatch.setattr(ConditionalTransferContext,'balance',record_balance)
    monkeypatch.setattr(ConditionalTransferContext,'loss',record_loss)
    result = strategy.updateDistribution(fresh,FITNESS)
    assert result['generator_updates']==3
    assert len(calls)==int(mode=='grad') and len(refreshes)==1
    if calls:
        torch.testing.assert_close(calls[0],refreshes[0])
    assert len(score_calls)==3  # Only update calls; diagnostics use the frozen scores.
    for cols,_ in score_calls:
        assert torch.equal(cols,score_calls[0][0])
    for index,(_,latents) in enumerate(score_calls):
        torch.testing.assert_close(latents,refreshes[0])
    assert result['policy_loss']==pytest.approx(result['fresh_policy_loss']+result['transfer_loss_weighted'])
    assert result['replay_loss_weighted']==result['transfer_loss_weighted']
    if mode=='fixed':
        assert result['transfer_effective_coef']==cfg.replay_coef
    assert result['transfer_fitness_gap_mean']>0


def test_zero_replay_matches_rollout_updates_and_rng(monkeypatch):
    cfg = config(replay_coef=0)
    base = replace(cfg,transfer_loss='relative').validate()

    def unexpected(*args,**kwargs):
        pytest.fail('Zero replay prepared a transfer controller')

    monkeypatch.setattr(ConditionalTransferContext,'prepare',unexpected)

    def execute(settings):
        torch.manual_seed(4)
        strategy = ConditionalOLCO(settings,2,'cpu')
        assert strategy.replay_buffer is None
        rollout = strategy.sample_solutions(4)
        result = strategy.updateDistribution(rollout,FITNESS)
        return rollout,result,strategy.policy.state_dict(),torch.random.get_rng_state()

    x,info,params,rng = execute(cfg)
    other,ref,ref_params,ref_rng = execute(base)
    assert torch.equal(x,other) and torch.equal(rng,ref_rng)
    assert info['policy_loss']==ref['policy_loss'] and info['transfer_balance_status']=='disabled'
    for key in params:
        assert torch.equal(params[key],ref_params[key])


def test_transfer_smoke_fe_checkpoint_and_log_mirror(tmp_path,capsys):
    out = tmp_path/'conditional-transfer'
    cfg = config(out=str(out),replay_temperature=.5,transfer_teacher_normalization='rank')
    result = train(cfg)
    text_log = (out/'metrics.txt').read_text()
    assert text_log==capsys.readouterr().out
    with (out/'metrics.csv').open(newline='',encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row['fe']) for row in rows]==[10,20,30]
    assert result['objective_evaluations']==30 and result['generator_updates']==9
    assert result['surrogate_clipping']=='on'
    _,payload = load_checkpoint(out/'checkpoint.pt')
    assert payload['replay_buffer']['selection']==payload['resolved_config'].replay_selection=='top'
    assert rows[0]['transfer_balance_status']=='empty_archive'
    assert rows[0]['transfer_prior_ess']=='' and float(rows[1]['transfer_prior_ess'])>=1.
    assert any(int(row['transfer_valid_anchors']) for row in rows[1:])
    assert result['teacher_prior']=='empirical-softmax-elite-view'
    assert (payload['resolved_config'].transfer_teacher_normalization,
            payload['resolved_config'].replay_temperature)==('rank',.5)
    config_line = text_log.splitlines()[0]
    for field in ('replay_selection=top','replay_pool_size=512','replay_capacity=128',
                  'transfer_teacher_normalization=rank','replay_temperature=0.5'):
        assert field in config_line
    assert 'transfer_prior_ess=None' in text_log.splitlines()[1]
    saved = torch.load(out/'checkpoint.pt',weights_only=False)
    saved.pop('transfer_teacher')
    saved['config'].pop('transfer_teacher')
    saved['posterior_population'] = saved.pop('population')
    saved['config'].update(objective='continuous-posterior-ppo-replay',policy_arch='continuous-ar',
                           replay_variant='conditional-transfer',cross_training='none',
                           fresh_latent='auto',posterior_mh_steps=4,latent_candidates=40,
                           ratio_reference='training',kl_reference='generation',replay_batch_size=10)
    saved['config'].pop('replay_selection')
    saved['replay_buffer'].pop('selection')
    saved['config'].update(transfer_teacher_normalization='elite-zscore',replay_temperature=1.)
    historical = out/'historical-checkpoint.pt'
    torch.save(saved,historical)
    _,historical_payload = load_checkpoint(historical)
    resolved = historical_payload['resolved_config']
    assert resolved.transfer_teacher=='empirical'
    assert historical_payload['population']==payload['population']==3
    assert (resolved.replay_selection,resolved.transfer_teacher_normalization,resolved.replay_temperature)==('diverse','elite-zscore',1.)
    saved['config'].pop('transfer_teacher_normalization')
    saved['config']['replay_temperature'] = 200.
    torch.save(saved,historical)
    _,historical_payload = load_checkpoint(historical)
    resolved = historical_payload['resolved_config']
    assert (resolved.replay_selection,resolved.transfer_teacher_normalization,resolved.replay_temperature)==('diverse','raw',200.)
    saved['config'].pop('replay_temperature')
    torch.save(saved,historical)
    _,historical_payload = load_checkpoint(historical)
    assert historical_payload['resolved_config'].replay_temperature==1.
    saved['config']['replay_selection'] = 'top'
    torch.save(saved,historical)
    with pytest.raises(ValueError,match='candidate pool does not match'):
        load_checkpoint(historical)
