"""sequential-ct-nll with cross-latent PPO and a separate NLL latent choice."""
import csv
import json
import math
from types import SimpleNamespace

import pytest
import torch

from conditional_transfer.strategy import ConditionalOLCO
from conditional_transfer.trainer import train_replay
from environment.runner import train
from main_olco import Config, parser
from utils.olco_utils import make_policy, policy_metadata


def sequential(**overrides):
    settings = dict(algorithm='sequential-ct-nll',n=5,epistasis=1,hidden=5,latent_dim=3,teacher_candidates=32,
                    classifier_margin_schedule='fixed',teacher_audit=False,device='cpu',cross_training='prior',
                    latent_refresh_every=2)
    settings.update(overrides)
    return Config(**settings).validate()


def test_config_accepts_cross_latent_sequential_and_keeps_old_tags():
    for mode in ('anchor','panel','training','fresh'):
        settings = sequential(sequential_latent=mode).to_dict()
        assert (settings['cross_training'],settings['sequential_latent'],settings['latent_refresh_every'])==('prior',mode,2)
    # Without cross-training, refresh only matters for fresh NLL latents.
    assert 'latent_refresh_every' not in sequential(cross_training='none').to_dict()
    assert sequential(cross_training='none',sequential_latent='fresh').to_dict()['latent_refresh_every']==2
    old = Config(algorithm='sequential-ct-nll',latent_dim=3).validate().to_dict()
    assert old['cross_training']=='none' and 'latent_refresh_every' not in old and old['sequential_latent']=='anchor'
    args = parser().parse_args(['--cross-training','prior','--sequential-latent','fresh'])
    assert (args.cross_training,args.sequential_latent)==('prior','fresh')


@pytest.mark.parametrize('overrides',[
    dict(sequential_latent='training',cross_training='none'),
    dict(latent_dim=0),
    dict(algorithm='classifier-ct-nll'),
    dict(algorithm='teacher-nll')])
def test_invalid_settings_are_rejected(overrides):
    with pytest.raises(ValueError):
        sequential(**overrides)


def test_train_replay_reports_its_final_training_latents():
    config = sequential(ppo_epochs=3)
    policy = make_policy(config,2,'cpu')
    latent = torch.randn(4,3,generator=torch.Generator().manual_seed(0))
    X = policy.sample(latent)
    with torch.no_grad():
        old = policy.action_logits(X,latent).log_softmax(-1)
    out = []
    train_replay(policy,torch.optim.Adam(policy.parameters()),X,torch.arange(4.),latent,old,config,warmup=True,
                 latent_rng=torch.Generator().manual_seed(7),latent_out=out)
    rng = torch.Generator().manual_seed(7)
    expected = [torch.randn(4,3,generator=rng) for _ in range(2)][-1]  # refreshed at epochs 0 and 2
    torch.testing.assert_close(out[0],expected)
    plain = []
    train_replay(policy,torch.optim.Adam(policy.parameters()),X,torch.arange(4.),latent,old,
                 sequential(cross_training='none',ppo_epochs=1),warmup=True,latent_out=plain)
    assert torch.equal(plain[0],latent)


def test_endpoint_latents_for_training_and_fresh_modes():
    generation = torch.arange(12.).reshape(4,3)
    training = -generation
    panel = SimpleNamespace(anchor_indices=torch.tensor([1,3]),latents=torch.zeros(10,3))
    indices = torch.tensor([[0,2,5],[9,9,1]])
    strategy = ConditionalOLCO(sequential(sequential_latent='training'),2,'cpu')
    latents = strategy._sequential_endpoint_latents(panel,generation,training)(indices)
    assert torch.equal(latents,training[[1,1,1,3,3,3]])
    strategy = ConditionalOLCO(sequential(sequential_latent='fresh'),2,'cpu')
    fresh = strategy._sequential_endpoint_latents(panel,generation,training)
    steps = [fresh(indices) for _ in range(3)]
    rng = strategy.rng(59)
    first,second = torch.randn(2,3,generator=rng),torch.randn(2,3,generator=rng)
    # One latent per anchor, shared by its endpoints, redrawn every latent-refresh-every (2) steps.
    assert torch.equal(steps[0],first.repeat_interleave(3,0)) and torch.equal(steps[1],steps[0])
    assert torch.equal(steps[2],second.repeat_interleave(3,0))
    assert not torch.equal(steps[0],generation[[1,1,1,3,3,3]])


def test_metadata_describes_cross_latent_sequential():
    config = sequential(sequential_latent='training')
    meta = policy_metadata(make_policy(config,2,'cpu'),config)
    assert meta['teacher_endpoint_latent']=='ppo-cross-training-anchor' and meta['training_latent']=='prior'
    config = sequential(cross_training='none',sequential_latent='fresh')
    meta = policy_metadata(make_policy(config,2,'cpu'),config)
    assert meta['teacher_endpoint_latent']=='fresh-gaussian-per-anchor-refreshed' and 'training_latent' not in meta


@pytest.mark.parametrize('mode',['anchor','training','fresh'])
def test_cross_latent_runs_refresh_ppo_latents_and_feed_the_nll_phase(tmp_path,monkeypatch,mode):
    seen = []
    original = ConditionalOLCO._sequential_endpoint_latents

    def spy(self, panel, latent, training=None):
        seen.append(training)
        return original(self,panel,latent,training)
    monkeypatch.setattr(ConditionalOLCO,'_sequential_endpoint_latents',spy)
    config = sequential(sequential_latent=mode,budget=24,batch_size=4,ppo_epochs=4,sequential_nll_epochs=2,
        sequential_kl_samples=3,classifier_steps=2,classifier_warmup_fe=4,classifier_batch_size=6,
        teacher_candidates=64,classifier_margin_schedule='warmup-range',out=str(tmp_path/mode))
    result = train(config)
    assert result['fe']==24
    with (tmp_path/mode/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    # PPO refreshes its training latents at epochs 0 and 2 in every round.
    assert all(row['latent_refreshes']=='2' and float(row['training_latent_l2'])>0 for row in rows)
    active = [row for row in rows if row['teacher_status']=='active']
    assert active and all(math.isfinite(float(row['transfer_nll_after'])) for row in active)
    assert seen and all(training is not None and training.shape==(4,3) for training in seen)
    saved = json.loads((tmp_path/mode/'config.json').read_text())
    assert saved['training_latent']=='prior' and saved['sequential_latent']==mode


def test_without_cross_training_ppo_keeps_generation_latents(tmp_path):
    config = sequential(cross_training='none',budget=12,batch_size=4,ppo_epochs=2,sequential_nll_epochs=2,
        sequential_kl_samples=3,classifier_steps=2,classifier_warmup_fe=4,classifier_batch_size=6,
        out=str(tmp_path/'plain'))
    train(config)
    with (tmp_path/'plain'/'metrics.csv').open() as stream:
        assert all(row['latent_refreshes']=='' for row in csv.DictReader(stream))
