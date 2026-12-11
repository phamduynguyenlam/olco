"""Uniform acquisition must never draw policy samples, including dedup refills."""
import pytest
import torch

from conditional_transfer.acquisition import AcquisitionOLCO
from environment.runner import train
from main_olco import Config,parser
from utils.olco_utils import policy_metadata


@pytest.mark.parametrize('algorithm',['acquisition-ppo','acquisition-nll'])
def test_uniform_sampling_and_rank_updates(algorithm,monkeypatch):
    cfg=Config(algorithm=algorithm,n=6,epistasis=1,hidden=5,layers=1,
        teacher_prior='uniform',teacher_proposal='uniform',teacher_candidates=32,
        classifier_warmup_fe=0,classifier_steps=2,classifier_batch_size=8,
        dedup_evaluations='archive',ppo_epochs=2,device='cpu').validate()
    s=AcquisitionOLCO(cfg,2,'cpu')
    def unexpected(*args,**kwargs):
        raise AssertionError('Uniform acquisition drew a policy sample')
    monkeypatch.setattr(type(s.policy),'sample',unexpected)
    for _ in range(2):
        x=s.sample_solutions(4)
        anchors=s._acquisition['anchors']
        if anchors is not None:
            assert anchors.shape==(4,6)
        s.updateDistribution(x,x.sum(-1).float())
    assert s.classifier.past_fe==8 and s.generator_updates==2
    meta=policy_metadata(s.policy,cfg)
    assert meta['teacher_target']=='uniform-times-classifier-score-transform'
    # A refill cannot silently switch back to policy draws.
    x=torch.zeros(4,6,dtype=torch.long)
    from types import SimpleNamespace
    sampler=SimpleNamespace(sample=lambda latent,generator:s._acquisition_draw(s.policy,len(latent),generator))
    s._fill_novel(sampler,x,s._empty_latent(4),list(range(4)),set())
    assert s._dedup_info['dedup_extra_draws']>0


def test_uniform_cli_budget_and_no_anchor_evaluations(tmp_path):
    args=parser().parse_args('--algorithm acquisition-ppo --teacher-prior uniform --teacher-proposal uniform'.split())
    Config(**vars(args)).validate()
    cfg=Config(algorithm='acquisition-ppo',n=6,epistasis=1,hidden=5,layers=1,
        teacher_prior='uniform',teacher_proposal='uniform',teacher_candidates=16,
        classifier_warmup_fe=4,classifier_steps=2,classifier_batch_size=8,
        ppo_epochs=2,budget=12,batch_size=4,device='cpu',out=str(tmp_path/'run')).validate()
    summary=train(cfg)
    assert summary['fe']==summary['objective_evaluations']==12
    assert summary['generator_updates']==4
