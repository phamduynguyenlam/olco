"""Optional archive deduplication of evaluated solutions (--dedup-evaluations archive)."""
import csv
import json
from dataclasses import replace

import pytest
import torch

from conditional_transfer.acquisition import AcquisitionOLCO
from conditional_transfer.classifier import solution_keys
from conditional_transfer.improvement_teacher import SampledTeacherContext
from conditional_transfer.strategy import ConditionalOLCO
from environment.runner import train
from main_olco import Config, parser
from utils.checkpoints import load_checkpoint

ALGORITHMS = ('replay-ct-nll','teacher-nll','classifier-ct-nll','sequential-ct-nll','acquisition-ppo','acquisition-nll')


def small(algorithm, **overrides):
    settings = dict(algorithm=algorithm,n=6,epistasis=1,hidden=5,teacher_candidates=16,classifier_warmup_fe=8,
                    classifier_steps=2,classifier_batch_size=6,ppo_epochs=2,batch_size=8,budget=40,device='cpu',
                    dedup_evaluations='archive')
    settings.update(overrides)
    return Config(**settings).validate()


def fitness(X):
    return (X.double()*torch.arange(1,X.shape[1]+1,dtype=torch.double)).sum(1)


@pytest.mark.parametrize('algorithm',ALGORITHMS)
def test_flag_is_off_by_default_and_hidden_from_existing_configs(algorithm):
    config = Config(algorithm=algorithm).validate()
    assert config.dedup_evaluations=='off'
    assert not {'dedup_evaluations','dedup_block_size','dedup_max_blocks'}&config.to_dict().keys()
    settings = small(algorithm).to_dict()
    assert (settings['dedup_evaluations'],settings['dedup_block_size'],settings['dedup_max_blocks'])==('archive',128,4)
    assert parser().parse_args(['--dedup-evaluations','archive']).dedup_evaluations=='archive'


@pytest.mark.parametrize('overrides',[dict(dedup_evaluations='batch'),dict(dedup_block_size=0),
                                      dict(dedup_max_blocks=-1)])
def test_invalid_settings_are_rejected(overrides):
    with pytest.raises(ValueError):
        Config(**overrides).validate()


@pytest.mark.parametrize('algorithm',ALGORITHMS)
def test_every_evaluation_is_a_new_solution(tmp_path,algorithm):
    # n=6 has 64 solutions, so 40 FE leave few novel solutions near the end.
    result = train(small(algorithm,out=str(tmp_path/algorithm)))
    assert result['fe']==40 and result['unique_solutions']==40 and result['duplicates']==0
    with (tmp_path/algorithm/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row['dedup_archive_size']) for row in rows]==[0,8,16,24,32]
    assert all(row['dedup_remaining']=='0' for row in rows)
    assert json.loads((tmp_path/algorithm/'config.json').read_text())['evaluation_dedup'].endswith('archive-and-batch')
    _,payload = load_checkpoint(tmp_path/algorithm/'checkpoint.pt')
    assert len(payload['dedup_evaluated_keys'])==40


def test_off_does_not_track_an_archive():
    strategy = ConditionalOLCO(small('replay-ct-nll',dedup_evaluations='off'),2,'cpu')
    X = strategy.sample_solutions()
    update = strategy.updateDistribution(X,fitness(X))
    assert strategy.evaluated is None and 'dedup_extra_draws' not in update
    assert 'dedup_evaluated_keys' not in strategy.checkpoint_state()


def test_rows_stay_duplicated_when_the_block_budget_is_exhausted():
    strategy = ConditionalOLCO(small('replay-ct-nll',dedup_max_blocks=0),2,'cpu')
    strategy.evaluated.update(dict.fromkeys(solution_keys(torch.tensor([[0]*6]))))
    X = torch.zeros(3,6,dtype=torch.long)
    duplicates,taken = strategy._duplicate_rows(X)
    assert duplicates==[0,1,2] and not taken
    strategy._fill_novel(strategy.policy,X,torch.empty(3,0),duplicates,taken)
    assert strategy._dedup_info['dedup_remaining']==3 and strategy._dedup_info['dedup_extra_draws']==0


def test_replacements_are_novel_behavior_draws():
    strategy = ConditionalOLCO(small('replay-ct-nll'),2,'cpu')
    archived = torch.tensor([[0,0,0,0,0,0],[1,1,1,1,1,1]])
    strategy.evaluated.update(dict.fromkeys(solution_keys(archived),0.))
    X = torch.tensor([[0,0,0,0,0,0],[1,0,1,0,1,0],[1,0,1,0,1,0],[1,1,1,1,1,1]])
    duplicates,taken = strategy._duplicate_rows(X)
    assert duplicates==[0,2,3]
    strategy._fill_novel(strategy.policy,X,torch.empty(4,0),duplicates,taken)
    keys = solution_keys(X)
    assert len(set(keys))==4 and not set(keys)&strategy.evaluated.keys()
    assert torch.equal(X[1],torch.tensor([1,0,1,0,1,0]))
    assert strategy._dedup_info['dedup_replaced']==3


def test_acquisition_masks_evaluated_and_already_picked_candidates(monkeypatch):
    strategy = AcquisitionOLCO(small('acquisition-ppo',teacher_candidates=32),2,'cpu')
    X = strategy.sample_solutions()
    strategy.updateDistribution(X,fitness(X))
    favourite = 3
    captured = {}
    original = SampledTeacherContext.prepare.__func__

    def prepare(cls, *args, **kwargs):
        panel = original(cls,*args,**kwargs)
        # The teacher puts almost all mass on one candidate for every anchor.
        weights = torch.full_like(panel.weights,1e-6)
        weights[:,favourite] = 1.
        captured['panel'] = panel = cls(panel.pool,weights/weights.sum(1,keepdim=True),panel.novel,panel.metrics,
                                        panel.anchor_indices,panel.scores,panel.latents)
        return panel
    monkeypatch.setattr(SampledTeacherContext,'prepare',classmethod(prepare))
    X = strategy.sample_solutions()
    panel,acquired = captured['panel'],strategy._acquisition
    keys = solution_keys(X)
    assert len(set(keys))==len(keys) and not set(keys)&strategy.evaluated.keys()
    favourite_key = solution_keys(panel.pool[favourite:favourite+1])[0]
    if favourite_key in strategy.evaluated:
        assert favourite not in acquired['source'].tolist()
    else:
        assert acquired['source'][0]==favourite and keys.count(favourite_key)==1
    update = strategy.updateDistribution(X,fitness(X))
    assert update['acquisition_selected_novel_fraction']==1 and update['acquisition_selected_unique']==8


def test_resume_restores_the_archive(tmp_path,monkeypatch):
    import environment.continuous_runner as runner
    cfg = small('sequential-ct-nll',budget=32,save_every=2,out=str(tmp_path/'reference'))
    reference = train(cfg)
    save = runner.save_checkpoint

    def interrupt(path, payload):
        save(path,payload)
        if payload['step']==2:
            raise InterruptedError('test interruption after checkpoint')
    with monkeypatch.context() as patch:
        patch.setattr(runner,'save_checkpoint',interrupt)
        with pytest.raises(InterruptedError):
            train(replace(cfg,out=str(tmp_path/'interrupted')))
    _,payload = load_checkpoint(tmp_path/'interrupted'/'checkpoint.pt')
    assert len(payload['dedup_evaluated_keys'])==16
    resumed = train(replace(cfg,out=str(tmp_path/'resumed')),payload)
    assert resumed['best_solution']==reference['best_solution'] and resumed['unique_solutions']==32
    payload.pop('dedup_evaluated_keys')
    with pytest.raises(ValueError,match='deduplication archive'):
        train(replace(cfg,out=str(tmp_path/'broken')),payload)


# reuse mode ---------------------------------------------------------------------

@pytest.mark.parametrize('algorithm',ALGORITHMS)
def test_reuse_evaluates_only_new_solutions_and_trains_on_archived_proposals(tmp_path,monkeypatch,algorithm):
    sizes = []
    for name in ('_replay_update','_teacher_update','_sequential_update'):
        original = getattr(ConditionalOLCO,name)

        def spy(self, X, rewards, latent, old, _original=original):
            sizes.append((len(X),len(rewards),len(latent),len(old)))
            return _original(self,X,rewards,latent,old)
        monkeypatch.setattr(ConditionalOLCO,name,spy)
    train_spy = AcquisitionOLCO._train

    def acquisition_spy(self, X, rewards, latent, old):
        sizes.append((len(X),len(rewards),len(latent),len(old)))
        return train_spy(self,X,rewards,latent,old)
    monkeypatch.setattr(AcquisitionOLCO,'_train',acquisition_spy)
    result = train(small(algorithm,dedup_evaluations='reuse',acquisition_warmup_update='train'
                         if algorithm.startswith('acquisition') else 'skip',out=str(tmp_path/algorithm)))
    assert result['fe']==40 and result['unique_solutions']==40
    with (tmp_path/algorithm/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    reused = [int(row['dedup_reused']) for row in rows]
    assert sum(reused)>0
    # Each update sees the 8 evaluated rows plus that round's reused archive proposals.
    assert [size[0] for size in sizes]==[8+count for count in reused]
    assert all(len(set(size))==1 for size in sizes)
    _,payload = load_checkpoint(tmp_path/algorithm/'checkpoint.pt')
    assert len(payload['dedup_evaluated_fitness'])==len(payload['dedup_evaluated_keys'])==40
    assert json.loads((tmp_path/algorithm/'config.json').read_text())['dedup_reuse'].startswith('archived-proposals')


def test_reuse_appends_archived_proposals_with_stored_fitness(monkeypatch):
    strategy = ConditionalOLCO(small('replay-ct-nll',dedup_evaluations='reuse'),2,'cpu')
    archived = torch.tensor([[0,0,0,0,0,0],[1,1,1,1,1,1]])
    strategy.evaluated.update(zip(solution_keys(archived),(3.,5.)))
    proposal = torch.tensor([[0,0,0,0,0,0],[1,0,1,0,1,0],[1,0,1,0,1,0],[1,1,1,1,1,1],[0,0,0,0,0,0]])
    monkeypatch.setattr(type(strategy.policy),'sample',lambda self,latent,**kw: proposal.clone()
                        if len(latent)==5 else torch.randint(2,(len(latent),6),generator=kw.get('generator')))
    X = strategy.sample_solutions(5)
    assert strategy._dedup_info['dedup_reused']==3
    reuse = strategy._reuse
    assert torch.equal(reuse['X'],archived[[0,1,0]]) and reuse['fitness']==[3.,5.,3.]
    rewards = fitness(X)
    _,latent,old = strategy._rollout
    Xt,rt,_,ot = strategy._with_reused(X,rewards,latent,old)
    assert len(Xt)==len(rt)==len(ot)==8 and rt[5:].tolist()==[3.,5.,3.]
    assert strategy._dedup_info['dedup_reused_reward_mean']==pytest.approx(11/3)


def test_archive_mode_does_not_reuse():
    strategy = ConditionalOLCO(small('replay-ct-nll'),2,'cpu')
    for _ in range(3):
        X = strategy.sample_solutions()
        update = strategy.updateDistribution(X,fitness(X))
    assert 'dedup_reused' not in update and strategy._reuse is None
    assert 'dedup_evaluated_fitness' not in strategy.checkpoint_state()


def test_reuse_resume_restores_fitness(tmp_path,monkeypatch):
    import environment.continuous_runner as runner
    cfg = small('sequential-ct-nll',dedup_evaluations='reuse',budget=32,save_every=2,out=str(tmp_path/'reference'))
    reference = train(cfg)
    save = runner.save_checkpoint

    def interrupt(path, payload):
        save(path,payload)
        if payload['step']==2:
            raise InterruptedError('test interruption after checkpoint')
    with monkeypatch.context() as patch:
        patch.setattr(runner,'save_checkpoint',interrupt)
        with pytest.raises(InterruptedError):
            train(replace(cfg,out=str(tmp_path/'interrupted')))
    _,payload = load_checkpoint(tmp_path/'interrupted'/'checkpoint.pt')
    resumed = train(replace(cfg,out=str(tmp_path/'resumed')),payload)
    assert resumed['best_solution']==reference['best_solution'] and resumed['unique_solutions']==32
    payload.pop('dedup_evaluated_fitness')
    with pytest.raises(ValueError,match='archive fitness'):
        train(replace(cfg,out=str(tmp_path/'broken')),payload)

@pytest.mark.parametrize('mode',['archive','reuse'])
@pytest.mark.parametrize('algorithm,extra',[('sequential-ct-nll',dict(cross_training='prior',sequential_latent='training')),
                                            ('replay-ct-nll',dict(cross_training='prior'))])
def test_dedup_with_latent_policies(tmp_path,mode,algorithm,extra):
    result = train(small(algorithm,dedup_evaluations=mode,latent_dim=3,latent_refresh_every=2,
                         out=str(tmp_path/algorithm),**extra))
    assert result['fe']==40 and result['unique_solutions']==40