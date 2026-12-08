import pytest
import torch

from conditional_transfer import strategy as strategy_module, trainer
from conditional_transfer.improvement_teacher import SampledTeacherContext
from conditional_transfer.strategy import ConditionalOLCO
from environment.runner import train
from main_olco import Config
from utils.checkpoints import load_checkpoint
from utils.continuous_policy import ContinuousARPolicy


@pytest.mark.parametrize('sizes',[None,(2,3,2,3)])
def test_permuted_rollout_and_teacher_forcing_agree(sizes):
    policy = ContinuousARPolicy(4,latent_dim=0,hidden=5,layers=1,action_sizes=sizes,uniform_mix=.01)
    orders = torch.tensor([[3,1,0,2],[2,0,3,1],[0,1,2,3]])
    latent = torch.empty(3,0)
    X,observed = policy.sample(latent,True,order=orders,generator=torch.Generator().manual_seed(8))
    log_actions = policy.action_logits(X,latent,order=orders).log_softmax(-1)
    torch.testing.assert_close(observed,log_actions.gather(-1,X.unsqueeze(-1)).squeeze(-1))
    torch.testing.assert_close(policy.log_prob(X,latent,order=orders),observed.sum(1,dtype=torch.double))
    changed = X.clone()
    rows = torch.arange(len(X))[:,None]
    suffix = orders[:,2:]
    cardinality = torch.tensor(sizes or (2,)*4)
    changed[rows,suffix] = (changed[rows,suffix]+1)%cardinality[suffix]
    altered = policy.action_logits(changed,latent,order=orders).log_softmax(-1)
    torch.testing.assert_close(altered[rows,orders[:,:3]],log_actions[rows,orders[:,:3]])


def test_random_order_nll_resamples_training_orders_and_preserves_kl_reference(tmp_path,monkeypatch):
    config = Config(actor_objective='teacher-nll',teacher_order='random',transfer_teacher='classifier',
                    classifier_margin_schedule='fixed',
                    n=8,epistasis=1,teacher_candidates=32,teacher_actor_samples=12,transfer_samples=2,
                    classifier_hidden=6,classifier_steps=2,classifier_batch_size=8,classifier_warmup_fe=5,
                    batch_size=5,ppo_epochs=3,hidden=5,layers=1,device='cpu',budget=10,
                    out=str(tmp_path/'random')).validate()
    captured = []
    train_orders = []
    rollout_orders = []
    kl_orders = []
    sampled = []
    sampled_novel = []
    scored = []
    original_actor = strategy_module.train_improvement_teacher
    original_orders = trainer.sample_orders
    original_update = ConditionalOLCO._update_teacher_actor
    original_sample = SampledTeacherContext.sample_indices

    def record_sample(context,count,rng):
        sampled.append(rng)
        indices = original_sample(context,count,rng)
        sampled_novel.append(context.novel[indices].sum().item())
        return indices

    def record_actor(policy,optimizer,context,cfg,**kwargs):
        captured.append(context)
        original_logits = policy.action_logits
        original_joint = policy.log_prob

        def record_logits(X,latents,*,order=None):
            if X is kwargs['X']:
                kl_orders.append(order)
            return original_logits(X,latents,order=order)

        def record_joint(X,latents,*,order=None):
            scored.append((X.clone(),order.clone()))
            return original_joint(X,latents,order=order)

        with monkeypatch.context() as patch:
            patch.setattr(policy,'action_logits',record_logits)
            patch.setattr(policy,'log_prob',record_joint)
            return original_actor(policy,optimizer,context,cfg,**kwargs)

    def record_order(*args):
        orders = original_orders(*args)
        train_orders.append(orders)
        return orders

    def record_rollout(self,X,rewards,latent,old,order):
        rollout_orders.append(order)
        return original_update(self,X,rewards,latent,old,order)

    monkeypatch.setattr(strategy_module,'train_improvement_teacher',record_actor)
    monkeypatch.setattr(trainer,'sample_orders',record_order)
    monkeypatch.setattr(ConditionalOLCO,'_update_teacher_actor',record_rollout)
    monkeypatch.setattr(SampledTeacherContext,'sample_indices',record_sample)
    summary = train(config)
    assert summary['fe']==summary['objective_evaluations']==10
    assert summary['generator_updates']==6 and summary['teacher_status']=='active'
    assert summary['teacher_fresh_prefix_kl_before']==0.
    assert len(rollout_orders)==2 and len(captured)==1
    assert len(train_orders)==config.ppo_epochs+1  # Includes one fixed diagnostic draw.
    assert all(torch.equal(orders.sort(1).values,torch.arange(config.n).expand_as(orders))
               for orders in (*train_orders,*rollout_orders))
    assert not torch.equal(train_orders[1],train_orders[2])
    assert not torch.equal(train_orders[1][0],rollout_orders[1][0])
    assert isinstance(captured[0],SampledTeacherContext)
    assert len(sampled)==config.ppo_epochs+1 and sampled[0] is not sampled[1]
    assert all(rng is sampled[1] for rng in sampled[1:])
    assert summary['teacher_selected_novel_count']==sum(sampled_novel[1:])
    assert summary['teacher_selected_novel_fraction']==sum(sampled_novel[1:])/summary['teacher_train_endpoints']
    assert 0<summary['teacher_archive_unique']<=config.batch_size
    assert len(scored)==config.ppo_epochs+2 and all(len(xs)==10 for xs,_ in scored)
    torch.testing.assert_close(scored[0][0],scored[-1][0])
    torch.testing.assert_close(scored[0][1],scored[-1][1])
    assert len(kl_orders)==config.ppo_epochs+2 and all(order is rollout_orders[1] for order in kl_orders)
    _,payload = load_checkpoint(tmp_path/'random'/'checkpoint.pt')
    assert payload['resolved_config'].teacher_order=='random'
    assert payload['objective_id']=='teacher-nll-random-order-v3'
    assert payload['kl_scope']=='order-and-solution'


def test_teacher_ppo_rejects_random_order():
    with pytest.raises(ValueError,match='requires --actor-objective teacher-nll'):
        Config(actor_objective='teacher-ppo',teacher_order='random',transfer_teacher='classifier').validate()
