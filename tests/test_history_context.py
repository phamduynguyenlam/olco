import torch

from conditional_transfer.strategy import ConditionalOLCO
from environment.runner import train
from history_context import HistoryContext
from main_olco import Config
from utils.checkpoints import load_checkpoint
from utils.olco_utils import make_policy


def test_history_raw_window_and_normalization_round_trip():
    h = HistoryContext(1,2,3,4,2,5,3)
    h.snapshot()
    assert not h().any()
    h.observe(torch.tensor([[[0,1],[2,1]]]),torch.tensor([[2.,6.]]))
    h.snapshot()
    records = h.inputs.reshape(1,2,2,7)
    assert not records[:,:,0].any()
    torch.testing.assert_close(records[0,0,1],torch.tensor([.5,0.,.5,0.,0.,1.,1.]))
    torch.testing.assert_close(records[0,1,1],torch.tensor([0.,1.,0.,0.,.5,0.,1.]))
    restored = HistoryContext(1,2,3,4,2,5,3)
    restored.load_state_dict(h.state_dict())
    restored.snapshot()
    torch.testing.assert_close(restored.inputs,h.inputs)


def test_history_preserves_initial_policy_and_encoder_learns():
    base = Config(n=4,hidden=5)
    condition = Config(n=4,hidden=5,history_context=True,actor_objective='teacher-nll',
                       transfer_teacher='classifier').validate()
    torch.manual_seed(37)
    plain = make_policy(base,2)
    torch.manual_seed(37)
    policy = make_policy(condition,2)
    X = torch.tensor([[0,0,1,1],[1,0,0,1]])
    latent = torch.empty(2,0)
    policy.history.observe(X[None],torch.tensor([[2.,6.]]))
    policy.history.snapshot()
    frozen = policy.history.inputs.clone()
    old = plain.action_logits(X,latent).log_softmax(-1)
    torch.testing.assert_close(policy.action_logits(X,latent).log_softmax(-1),old)
    optim = torch.optim.Adam(policy.parameters(),lr=.01)
    for _ in range(2):
        optim.zero_grad()
        logits = policy.action_logits(X,latent).log_softmax(-1)
        loss = -logits.gather(-1,X.unsqueeze(-1)).mean()
        loss.backward()
        optim.step()
    assert policy.history.grad_norm()>0
    torch.testing.assert_close(policy.history.inputs,frozen)


def test_teacher_history_checkpoint_and_next_rollout(tmp_path):
    out = tmp_path/'history'
    config = Config(n=4,hidden=5,budget=7,batch_size=3,ppo_epochs=2,device='cpu',
                    out=str(out),history_context=True,actor_objective='teacher-nll',
                    transfer_teacher='classifier',classifier_warmup_fe=3).validate()
    result = train(config)
    policy,payload = load_checkpoint(out/'checkpoint.pt')
    assert result['fe']==7
    assert result['generator_updates']==6
    assert policy.history.metrics()['history_rounds_available']==3

    resumed = ConditionalOLCO(payload['resolved_config'],2,'cpu')
    resumed.load_round_state(payload)
    X = resumed.sample_solutions()
    _,latents,old,order = resumed._rollout
    live = resumed.policy.action_logits(X,latents,order=order).log_softmax(-1)
    torch.testing.assert_close(live,old)
    for name in ('records','past_min','past_max'):
        torch.testing.assert_close(getattr(resumed.policy.history,name),getattr(policy.history,name))
