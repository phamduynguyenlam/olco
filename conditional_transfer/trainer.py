"""Generator updates at the original generation context."""
import torch

from utils.loss import per_bit_surrogate_loss
from utils.optim import clip_joint_grad_norm
from utils.rewards import RewardProcessor


def train_same_generation(policy, optimizer, X, rewards, latents, old_logs, config, transfer):
    use_fresh = config.fresh_ppo_coef>0
    if not use_fresh and transfer is None:
        return 0,{'policy_loss':0.,'grad_norm':0.}
    if use_fresh:
        if config.resolved_reward=='rank':
            advantages = RewardProcessor(reward='rank').advantages(rewards)
        elif len(rewards)>1:
            fitness = rewards.detach().double()
            advantages = (fitness-fitness.mean())*(len(fitness)/((len(fitness)-1)*config.utility_scale))
        else:
            advantages = torch.zeros_like(rewards)

    def fresh(return_actor=False):
        live = policy.action_logits(X,latents).log_softmax(-1)
        return per_bit_surrogate_loss(live,old_logs,old_logs,X,advantages,
            ratio_reference=config.resolved_ratio_reference,kl_reference=config.resolved_kl_reference,
            kl_coef=config.ppo_kl_coef,entropy_coef=config.ppo_entropy_coef,
            clipping=config.resolved_surrogate_clipping=='on',clip_epsilon=config.ppo_clip,
            return_actor=return_actor)

    for epoch in range(config.ppo_epochs):
        optimizer.zero_grad(set_to_none=True)
        balance = transfer is not None and epoch==0 and config.transfer_weight=='grad'
        loss = None
        if use_fresh:
            raw,_,*actor = fresh(return_actor=balance)
            loss = config.fresh_ppo_coef*raw
        if transfer is not None:
            aux = transfer.loss(policy)
            if balance:
                transfer.balance(actor[0],aux,policy)
            aux = transfer.coefficient*aux
            loss = aux if loss is None else loss+aux
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite conditional-transfer loss')
        loss.backward()
        norm = clip_joint_grad_norm(policy.parameters(),config.grad_clip)
        optimizer.step()
    metrics = {'policy_loss':0.,'grad_norm':norm.item()}
    if use_fresh:
        with torch.no_grad():
            raw,stats = fresh()
        metrics.update(policy_loss=raw.item(),advantage_mean=advantages.mean().item(),
                       advantage_std=advantages.std(unbiased=False).item(),
                       **{key:value.item() for key,value in stats.items()})
    return config.ppo_epochs,metrics
