"""Generator updates at the original generation context."""
import torch

from utils.loss import per_bit_surrogate_loss, relative_transfer_loss
from utils.optim import clip_joint_grad_norm
from utils.rewards import rank_advantages


PAIRWISE_METRICS = ('pairwise_fresh_pairs','pairwise_replay_pairs','pairwise_fitness_scale',
                    'pairwise_scale_status','pairwise_loss_before','pairwise_loss_after',
                    'pairwise_target_rms','pairwise_log_ratio_rms')


def adam_step(loss, policy, optimizer, grad_clip):
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite policy loss')
    loss.backward()
    norm = clip_joint_grad_norm(policy.parameters(),grad_clip)
    optimizer.step()
    return norm


def train_pairwise(policy, behavior, optimizer, X, rewards, scale, scale_status, elites, rng, config):
    """Fit joint log-ratio differences against frozen raw-fitness targets."""
    batch = len(X)
    left,right = torch.triu_indices(batch,batch,offset=1,device=X.device)
    fresh_pairs = left.numel()
    replay_pairs = len(X) if elites else 0
    metrics = dict(pairwise_fresh_pairs=fresh_pairs,pairwise_replay_pairs=replay_pairs,
                   pairwise_fitness_scale=scale,pairwise_scale_status=scale_status)
    if not fresh_pairs and not replay_pairs:
        return 0,dict(metrics,policy_loss=0.,grad_norm=0.)

    fitness = rewards.detach().double()
    if elites:
        draws = torch.randint(len(elites),(batch,),generator=rng).tolist()
        columns = sorted(set(draws))
        picks = [elites[i] for i in columns]
        lookup = {column:index for index,column in enumerate(columns)}
        X = torch.cat((X,torch.stack([entry['solution'] for entry in picks]).to(X)))
        fitness = torch.cat((fitness,fitness.new_tensor([entry['fitness'] for entry in picks])))
        left = torch.cat((left,torch.tensor([batch+lookup[i] for i in draws],device=X.device)))
        right = torch.cat((right,torch.arange(batch,device=X.device)))

    target = (config.transfer_eta/scale)*(fitness[left]-fitness[right])
    before = target.square().mean().item()
    Z = next(policy.parameters()).new_empty(len(X),0)

    def score(model):
        return torch.cat([model.log_prob(xs,zs) for xs,zs in
                          zip(X.split(config.likelihood_chunk_size),Z.split(config.likelihood_chunk_size),strict=True)])

    with torch.no_grad():
        old = score(behavior)
    old_left,old_right = old[left,None],old[right]

    def loss_for(live):
        return relative_transfer_loss(live[left,None],live[right],old_left,old_right,target[:,None])[0]

    for _ in range(config.ppo_epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(score(policy))
        norm = adam_step(loss,policy,optimizer,config.grad_clip)
    with torch.no_grad():
        live = score(policy)
        after = loss_for(live).item()
        metrics.update(policy_loss=after,grad_norm=norm.item(),
                       pairwise_loss_before=before,pairwise_loss_after=after,
                       pairwise_target_rms=before**.5,
                       pairwise_log_ratio_rms=(live-old).square().mean().sqrt().item())
    return config.ppo_epochs,metrics


def train_same_generation(policy, optimizer, X, rewards, latents, old_logs, config, transfer):
    use_fresh = config.fresh_ppo_coef>0
    if not use_fresh and transfer is None:
        return 0,{'policy_loss':0.,'grad_norm':0.}
    if use_fresh:
        if config.resolved_reward=='rank':
            advantages = rank_advantages(rewards)
        elif len(rewards)>1:
            fitness = rewards.detach().double()
            advantages = (fitness-fitness.mean())*(len(fitness)/((len(fitness)-1)*config.utility_scale))
        else:
            advantages = torch.zeros_like(rewards)

    def fresh(return_actor=False):
        live = policy.action_logits(X,latents).log_softmax(-1)
        return per_bit_surrogate_loss(live,old_logs,X,advantages,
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
        norm = adam_step(loss,policy,optimizer,config.grad_clip)
    metrics = {'policy_loss':0.,'grad_norm':norm.item()}
    if use_fresh:
        with torch.no_grad():
            raw,stats = fresh()
        metrics.update(policy_loss=raw.item(),advantage_mean=advantages.mean().item(),
                       advantage_std=advantages.std(unbiased=False).item(),
                       **{key:value.item() for key,value in stats.items()})
    return config.ppo_epochs,metrics
