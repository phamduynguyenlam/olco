"""Generator updates at the original generation context."""
import math
from copy import deepcopy
from time import perf_counter

import torch

from utils.continuous_policy import sample_orders
from utils.loss import (acquisition_ppo_actor, fresh_prefix_kl, joint_teacher_nll, joint_teacher_pg_terms,
                        per_bit_surrogate_loss, relative_transfer_loss)
from utils.optim import clip_joint_grad_norm
from utils.rewards import rank_advantages
from .improvement_teacher import (SampledTeacherContext, VariationalPanel, VerifiedTeacherEndpoints, joint_log_probs,
                                  sampled_endpoint_nll_batches)
from .teacher import calibrate_transfer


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


def train_acquisition_ppo(policy, optimizer, panel, rewards, config):
    epsilon = config.ppo_clip if config.resolved_surrogate_clipping=='on' else None
    latent = next(policy.parameters()).new_empty(len(panel.baseline),0)

    def losses():
        ratio = (joint_log_probs(policy,panel.endpoints)-panel.old_joint.detach()).exp()
        actor = acquisition_ppo_actor(ratio,rewards,panel.weights,epsilon)
        live = policy.action_logits(panel.baseline,latent).log_softmax(-1)
        kl = fresh_prefix_kl(live,panel.old_prefixes)
        return actor,kl,ratio

    for _ in range(config.ppo_epochs):
        optimizer.zero_grad(set_to_none=True)
        actor,kl,_ = losses()
        norm = adam_step(actor+config.ppo_kl_coef*kl,policy,optimizer,config.grad_clip)
    with torch.no_grad():
        actor,kl,ratio = losses()
        penalty = config.ppo_kl_coef*kl
        clipped = 0. if epsilon is None else ((ratio<1-epsilon)|(ratio>1+epsilon)).double().mean().item()
        if not torch.isfinite(actor+penalty):
            raise FloatingPointError('Nonfinite acquisition PPO diagnostics')
    return config.ppo_epochs,dict(policy_loss=(actor+penalty).item(),kl=kl.item(),kl_penalty=penalty.item(),
        grad_norm=norm.item(),ppo_actor_loss=actor.item(),ppo_clip_fraction=clipped,
        ratio_mean=ratio.mean().item(),ratio_max=ratio.max().item(),
        acquisition_rank_reward_mean=rewards.mean().item(),
        acquisition_rank_reward_std=rewards.std(unbiased=False).item())

def train_variational_nll(policy, optimizer, classifier, behavior, baseline, component_rng, proposal_rng, endpoint_rng):
    config = classifier.config
    margin = classifier.margin
    ess, pool_scores = [],[]
    max_weight = proposal_seconds = scoring_seconds = actor_seconds = 0.
    chosen_score = baseline.new_zeros((),dtype=torch.double)
    steps = 0
    for _ in range(config.variational_refreshes):
        snapshot = (deepcopy(policy).eval().requires_grad_(False)
                    if config.variational_proposal=='snapshot-mixture' else behavior)
        panel = VariationalPanel.prepare(classifier,snapshot,behavior,baseline,margin,component_rng,proposal_rng)
        proposal_seconds += panel.proposal_seconds
        scoring_seconds += panel.scoring_seconds
        ess.append(panel.weights.square().sum(1).reciprocal())
        pool_scores.append(panel.scores.mean())
        max_weight = max(max_weight,panel.weights.max().item())
        started = perf_counter()
        for _ in range(config.variational_steps_per_refresh):
            indices = torch.multinomial(panel.weights,config.transfer_samples,replacement=True,generator=endpoint_rng)
            chosen_score += panel.scores.gather(1,indices).mean()
            endpoints = panel.candidates[indices.flatten()]
            optimizer.zero_grad(set_to_none=True)
            loss = 0.
            for contribution in sampled_endpoint_nll_batches(policy,endpoints,config.likelihood_chunk_size):
                if not torch.isfinite(contribution):
                    raise FloatingPointError('Nonfinite variational NLL')
                contribution.backward()
                loss += contribution.detach().item()
            norm = clip_joint_grad_norm(policy.parameters(),config.grad_clip)
            optimizer.step()
            steps += 1
        if baseline.is_cuda:
            torch.cuda.synchronize(baseline.device)
        actor_seconds += perf_counter()-started
    anchor_ess = torch.stack(ess).mean(0)
    return steps,dict(policy_loss=loss,grad_norm=norm.item(),
        variational_refreshes=config.variational_refreshes,variational_adam_steps=steps,
        variational_candidate_draws=config.variational_refreshes*config.teacher_candidates,
        variational_importance_ess=anchor_ess.mean().item(),
        variational_importance_ess_by_anchor=','.join(f'{value:.6g}' for value in anchor_ess.tolist()),
        variational_max_weight=max_weight,
        variational_pool_score_mean=torch.stack(pool_scores).mean().item(),
        variational_selected_score_mean=(chosen_score/steps).item(),
        variational_proposal_seconds=proposal_seconds,variational_scoring_seconds=scoring_seconds,
        variational_actor_seconds=actor_seconds,variational_baseline_samples=len(baseline))


def train_improvement_teacher(policy, optimizer, context, config, *, X, latents, old, order,
                              order_rng=None, endpoint_rng=None, diagnostic_rng=None):
    """Accumulate actor and fresh-prefix KL gradients before each Adam step."""
    is_ppo = config.actor_objective=='teacher-ppo'
    epsilon = config.ppo_clip if is_ppo and config.resolved_surrogate_clipping=='on' else None
    chunk = config.likelihood_chunk_size
    history = policy.history if config.history_context else None

    def nll_batches(solutions, orders=None, mass=None):
        if mass is None:
            yield from sampled_endpoint_nll_batches(policy,solutions,chunk,orders=orders)
            return
        for i in range(0,len(solutions),chunk):
            rows = slice(i,i+chunk)
            logs = joint_log_probs(policy,solutions[rows],None if orders is None else orders[rows])
            yield joint_teacher_nll(logs,mass[rows])

    def draw_orders(solutions, rng):
        return sample_orders(len(solutions),solutions.shape[1],rng,solutions.device) if config.teacher_order=='random' else None

    if is_ppo:
        diagnostic_solutions = context.teacher_solutions
        diagnostic_orders = None
        diagnostic_mass = context.teacher_mass
        actor_normalizer = context.actor_normalizer or len(context.behavior_samples)
    else:
        indices = context.sample_indices(min(2,config.transfer_samples),diagnostic_rng)
        diagnostic_solutions = context.pool[indices.flatten().to(context.pool.device)]
        diagnostic_orders = draw_orders(diagnostic_solutions,diagnostic_rng)
        diagnostic_mass = None
        endpoint_count = novel_count = 0
        used_columns = torch.zeros(len(context.pool),dtype=torch.bool)

    def pg_batches():
        for xs,reference,advantage in zip(context.behavior_samples.split(chunk),context.behavior_log_probs.split(chunk),
                                          context.advantages.split(chunk),strict=True):
            yield joint_log_probs(policy,xs)-reference.detach(),advantage

    def kl_on_fresh():
        live = policy.action_logits(X,latents,order=order).log_softmax(-1)
        return fresh_prefix_kl(live,old)

    @torch.no_grad()
    def evaluate():
        nll = sum(nll_batches(diagnostic_solutions,diagnostic_orders,diagnostic_mass)).item()
        kl = kl_on_fresh().item()
        if not all(map(math.isfinite,(nll,kl))):
            raise FloatingPointError(f'Nonfinite {config.actor_objective} diagnostics; NLL={nll:g}, fresh KL={kl:g}')
        metrics = dict(nll=nll,kl=kl)
        if not is_ppo:
            return metrics
        d,advantage = (torch.cat(parts) for parts in zip(*pg_batches(),strict=True))
        ratio = d.exp()
        pg = (joint_teacher_pg_terms(ratio,advantage,epsilon).sum()/actor_normalizer).item()
        ratio_mean,ratio_max = ratio.mean().item(),ratio.max().item()
        if not torch.isfinite(d).all() or not all(map(math.isfinite,(pg,ratio_mean,ratio_max))):
            raise FloatingPointError(f'Nonfinite {config.actor_objective} diagnostics; '
                                     f'joint log-ratio range [{d.min().item():g}, {d.max().item():g}]')
        clipped = ((ratio<1-epsilon)|(ratio>1+epsilon)).double().mean().item() if epsilon is not None else 0.
        metrics.update(pg=pg,teacher_joint_ratio_mean=ratio_mean,teacher_joint_ratio_max=ratio_max,
                       teacher_joint_clip_fraction=clipped)
        return metrics

    def backward(loss, epoch, log_ratio=None):
        if not torch.isfinite(loss):
            details = '' if log_ratio is None else (
                f'; joint log-ratio range [{log_ratio.min().item():g}, {log_ratio.max().item():g}]')
            raise FloatingPointError(f'Nonfinite {config.actor_objective} loss at Adam step {epoch}{details}')
        loss.backward(retain_graph=history is not None)

    if history is not None:
        with torch.no_grad():
            history.cached = history()
    before = evaluate()
    history_grad_norm = 0.
    for epoch in range(1,config.ppo_epochs+1):
        optimizer.zero_grad(set_to_none=True)
        if history is not None:
            history.cached = history()
        if is_ppo:
            for d,advantage in pg_batches():
                loss = joint_teacher_pg_terms(d.exp(),advantage,epsilon).sum()/actor_normalizer
                backward(loss,epoch,d.detach())
        else:
            indices = context.sample_indices(config.transfer_samples,endpoint_rng).flatten()
            endpoints = context.pool[indices.to(context.pool.device)]
            endpoint_count += indices.numel()
            novel_count += context.novel[indices].sum().item()
            used_columns[indices] = True
            for nll in nll_batches(endpoints,draw_orders(endpoints,order_rng)):
                backward(nll,epoch)
        if config.ppo_kl_coef:
            backward(config.ppo_kl_coef*kl_on_fresh(),epoch)
        if history is not None:
            history.cached = None
            if epoch==config.ppo_epochs:
                history_grad_norm = history.grad_norm()
        try:
            norm = clip_joint_grad_norm(policy.parameters(),config.grad_clip)
        except FloatingPointError as error:
            raise FloatingPointError(f'{config.actor_objective} Adam step {epoch}: {error}') from error
        optimizer.step()
    if history is not None:
        with torch.no_grad():
            history.cached = history()
    after = evaluate()
    if history is not None:
        history.cached = None
        after['history_encoder_grad_norm'] = history_grad_norm
    kl = after.pop('kl')
    nll = after.pop('nll')
    penalty = config.ppo_kl_coef*kl
    total = (after['pg'] if is_ppo else nll)+penalty
    if not math.isfinite(total):
        raise FloatingPointError(f'Nonfinite {config.actor_objective} total loss after Adam; '
                                 f'KL={kl:g}, KL coefficient={config.ppo_kl_coef:g}')
    if is_ppo:
        after.update(teacher_pg_loss_before=before['pg'],teacher_pg_loss_after=after.pop('pg'))
    else:
        after.update(teacher_endpoints_per_anchor=config.transfer_samples,teacher_train_endpoints=endpoint_count,
                     teacher_train_endpoints_unique=len(context.pool[used_columns.to(context.pool.device)].unique(dim=0)),
                     teacher_selected_novel_count=novel_count,
                     teacher_selected_novel_fraction=novel_count/endpoint_count)
    return config.ppo_epochs,dict(after,
        policy_loss=total,kl=kl,kl_penalty=penalty,grad_norm=norm.item(),
        teacher_nll_joint_before=before['nll'],teacher_nll_joint_after=nll,
        teacher_fresh_prefix_kl_before=before['kl'],teacher_fresh_prefix_kl_after=kl,
        teacher_kl_penalty=penalty,teacher_actor_loss_total=total)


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


def train_same_generation(policy, optimizer, X, rewards, latents, old_logs, config, transfer, *, order=None,
                          endpoint_rng=None, diagnostic_rng=None):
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
        order_args = {} if order is None else {'order':order}
        live = policy.action_logits(X,latents,**order_args).log_softmax(-1)
        return per_bit_surrogate_loss(live,old_logs,X,advantages,
            kl_coef=config.ppo_kl_coef,entropy_coef=config.ppo_entropy_coef,
            clipping=config.resolved_surrogate_clipping=='on',clip_epsilon=config.ppo_clip,
            return_actor=return_actor)

    sampled = isinstance(transfer,SampledTeacherContext)
    verified = isinstance(transfer,VerifiedTeacherEndpoints)
    if sampled or verified:
        def nll(endpoints):
            return sum(sampled_endpoint_nll_batches(policy,endpoints,config.likelihood_chunk_size,dimension=config.n))

        if verified:
            diagnostic_endpoints = transfer.solutions
            used_columns = None
        else:
            if endpoint_rng is None or diagnostic_rng is None:
                raise ValueError('Sampled classifier training requires endpoint and diagnostic generators')
            indices = transfer.sample_indices(min(2,config.transfer_samples),diagnostic_rng)
            diagnostic_endpoints = transfer.pool[indices.flatten().to(transfer.pool.device)]
            used_columns = torch.zeros(len(transfer.pool),dtype=torch.bool)
        with torch.no_grad():
            nll_before = nll(diagnostic_endpoints).item()
        coefficient = config.replay_coef
        balance_metrics = dict(transfer_balance_status='fixed',transfer_balance_seconds=0.)
        draws = novel = 0

    history = policy.history if config.history_context else None
    for epoch in range(config.ppo_epochs):
        optimizer.zero_grad(set_to_none=True)
        balance = transfer is not None and epoch==0 and config.transfer_weight=='grad'
        loss = None
        if use_fresh:
            raw,_,*actor = fresh(return_actor=balance)
            loss = config.fresh_ppo_coef*raw
        if transfer is not None:
            if sampled or verified:
                if sampled:
                    indices = transfer.sample_indices(config.transfer_samples,endpoint_rng)
                    endpoints = transfer.pool[indices.flatten().to(transfer.pool.device)]
                    used_columns[indices] = True
                    draws += indices.numel()
                    novel += transfer.novel[indices].sum().item()
                else:
                    endpoints = transfer.solutions
                aux = nll(endpoints)
                if balance:
                    balance_metrics = calibrate_transfer(actor[0],aux,policy.parameters(),
                                                        config.replay_coef,config.transfer_grad_ratio)
                    coefficient = balance_metrics['transfer_effective_coef']
                aux = coefficient*aux
            else:
                aux = transfer.loss(policy)
                if balance:
                    transfer.balance(actor[0],aux,policy)
                aux = transfer.coefficient*aux
            loss = aux if loss is None else loss+aux
        if history is not None and epoch==config.ppo_epochs-1:
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite policy loss')
            loss.backward()
            history_grad_norm = history.grad_norm()
            norm = clip_joint_grad_norm(policy.parameters(),config.grad_clip)
            optimizer.step()
        else:
            norm = adam_step(loss,policy,optimizer,config.grad_clip)
    metrics = {'policy_loss':0.,'grad_norm':norm.item()}
    if history is not None:
        metrics['history_encoder_grad_norm'] = history_grad_norm
    if sampled or verified:
        with torch.no_grad():
            nll_after = nll(diagnostic_endpoints).item()
        metrics.update(balance_metrics)
        metrics.update(transfer_effective_coef=coefficient,transfer_loss_weighted=coefficient*nll_after,
                       transfer_nll_before=nll_before,transfer_nll_after=nll_after,
                       transfer_loss_before=nll_before,transfer_loss_after=nll_after)
        if sampled:
            unique = len(transfer.pool[used_columns.to(transfer.pool.device)].unique(dim=0))
            metrics.update(teacher_endpoints_per_anchor=config.transfer_samples,teacher_train_endpoints=draws,
                           teacher_train_endpoints_unique=unique,teacher_selected_novel_count=novel,
                           teacher_selected_novel_fraction=novel/draws)
    if use_fresh:
        with torch.no_grad():
            raw,stats = fresh()
        metrics.update(policy_loss=raw.item(),advantage_mean=advantages.mean().item(),
                       advantage_std=advantages.std(unbiased=False).item(),
                       **{key:value.item() for key,value in stats.items()})
    return config.ppo_epochs,metrics
