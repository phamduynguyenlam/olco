"""Finite-step assignment reranking with a biased in-sample SNIS best-of-two proxy.

    No objective calls, new samples, replay, incumbent bonus or guarantees.
    Proposals use old alignment; evaluation uses LIVE -> full virtual Adam.
"""
import itertools
import math
from time import perf_counter
import torch
from .virtual_adam import VirtualAdam,preserve_rng


LOOKAHEAD_FIELDS=['lookahead_seconds','lookahead_virtual_steps','lookahead_virtual_backwards',
    'lookahead_virtual_steps_total','lookahead_candidates_evaluated','lookahead_valid_candidates',
    'lookahead_refreshes','lookahead_fallbacks','lookahead_score_gain','lookahead_peak_memory_bytes',
    'lookahead_outer_gradients']


def build_assignment_candidates(base_assignment,B,max_candidates,proposal_rng):
    base=base_assignment.detach().cpu().long()
    if not isinstance(proposal_rng,torch.Generator):
        raise ValueError('Lookahead proposals require a private torch.Generator')
    if B<1 or max_candidates<1 or base.shape!=(B,) or sorted(base.tolist())!=list(range(B)):
        raise ValueError('Invalid baseline assignment/candidate count')
    result=[base.clone()]
    seen={tuple(base.tolist())}
    def add(candidate):
        key=tuple(candidate.tolist())
        if key not in seen and len(result)<max_candidates:
            result.append(candidate.clone());seen.add(key)
    if max_candidates>1 and B>1:
        add(torch.randperm(B,generator=proposal_rng))
        pairs=list(itertools.combinations(range(B),2))
        order=torch.randperm(len(pairs),generator=proposal_rng).tolist()
        # For the default Kc=8: one baseline, one random, at most six swaps.
        for index in order[:max(1,max_candidates-2)]:
            a,b=pairs[index]
            candidate=base.clone()
            candidate[a],candidate[b]=base[b],base[a]
            add(candidate)
    return [p.to(base_assignment.device) for p in result]


def weighted_bestof_proxy(rewards,log_weights,k=2):
    if k!=2:
        raise ValueError('Lookahead v1 supports best-of-two only')
    if rewards.ndim!=1 or rewards.shape!=log_weights.shape or not len(rewards):
        raise ValueError('Proxy requires aligned nonempty reward/log-weight vectors')
    rewards=rewards.detach().to(device=log_weights.device,dtype=torch.double)
    log_weights=log_weights.double()
    if not torch.isfinite(log_weights).all() or not torch.isfinite(rewards).all():
        raise FloatingPointError('Nonfinite proxy inputs')
    p=log_weights.log_softmax(0).exp()
    order=rewards.argsort(stable=True)
    cdf=p[order].cumsum(0)
    previous=torch.cat((cdf.new_zeros(1),cdf[:-1]))
    score=(rewards[order]*(cdf.square()-previous.square())).sum()
    ess=p.square().sum().reciprocal()
    if not torch.isfinite(score) or not torch.isfinite(ess):
        raise FloatingPointError('Nonfinite best-of-two score')
    return score,{'ess':ess.detach().item(),'max_weight':p.max().detach().item(),
                  'log_weight_min':log_weights.min().detach().item(),
                  'log_weight_max':log_weights.max().detach().item()}


def probe_logs(policy,X,U_gen):
    return policy.action_logits(X,U_gen).log_softmax(-1)


def bestof_proxy(policy,X_probe,U_gen,rewards,behavior_joint_logs,k=2):
    logs=probe_logs(policy,X_probe,U_gen)
    joint=logs.gather(-1,X_probe.long().unsqueeze(-1)).squeeze(-1).double().sum(-1)
    return weighted_bestof_proxy(rewards,joint-behavior_joint_logs.detach().double(),k)


@torch.no_grad()
def probe_conditional_kl(base_logs,virtual_policy,X_probe,U_gen):
    old=base_logs.detach().double().log_softmax(-1)
    current=probe_logs(virtual_policy,X_probe,U_gen).double().log_softmax(-1)
    # Normalize in float64, sum bits, then mean rows. Not exact joint KL under
    # the current rollout distribution: prefixes belong to the behavior panel.
    value=(old.exp()*(old-current)).sum(-1).sum(-1).mean()
    if not torch.isfinite(value):
        raise FloatingPointError('Nonfinite probe conditional KL')
    return value.item()


def _selection_record(config,reason=None):
    return {'selector':config.lookahead_selector,'score_type':'biased-in-sample-SNIS-bestof2',
            'probe_panel':'current-evaluated-population-at-generation-latents',
            'proposal_reference':'population-snapshot','evaluator_reference':'live-to-virtual',
            'parameter_scope':'all-policy-parameters','fallback_reason':reason,
            'virtual_steps':0,'virtual_backwards':0,'candidates_evaluated':0,'valid_candidates':0,
            'selected_index':0,'baseline_valid':False,'score_gain':None,'proxy_gain':None,
            'peak_memory_bytes':None,'peak_memory_scope':'CUDA max allocated incl live/scratch; unavailable on CPU',
            'outer_gradient_evaluations':0,'candidates':[]}


def select_assignment(policy,optimizer,behavior,estimator,X,bank,weights,old_actions,old_all,
                      U_gen,rewards,base_assignment,config,proposal_rng,behavior_joint_logs=None):
    """Return a detached winner and explicit candidate records; LIVE is read-only."""
    start=perf_counter()
    device=next(policy.parameters()).device
    cuda=device.type=='cuda'
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    record=_selection_record(config)
    B=len(X)
    threshold=max(2.,config.lookahead_ess_ratio*B)
    record['ess_threshold']=threshold
    record['max_probe_kl']=config.lookahead_max_probe_kl

    def finish(assignment):
        if cuda:
            torch.cuda.synchronize(device)
            record['peak_memory_bytes']=torch.cuda.max_memory_allocated(device)
        record['seconds']=perf_counter()-start
        record['actual_candidate_count']=len(record['candidates'])
        return assignment.detach().clone(),record

    if B<2 or bool((rewards==rewards[0]).all()):
        record['fallback_reason']='batch_lt_two' if B<2 else 'equal_rewards'
        record['candidates']=[{'assignment':base_assignment.cpu().tolist(),'evaluated':False,
                               'valid':False,'rejection_reasons':[record['fallback_reason']]}]
        return finish(base_assignment)
    candidates=build_assignment_candidates(base_assignment,B,config.lookahead_candidates,proposal_rng)
    if behavior_joint_logs is None:
        behavior_joint_logs=old_actions.detach().double().sum(-1)
    rewards=rewards.detach()
    with preserve_rng(),torch.enable_grad():
        scratch=VirtualAdam(policy,optimizer)
        with torch.no_grad():
            base_logs=probe_logs(scratch.policy,X,U_gen).detach()
        try:
            live_score,_=bestof_proxy(scratch.policy,X,U_gen,rewards,behavior_joint_logs,config.lookahead_bestof)
            gradients=torch.autograd.grad(live_score,tuple(scratch.policy.parameters()),allow_unused=True)
            gradients=[None if g is None else g.detach().clone() for g in gradients]
            if any(g is not None and not torch.isfinite(g).all() for g in gradients):
                raise FloatingPointError('Nonfinite live proxy gradient')
            record.update(live_proxy_score=live_score.detach().item(),outer_gradient_evaluations=1)
        except FloatingPointError as error:
            record['fallback_reason']='all_invalid'
            record['candidates']=[{'assignment':p.cpu().tolist(),'evaluated':False,'valid':False,
                'rejection_reasons':['nonfinite_live_proxy'],'error':str(error)} for p in candidates]
            return finish(base_assignment)
        for index,assignment in enumerate(candidates):
            entry={'index':index,'assignment':assignment.cpu().tolist(),'evaluated':True,'valid':False,
                   'rejection_reasons':[],'proxy_score':None,'linear_score':None,'selection_score':None,
                   'ess':None,'probe_kl':None,'probe_kl_per_bit':None}
            U_train=bank[assignment]
            with torch.no_grad():
                target=(behavior.action_logits(X,U_train).log_softmax(-1).detach()
                        if config.kl_reference=='training' else old_all.detach())
            def closure(virtual):
                return estimator.estimate(virtual,X,U_train,weights.detach(),old_actions.detach(),target,config)
            try:
                virtual=scratch.run(closure,config.lookahead_steps,config.grad_clip)
                with torch.no_grad():
                    score,diag=bestof_proxy(virtual,X,U_gen,rewards,behavior_joint_logs,config.lookahead_bestof)
                    kl=probe_conditional_kl(base_logs,virtual,X,U_gen)
                    linear=score.new_zeros(())
                    for (name,param),gradient in zip(virtual.named_parameters(),gradients):
                        if gradient is not None:
                            linear+=(gradient.double()*(param.detach()-scratch.base_state[name]).double()).sum()
                    if not torch.isfinite(linear):
                        raise FloatingPointError('Nonfinite linear proxy score')
                    entry.update(**diag,proxy_score=score.item(),linear_score=linear.item(),
                                 probe_kl=kl,probe_kl_per_bit=kl/X.shape[1],virtual_loss=scratch.last_loss)
                    entry['selection_score']=entry['proxy_score'] if config.lookahead_selector=='nonlinear' else entry['linear_score']
                    if diag['ess']<threshold:
                        entry['rejection_reasons'].append('ess_below_threshold')
                    if kl>config.lookahead_max_probe_kl:
                        entry['rejection_reasons'].append('probe_kl_exceeded')
                    entry['valid']=not entry['rejection_reasons']
            except FloatingPointError as error:
                entry['rejection_reasons'].append('nonfinite_virtual_update_or_probe')
                entry['error']=str(error)
            entry.update(virtual_steps=scratch.last_steps,virtual_backwards=scratch.last_backwards)
            record['virtual_steps']+=scratch.last_steps
            record['virtual_backwards']+=scratch.last_backwards
            record['candidates'].append(entry)
    record['candidates_evaluated']=len(candidates)
    valid=[r for r in record['candidates'] if r['valid']]
    record['valid_candidates']=len(valid)
    baseline=record['candidates'][0]
    record['baseline_valid']=baseline['valid']
    if not valid:
        record['fallback_reason']='all_invalid'
        return finish(base_assignment)
    winner=max(valid,key=lambda r:r['selection_score'])
    if baseline['valid']:
        tolerance=1e-10*max(1.,abs(baseline['selection_score']),abs(winner['selection_score']))
        record['score_tolerance']=tolerance
        if winner['selection_score']<=baseline['selection_score']+tolerance:
            winner=baseline
            record['fallback_reason']='baseline_no_significant_gain'
        record['score_gain']=winner['selection_score']-baseline['selection_score']
        record['proxy_gain']=winner['proxy_score']-baseline['proxy_score']
    else:
        record['baseline_rejected']=True  # no improvement claim against invalid baseline
    record['selected_index']=winner['index']
    record['selected_valid']=True
    return finish(candidates[winner['index']])
