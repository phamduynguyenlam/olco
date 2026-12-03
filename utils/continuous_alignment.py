"""Detached output-layer + latent-weight gradient alignment for continuous AR.

Reference: centered raw-fitness score gradient in generation contexts, in-batch.
Candidate: maximize the actual per-bit rank/ratio minus KL surrogate at theta_old.
No gradients through hidden layers, no Adam preconditioning, no extra oracle FE.
"""
import torch


@torch.no_grad()
def output_features(policy,X,U):
    captured={}
    def hook(layer,args,out):
        captured['hidden']=args[0]
        captured['raw']=out
    handle=policy.backbone.net[-1].register_forward_hook(hook)
    try:
        logs=policy.action_logits(X,U).log_softmax(-1)
    finally:
        handle.remove()
    raw=captured['raw']
    raw_p=(raw[...,1]-raw[...,0]+U@policy.latent_weight.T).sigmoid()
    active=(torch.ones_like(raw_p) if not policy.probability_floor else
            ((raw_p>policy.probability_floor)&(raw_p<1-policy.probability_floor)).to(raw_p))
    return logs,captured['hidden'],active


@torch.no_grad()
def reference_gradient(policy,X,U_gen,fitness):
    logs,h,active=output_features(policy,X,U_gen)
    shifted=fitness.detach().to(h)-fitness.detach().to(h)[:1]
    centered=shifted-shifted.mean()
    coefficient=centered[:,None]*(X-logs[...,1].exp())*active/len(X)
    weight=(coefficient[:,:,None]*h).sum(0)
    bias=coefficient.sum(0)
    latent=torch.einsum('bn,bd->nd',coefficient,U_gen)
    return torch.stack((-weight,weight),dim=1),torch.stack((-bias,bias),dim=1),latent


@torch.no_grad()
def alignment_matrix(policy,X,U_bank,rank_weights,old_actions,old_all,reference,beta,kl_reference):
    costs=X.new_empty((len(X),len(U_bank)),dtype=policy.latent_weight.dtype)
    rw,rb,rl=reference
    for column in range(len(U_bank)):
        U=U_bank[column:column+1].expand(len(X),-1)
        logs,h,active=output_features(policy,X,U)
        q=logs[...,1].exp()
        observed=logs.gather(-1,X.long().unsqueeze(-1)).squeeze(-1)
        ratio=(observed-old_actions.detach()).exp()
        old_probs=logs.exp() if kl_reference=='training' else old_all.detach().exp()
        # Combine the ratio/KL log-probability derivatives BEFORE applying the
        # softmax Jacobian, matching the estimator's autograd path even when
        # extreme ratios cause floating-point cancellation at saturated bits.
        score=rank_weights.detach()[:,None]*ratio/X.shape[1]
        v0=score*(1-X)+beta*old_probs[...,0]/X.shape[1]
        v1=score*X+beta*old_probs[...,1]/X.shape[1]
        d1=v1-q*(v0+v1)
        if policy.probability_floor:
            d0=v0-logs[...,0].exp()*(v0+v1)
            coefficient=(d1*(1-q)-d0*q)*active
        else:
            coefficient=d1
        projection=(h*(rw[:,1]-rw[:,0])).sum(-1)+(rb[:,1]-rb[:,0])+(U@rl.T)
        costs[:,column]=-(coefficient*projection).sum(1)
    if not torch.isfinite(costs).all():
        raise FloatingPointError('Nonfinite continuous gradient alignment cost')
    return costs
