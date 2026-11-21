"""Small standalone soft-OT utilities, also copied into the RL-EDA checkout."""
import math
import torch

SOFT_FIELDS = ('pairing_expected_cost','alpha_row_error','alpha_column_error',
               'pairing_normalized_marginal_error','pairing_converged',
               'pairing_row_entropy','pairing_effective_contexts','pairing_row_max_weight')


@torch.no_grad()
def sinkhorn(cost, epsilon=.1, max_iters=200, tol=1e-6):
    if cost.ndim!=2 or not len(cost) or cost.shape[0]!=cost.shape[1] or not torch.isfinite(cost).all():
        raise ValueError('Sinkhorn expects a finite nonempty square cost matrix')
    if not math.isfinite(epsilon) or epsilon<=0 or not isinstance(max_iters,int) or max_iters<1:
        raise ValueError('Invalid Sinkhorn epsilon/iteration limit')
    n=len(cost)
    kernel=-cost.double()/epsilon
    log_r=torch.zeros(n,device=cost.device,dtype=torch.double)
    log_s=torch.zeros_like(log_r)
    mass=-math.log(n)
    for iteration in range(1,max_iters+1):
        log_r=mass-torch.logsumexp(kernel+log_s[None,:],dim=1)
        log_s=mass-torch.logsumexp(kernel+log_r[:,None],dim=0)
        plan=(kernel+log_r[:,None]+log_s[None,:]).exp()
        error=max((plan.sum(0)-1/n).abs().max().item(),(plan.sum(1)-1/n).abs().max().item())
        if error<=tol:
            break
    return plan,error,iteration


@torch.no_grad()
def normalize_plan(plan,cost,epsilon,iterations,tol=1e-6):
    n=len(cost)
    if plan.shape!=cost.shape or not torch.isfinite(plan).all() or (plan<0).any() or not (plan.sum(1)>0).all():
        raise ValueError('Invalid Sinkhorn plan: require finite nonnegative mass and positive rows')
    error=max((plan.sum(0)-1/n).abs().max().item(),(plan.sum(1)-1/n).abs().max().item())
    alpha=plan/plan.sum(1,keepdim=True)
    row_error=(alpha.sum(1)-1).abs().max().item()
    column_error=(alpha.sum(0)-1).abs().max().item()
    normalized_error=max(row_error,column_error)/n
    if error>tol or normalized_error>tol:
        raise RuntimeError(f'Sinkhorn failed convergence: residual={error:.9g}, normalized_residual={normalized_error:.9g}, epsilon={epsilon}, iterations={iterations}, tolerance={tol}')
    entropy=-torch.where(alpha>0,alpha*alpha.clamp_min(torch.finfo(alpha.dtype).tiny).log(),0).sum(1)
    return alpha.detach(),{
        'pairing_marginal_error':error,'pairing_normalized_marginal_error':normalized_error,
        'alpha_row_error':row_error,'alpha_column_error':column_error,
        'pairing_iters':iterations,'pairing_converged':True,
        'pairing_expected_cost':(plan*cost).sum().item(),
        'pairing_row_entropy':entropy.mean().item(),
        'pairing_effective_contexts':entropy.exp().mean().item(),
        'pairing_row_max_weight':alpha.max(1).values.mean().item()}


def validate_alpha(alpha, shape):
    if alpha.shape!=shape or not torch.isfinite(alpha).all() or (alpha<0).any():
        raise ValueError('Coupling alpha must be finite, nonnegative and match the solution/bank shape')
    if not torch.allclose(alpha.sum(-1),torch.ones_like(alpha.sum(-1)),atol=1e-6,rtol=0):
        raise ValueError('Coupling alpha rows must sum to one')
