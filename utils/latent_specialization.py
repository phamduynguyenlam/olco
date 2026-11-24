"""Detached batch contrastive MI bonus on the population's generation latents."""
import math
import torch

MI_FIELDS=('mi_bonus_mean','mi_bonus_std','mi_conditional_entropy_per_bit',
           'mi_mixture_entropy_per_bit','mi_bank_size')


@torch.no_grad()
def specialization_bonus(behavior,X,U_gen):
    if X.ndim!=2 or not len(X) or X.shape[1]<1 or len(U_gen)!=len(X):
        raise ValueError('Specialization requires a nonempty population and one generation latent per row')
    B,n=X.shape
    ell=behavior.log_prob_matrix(X,U_gen).double()
    if ell.shape!=(B,B):
        raise ValueError('Specialization likelihood matrix must have shape [B,B]')
    if not torch.isfinite(ell).all():
        raise FloatingPointError('Nonfinite specialization likelihoods')
    own=ell.diagonal()
    mixture=torch.logsumexp(ell,dim=1)-math.log(B)
    bonus=own-mixture
    return bonus.detach(),{
        'mi_bonus_mean':bonus.mean().item(),
        'mi_bonus_std':bonus.std(unbiased=False).item(),
        'mi_conditional_entropy_per_bit':(-own.mean()/n).item(),
        'mi_mixture_entropy_per_bit':(-mixture.mean()/n).item(),
        'mi_bank_size':B}
