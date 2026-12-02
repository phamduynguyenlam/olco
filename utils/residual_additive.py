"""Rao–Blackwellized Bernoulli geometry and residual additive directions."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from .masked_network import MaskedConditionalNetwork


RESIDUAL_FIELDS = (
    'residual_phase','residual_geometry_samples','residual_kl_samples','residual_archive_size',
    'residual_ridge','residual_alpha','residual_noise','residual_dep_norm','residual_marg_norm',
    'residual_projection_error','residual_geometry_rank','residual_step','residual_backtracks',
    'residual_quadratic_kl','residual_accepted',
)


class ResidualARPolicy(nn.Module):
    policy_arch = 'residual-ar'
    alphabet_size = 2

    def __init__(self, dimension, hidden, layers, embedding_dim):
        super().__init__()
        self.dimension = dimension
        self.backbone = MaskedConditionalNetwork(dimension,2,hidden,layers,embedding_dim,output_size=1)
        self.register_buffer('variables',torch.arange(dimension),persistent=False)
        self.register_buffer('prefix',torch.ones(dimension,dimension,dtype=torch.bool).tril(-1),persistent=False)

    def _features(self,X):
        return self.backbone.input_features(X,self.prefix.expand(len(X),-1,-1),
                                            self.variables.expand(len(X),-1))

    def logits(self,X):
        return self.backbone.net(self._features(X)).squeeze(-1)

    @torch.no_grad()
    def sample(self, count, *, generator=None):
        device = self.variables.device
        draw_device = device if generator is None else generator.device
        uniforms = torch.rand(count,self.dimension,device=draw_device,generator=generator).to(device)
        X = torch.zeros(count,self.dimension,device=device,dtype=torch.long)
        for j in range(self.dimension):
            logits = self.backbone(X,self.prefix[j].expand(count,-1),self.variables[j].expand(count))
            X[:,j] = uniforms[:,j]<logits.squeeze(-1).sigmoid()
        return X

    def parameter_counts(self):
        return {'total':sum(parameter.numel() for parameter in self.parameters())}

    @torch.no_grad()
    def derivative_factors(self,X):
        """Per-token logit derivatives in factored form for the shared Linear/Tanh MLP."""
        hidden = self._features(X)
        affine = self.backbone.net[::2]
        inputs = []
        for layer in affine[:-1]:
            inputs.append(hidden)
            hidden = layer(hidden).tanh()
        inputs.append(hidden)
        logits = affine[-1](hidden)
        deltas = [torch.ones_like(logits)]
        for index in range(len(affine)-2,-1,-1):
            deltas.append((deltas[-1]@affine[index+1].weight)*(1-inputs[index+1].square()))
        deltas.reverse()
        embedding_width = self.backbone.variable_embedding.embedding_dim
        embedding_grad = deltas[0]@affine[0].weight[:,-embedding_width:]
        return logits.squeeze(-1),embedding_grad,zip(inputs,deltas)


def _dense_derivatives(inputs,deltas):
    # Block weight rows to avoid materializing a batch-by-token-by-policy tensor.
    limit = 2**23 if inputs.is_cuda else 2**20
    block = max(1,limit//inputs.numel())
    for start in range(0,deltas.shape[-1],block):
        yield (deltas[...,start:start+block,None]*inputs.unsqueeze(-2)).flatten(-2)
    yield deltas


@torch.no_grad()
def score_matrix(policy,X):
    logits,embedding,layers = policy.derivative_factors(X)
    residual = X-logits.sigmoid()
    scores = [(embedding*residual.unsqueeze(-1)).flatten(1)]
    for inputs,deltas in layers:
        scores.extend(torch.einsum('bn,bnp->bp',residual,jac) for jac in _dense_derivatives(inputs,deltas))
    return torch.cat(scores,dim=1).double()


@torch.no_grad()
def geometry_batch(policy,X,center):
    """Return sums of RB Jacobian rows, diagonal Fisher and marginal probabilities."""
    logits,embedding,layers = policy.derivative_factors(X)
    p = logits.sigmoid()
    variance = p*(1-p)
    residual = X-p
    centered = p-center.to(p)
    n = policy.dimension
    embedding_score = embedding*residual.unsqueeze(-1)
    by_variable = torch.einsum('bj,bke->jke',centered,embedding_score)
    by_variable.mul_(policy.prefix.unsqueeze(-1))
    ids = policy.variables
    by_variable[ids,ids] = (embedding*variance.unsqueeze(-1)).sum(0)
    jacobians = [by_variable.reshape(n,-1).double()]
    fishers = [(embedding.square()*variance.unsqueeze(-1)).sum(0).flatten().double()]
    for inputs,deltas in layers:
        for derivative in _dense_derivatives(inputs,deltas):
            jacobian = torch.einsum('bn,bnp->np',variance,derivative)
            prefix = (derivative[:,:-1]*residual[:,:-1,None]).cumsum(dim=1)
            jacobian[1:] += torch.einsum('bn,bnp->np',centered[:,1:],prefix)
            jacobians.append(jacobian.double())
            fishers.append(torch.einsum('bn,bnp->p',variance,derivative.square()).double())
    return torch.cat(jacobians,dim=1),torch.cat(fishers),p.sum(0,dtype=torch.double)


@dataclass
class Geometry:
    jacobian: torch.Tensor
    diagonal: torch.Tensor
    basis: torch.Tensor

    @classmethod
    def build(cls,jacobian,diagonal):
        whitened = jacobian*diagonal.rsqrt()
        eigenvalues,eigenvectors = torch.linalg.eigh(whitened@whitened.T)
        threshold = eigenvalues[-1].clamp_min(0)*len(eigenvalues)*torch.finfo(eigenvalues.dtype).eps
        retained = eigenvalues>threshold
        basis = (whitened.T@eigenvectors[:,retained])*eigenvalues[retained].rsqrt()
        return cls(jacobian,diagonal,basis)

    def dependency(self,scores):
        whitened = scores*self.diagonal.rsqrt()
        return (whitened-(whitened@self.basis)@self.basis.T)*self.diagonal.rsqrt()

    def marginal(self,scores):
        whitened = scores*self.diagonal.rsqrt()
        return ((whitened@self.basis)@self.basis.T)*self.diagonal.rsqrt()

    def norm_squared(self,direction):
        return (direction.square()*self.diagonal).sum(-1)


def fit_additive(X,rewards,weights):
    """Age-ordered validation with a fixed grid and an unpenalized intercept."""
    def fit(x,y,w,ridge):
        if not w.sum()>0:
            return torch.cat((y.mean().reshape(1),x.new_zeros(x.shape[1])))
        design = torch.cat((x.new_ones(len(x),1),x),dim=1)
        weighted = design.T*w
        gram = weighted@design
        gram.diagonal()[1:].add_(ridge)
        return torch.linalg.solve(gram,weighted@y)

    if len(X)<2:
        return fit(X,rewards,weights,1.),1.
    split = max(1,int(len(X)*.8))
    validation_weights = weights[split:]
    if not validation_weights.sum()>0:
        return fit(X,rewards,weights,1.),1.
    best_error,ridge = math.inf,1.
    for candidate in (.01,.1,1.,10.):
        parameters = fit(X[:split],rewards[:split],weights[:split],candidate)
        delta = rewards[split:]-parameters[0]-X[split:]@parameters[1:]
        error = (validation_weights*delta.square()).sum().item()
        if error<best_error:
            best_error,ridge = error,candidate
    return fit(X,rewards,weights,ridge),ridge


def residual_direction(geometry,scores,residual,coefficients,kappa,preconditioned=False):
    projected = geometry.dependency(scores)
    samples = residual[:,None]*projected
    dependency = samples.mean(0)
    signal = geometry.norm_squared(dependency)
    noise = (geometry.norm_squared(samples-dependency).sum()/(len(scores)*(len(scores)-1))
             if len(scores)>1 else None)
    alpha = ((signal-noise).clamp_min(0)/(signal+1e-12)).item() if noise is not None else 0.
    all_gradient = residual@scores/len(scores)+coefficients@geometry.jacobian
    marginal = geometry.marginal(all_gradient)
    if preconditioned:
        alpha,kappa = 1.,1.
    return marginal+kappa*alpha*dependency, {
        'residual_alpha':alpha,'residual_noise':noise.item() if noise is not None else None,
        'residual_dep_norm':signal.sqrt().item(),
        'residual_marg_norm':geometry.norm_squared(marginal).sqrt().item(),
        'residual_projection_error':(geometry.jacobian@dependency).abs().max().item(),
        'residual_geometry_rank':geometry.basis.shape[1],
    }
