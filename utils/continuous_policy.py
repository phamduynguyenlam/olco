"""Autoregressive policy with Gaussian latent conditioning."""
import math
import torch
from torch import nn

from .categorical import mix_categorical_logits
from .masked_network import MaskedConditionalNetwork


def sample_orders(count, dimension, generator, device):
    """Draw independent uniform permutations, one per solution row."""
    return torch.stack([torch.randperm(dimension,generator=generator) for _ in range(count)]).to(device)


class ContinuousARPolicy(nn.Module):
    input_encoding = 'masked-onehot+visibility+target-embedding+linear-latent'
    combiner_type = 'per-variable-prefix-mlp+variable-linear-latent'

    def __init__(self, dimension, latent_dim=16, hidden=64, layers=2, embedding_dim=16,
                 *, uniform_mix=0., conditioning_seed=0, action_sizes=None):
        super().__init__()
        self.dimension, self.latent_dim = dimension, latent_dim
        self.action_sizes = tuple(action_sizes) if action_sizes is not None else None
        if self.action_sizes is not None and (len(self.action_sizes)!=dimension or min(self.action_sizes)<2):
            raise ValueError('Expected one action cardinality >= 2 per variable')
        if not 0<=uniform_mix<1:
            raise ValueError('Continuous uniform mixture must be in [0,1)')
        self.alphabet_size = max(self.action_sizes) if self.action_sizes is not None else 2
        self.uniform_mix = uniform_mix
        self.backbone = MaskedConditionalNetwork(dimension,self.alphabet_size,hidden,layers,embedding_dim)
        if self.action_sizes is not None:
            mask = torch.arange(self.alphabet_size) < torch.tensor(self.action_sizes)[:,None]
            self.register_buffer('valid_actions',mask,persistent=False)
        weight_shape = ((dimension,latent_dim) if self.action_sizes is None
                        else (dimension,self.alphabet_size,latent_dim))
        latent_rng = torch.Generator().manual_seed(conditioning_seed+1000000007)
        self.latent_weight = (nn.Parameter(torch.empty(weight_shape).normal_(std=.01,generator=latent_rng))
                              if latent_dim else None)

    def latent_parameters(self):
        return () if self.latent_weight is None else (self.latent_weight,)

    def _logits(self, X, U, visibility, variables, variable_index=None):
        raw = self.backbone(X,visibility,variables,variable_index=variable_index)
        if self.action_sizes is None:
            latent = 0 if self.latent_weight is None else (self.latent_weight[variables]*U).sum(-1)
            bit_logit = raw[...,1]-raw[...,0]+latent
            return mix_categorical_logits(torch.stack((torch.zeros_like(bit_logit),bit_logit),-1),self.uniform_mix)
        if self.latent_weight is not None:
            raw = raw+(self.latent_weight[variables]*U.unsqueeze(-2)).sum(-1)
        valid = self.valid_actions[variables]
        logs = raw.masked_fill(~valid,-torch.inf).log_softmax(-1)
        if self.uniform_mix:
            uniform_mass = math.log(self.uniform_mix)-valid.sum(-1,keepdim=True).to(raw.dtype).log()
            # Avoid logaddexp(-inf, -inf), whose gradient is undefined.
            logs = torch.logaddexp(logs.masked_fill(~valid,0.)+math.log1p(-self.uniform_mix),uniform_mass)
        return logs.masked_fill(~valid,-torch.inf)

    def action_logits(self, X, U, *, order=None, targets=None):
        """Score target variables in their original columns under each row's order."""
        if X.shape != (len(U),self.dimension) or U.shape != (len(X),self.latent_dim):
            raise ValueError('Incompatible continuous solution/latent shapes')
        if self.action_sizes is not None:
            if X.dtype!=torch.long or ((X<0)|(X>=self.valid_actions.sum(-1))).any():
                raise ValueError('Solution includes an invalid categorical action')
        elif not ((X==0)|(X==1)).all():
            raise ValueError('continuous-ar requires binary solutions')
        natural = torch.arange(self.dimension,device=X.device)
        selected = natural if targets is None else targets
        variables = selected.expand(len(X),-1)
        if order is None:
            prefix = (natural[None,:]<selected[:,None]).expand(len(X),-1,-1)
        else:
            self._check_order(order,len(X),X.device)
            ranks = order.argsort(dim=1)
            target_ranks = ranks if targets is None else ranks[:,targets]
            prefix = ranks[:,None,:]<target_ranks[:,:,None]
        return self._logits(X,U[:,None,:],prefix,variables,variable_index=targets)

    def _check_order(self, order, count, device):
        if order.shape!=(count,self.dimension) or order.device!=device or order.dtype!=torch.long:
            raise ValueError('Expected one permutation per solution on the policy device')

    @torch.no_grad()
    def sample(self, U, return_action_log_probs=False, *, generator=None, order=None):
        if U.ndim != 2 or U.shape[1] != self.latent_dim:
            raise ValueError('Expected Gaussian latents [B,latent_dim]')
        X = torch.zeros(len(U),self.dimension,dtype=torch.long,device=U.device)
        logs = []
        prefix = torch.zeros_like(X,dtype=torch.bool)
        if order is not None:
            self._check_order(order,len(U),U.device)
            rows = torch.arange(len(U),device=U.device)
        for j in range(self.dimension):
            if order is None:
                variables = torch.full((len(U),),j,device=U.device,dtype=torch.long)
                index = (slice(None),j)
            else:
                variables = order[:,j]
                index = (rows,variables)
            logits = self._logits(X,U,prefix,variables,variable_index=j if order is None else variables)
            bits = (torch.distributions.Categorical(logits=logits).sample() if generator is None
                    else torch.multinomial(logits.softmax(-1),1,generator=generator).squeeze(-1))
            X[index] = bits
            if return_action_log_probs:
                logs.append(logits.log_softmax(-1).gather(1,bits[:,None]).squeeze(1))
            prefix[index] = True
        if not return_action_log_probs:
            return X
        observed = torch.stack(logs,1)
        return X,observed if order is None else observed.gather(1,order.argsort(dim=1))

    def log_prob(self, X, Z, *, order=None):
        """Paired joint log-likelihoods, indexed by solution row."""
        logs = self.action_logits(X,Z,order=order).log_softmax(-1)
        return logs.gather(-1,X.long().unsqueeze(-1)).squeeze(-1).sum(-1,dtype=torch.float64)

    def parameter_counts(self):
        return {'backbone':sum(p.numel() for p in self.backbone.parameters()),
                'latent':0 if self.latent_weight is None else self.latent_weight.numel(),
                'total':sum(p.numel() for p in self.parameters())}
