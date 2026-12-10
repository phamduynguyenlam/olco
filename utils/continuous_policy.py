"""Autoregressive policy with Gaussian latent conditioning."""
import math
import torch
from torch import nn

from .categorical import mix_categorical_logits
from .masked_network import MaskedConditionalNetwork


class ContinuousARPolicy(nn.Module):
    input_encoding = 'masked-onehot+visibility+target-embedding+linear-latent'
    combiner_type = 'per-variable-prefix-mlp+variable-linear-latent'

    def __init__(self, dimension, latent_dim=16, hidden=64, layers=2, embedding_dim=16,
                 *, uniform_mix=0., conditioning_seed=0, action_sizes=None, random_order=False):
        super().__init__()
        self.dimension, self.latent_dim = dimension, latent_dim
        # random_order: each row carries n order keys after its latent; the generation order is
        # argsort(keys), so N(0, I) keys give a uniformly random permutation per row (RL-EDA style).
        self.random_order = bool(random_order)
        self.conditioning_dim = latent_dim+(dimension if self.random_order else 0)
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

    def _split(self, U):
        """Latent part and per-row order keys (None for the fixed natural order)."""
        if not self.random_order:
            return U,None
        return U[:,:self.latent_dim],U[:,self.latent_dim:]

    def action_logits(self, X, U):
        """Score target variables in their original columns under each row's order."""
        if X.shape != (len(U),self.dimension) or U.shape != (len(X),self.conditioning_dim):
            raise ValueError('Incompatible continuous solution/latent shapes')
        if self.action_sizes is not None:
            if X.dtype!=torch.long or ((X<0)|(X>=self.valid_actions.sum(-1))).any():
                raise ValueError('Solution includes an invalid categorical action')
        elif not ((X==0)|(X==1)).all():
            raise ValueError('continuous-ar requires binary solutions')
        U,keys = self._split(U)
        natural = torch.arange(self.dimension,device=X.device)
        variables = natural.expand(len(X),-1)
        if keys is None:
            prefix = (natural[None,:]<natural[:,None]).expand(len(X),-1,-1)
        else:
            # Target j sees variable v when v comes earlier in the row's order.
            rank = keys.argsort(-1).argsort(-1)
            prefix = rank[:,None,:]<rank[:,:,None]
        return self._logits(X,U[:,None,:],prefix,variables)

    @torch.no_grad()
    def sample(self, U, return_action_log_probs=False, *, generator=None):
        if U.ndim != 2 or U.shape[1] != self.conditioning_dim:
            raise ValueError('Expected Gaussian latents [B,latent_dim] (plus n order keys with random order)')
        U,keys = self._split(U)
        X = torch.zeros(len(U),self.dimension,dtype=torch.long,device=U.device)
        logs = []
        prefix = torch.zeros_like(X,dtype=torch.bool)
        order = keys.argsort(-1) if keys is not None else None
        rows = torch.arange(len(U),device=U.device)
        for j in range(self.dimension):
            if order is None:
                variables = torch.full((len(U),),j,device=U.device,dtype=torch.long)
                logits = self._logits(X,U,prefix,variables,variable_index=j)
            else:
                variables = order[:,j]
                logits = self._logits(X,U,prefix,variables,variable_index=variables)
            bits = (torch.distributions.Categorical(logits=logits).sample() if generator is None
                    else torch.multinomial(logits.softmax(-1),1,generator=generator).squeeze(-1))
            X[rows,variables] = bits
            if return_action_log_probs:
                logs.append(logits.log_softmax(-1).gather(1,bits[:,None]).squeeze(1))
            prefix[rows,variables] = True
        if not return_action_log_probs:
            return X
        logs = torch.stack(logs,1)
        # Steps follow each row's order; report them in variable columns.
        return X,(logs if order is None else torch.empty_like(logs).scatter_(1,order,logs))

    def log_prob(self, X, Z):
        """Paired joint log-likelihoods, indexed by solution row."""
        logs = self.action_logits(X,Z).log_softmax(-1)
        return logs.gather(-1,X.long().unsqueeze(-1)).squeeze(-1).sum(-1,dtype=torch.float64)

    def parameter_counts(self):
        return {'backbone':sum(p.numel() for p in self.backbone.parameters()),
                'latent':0 if self.latent_weight is None else self.latent_weight.numel(),
                'total':sum(p.numel() for p in self.parameters())}
