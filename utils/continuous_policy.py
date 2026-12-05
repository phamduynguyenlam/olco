"""Fixed-order autoregressive policy with Gaussian latent conditioning."""
import math
import torch
from torch import nn

from .categorical import mix_categorical_logits
from .masked_network import MaskedConditionalNetwork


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

    def action_logits(self, X, U):
        if X.shape != (len(U),self.dimension) or U.shape != (len(X),self.latent_dim):
            raise ValueError('Incompatible continuous solution/latent shapes')
        if self.action_sizes is not None:
            if X.dtype!=torch.long or ((X<0)|(X>=self.valid_actions.sum(-1))).any():
                raise ValueError('Solution includes an invalid categorical action')
        elif not ((X==0)|(X==1)).all():
            raise ValueError('continuous-ar requires binary solutions')
        variables = torch.arange(self.dimension,device=X.device).expand(len(X),-1)
        prefix = torch.ones(self.dimension,self.dimension,device=X.device,dtype=torch.bool).tril(-1)
        return self._logits(X,U[:,None,:],prefix.expand(len(X),-1,-1),variables)

    @torch.no_grad()
    def sample(self, U, return_action_log_probs=False, *, generator=None):
        if U.ndim != 2 or U.shape[1] != self.latent_dim:
            raise ValueError('Expected Gaussian latents [B,latent_dim]')
        X = torch.zeros(len(U),self.dimension,dtype=torch.long,device=U.device)
        logs = []
        prefix = torch.zeros_like(X,dtype=torch.bool)
        uniforms = None
        if generator is not None:
            uniforms = torch.rand(X.shape,device=generator.device,dtype=U.dtype,generator=generator).to(X.device)
        for j in range(self.dimension):
            variables = torch.full((len(U),),j,device=U.device,dtype=torch.long)
            logits = self._logits(X,U,prefix,variables,variable_index=j)
            if uniforms is None:
                bits = torch.distributions.Categorical(logits=logits).sample()
            elif self.action_sizes is not None:
                cdf = logits.softmax(-1).cumsum(-1)
                bits = ((uniforms[:,j,None]>=cdf).sum(-1)
                        .minimum(self.valid_actions[variables].sum(-1)-1))
            else:
                bits = (uniforms[:,j]>=logits.softmax(-1)[:,0]).long()
            X[:,j] = bits
            if return_action_log_probs:
                logs.append(logits.log_softmax(-1).gather(1,bits[:,None]).squeeze(1))
            prefix[:,j] = True
        return (X,torch.stack(logs,1)) if return_action_log_probs else X

    def log_prob(self, X, Z):
        """Paired joint log-likelihoods, indexed by solution row."""
        logs = self.action_logits(X,Z).log_softmax(-1)
        return logs.gather(-1,X.long().unsqueeze(-1)).squeeze(-1).sum(-1,dtype=torch.float64)

    def parameter_counts(self):
        return {'backbone':sum(p.numel() for p in self.backbone.parameters()),
                'latent':0 if self.latent_weight is None else self.latent_weight.numel(),
                'total':sum(p.numel() for p in self.parameters())}
