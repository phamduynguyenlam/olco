"""Binary AR policy with Gaussian latent and optional per-solution permutation."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .masked_network import MaskedConditionalNetwork
from .posterior_ppo import mix_categorical_logits


class ContinuousARPolicy(nn.Module):
    policy_arch = 'continuous-ar'
    input_encoding = 'masked-onehot+visibility+target-embedding+linear-latent'
    combiner_type = 'shared-prefix-mlp+variable-linear-latent'

    def __init__(self, dimension, latent_dim=16, hidden=64, layers=2,
                 embedding_dim=16, likelihood_chunk_size=128, probability_floor=0., uniform_mix=0.):
        super().__init__()
        self.dimension, self.latent_dim = dimension, latent_dim
        self.alphabet_size = 2
        self.likelihood_chunk_size = likelihood_chunk_size
        if not math.isfinite(probability_floor) or not 0 <= probability_floor < .5:
            raise ValueError('probability_floor must be finite and in [0,0.5)')
        self.probability_floor = probability_floor
        if not 0<=uniform_mix<1 or (uniform_mix and probability_floor):
            raise ValueError('Continuous uniform mixture must be in [0,1) and separate from the hard floor')
        self.uniform_mix = uniform_mix
        self.backbone = MaskedConditionalNetwork(dimension,2,hidden,layers,embedding_dim)
        self.latent_weight = nn.Parameter(torch.empty(dimension,latent_dim).normal_(std=.01))

    def _logits(self, X, U, visibility, variables):
        raw = self.backbone(X,visibility,variables)
        latent = (self.latent_weight[variables]*U).sum(-1)
        bit_logit = raw[...,1]-raw[...,0]+latent
        if self.probability_floor:
            # Same hard thresholds (including zero boundary gradients) as
            # RL-EDA. Return normalized log probabilities as categorical logits
            # so rollout, teacher forcing, KL and bank scoring share this path.
            p = bit_logit.sigmoid()
            p = F.threshold(p,self.probability_floor,self.probability_floor)
            p = -F.threshold(-p,-1+self.probability_floor,-1+self.probability_floor)
            return torch.stack((torch.log1p(-p),p.log()),-1)
        return mix_categorical_logits(torch.stack((torch.zeros_like(bit_logit),bit_logit),-1),self.uniform_mix)

    def _validate_orders(self, orders, batch_size, device):
        if orders.shape != (batch_size,self.dimension) or orders.device != device or orders.dtype != torch.long:
            raise ValueError('Expected permutation indices [B,n] on the solution device')
        if not torch.equal(orders.sort(-1).values,torch.arange(self.dimension,device=device).expand(batch_size,-1)):
            raise ValueError('Each order must be a permutation of 0,...,n-1')

    def action_logits(self, X, U, orders=None):
        if X.shape != (len(U),self.dimension) or U.shape != (len(X),self.latent_dim):
            raise ValueError('Incompatible continuous solution/latent shapes')
        if not ((X==0)|(X==1)).all():
            raise ValueError('continuous-ar requires binary solutions')
        variables = torch.arange(self.dimension,device=X.device).expand(len(X),-1)
        if orders is None:
            prefix = torch.ones(self.dimension,self.dimension,device=X.device,dtype=torch.bool).tril(-1)
            prefix = prefix.expand(len(X),-1,-1)
        else:
            self._validate_orders(orders,len(X),X.device)
            positions = orders.argsort(-1)
            # Output remains indexed by variable, not by generation step.
            prefix = positions[:,None,:] < positions[:,:,None]
        return self._logits(X,U[:,None,:],prefix,variables)

    @torch.no_grad()
    def sample(self, U, return_action_log_probs=False, orders=None):
        if U.ndim != 2 or U.shape[1] != self.latent_dim:
            raise ValueError('Expected Gaussian latents [B,latent_dim]')
        X = torch.zeros(len(U),self.dimension,dtype=torch.long,device=U.device)
        if orders is not None:
            self._validate_orders(orders,len(U),U.device)
        logs = []
        ordered_logs = torch.empty_like(X,dtype=U.dtype) if orders is not None else None
        prefix = torch.zeros_like(X,dtype=torch.bool)
        for j in range(self.dimension):
            variables = (torch.full((len(U),),j,device=U.device,dtype=torch.long)
                         if orders is None else orders[:,j])
            logits = self._logits(X,U,prefix,variables)
            bits = torch.distributions.Categorical(logits=logits).sample()
            X.scatter_(1,variables[:,None],bits[:,None])
            observed = logits.log_softmax(-1).gather(1,bits[:,None]).squeeze(1)
            if orders is None:
                logs.append(observed)
            else:
                ordered_logs.scatter_(1,variables[:,None],observed[:,None])
            prefix.scatter_(1,variables[:,None],True)
        return (X,torch.stack(logs,1) if orders is None else ordered_logs) if return_action_log_probs else X

    def log_prob(self, X, Z):
        """Paired joint log-likelihoods, indexed by solution row."""
        logs = self.action_logits(X,Z).log_softmax(-1)
        return logs.gather(-1,X.long().unsqueeze(-1)).squeeze(-1).sum(-1,dtype=torch.float64)

    def log_prob_matrix(self, X, U_bank):
        """Joint solution log probabilities [B,M], summed over bits."""
        B, M = len(X),len(U_bank)
        chunks = []
        for start in range(0,B*M,self.likelihood_chunk_size):
            ids = torch.arange(start,min(start+self.likelihood_chunk_size,B*M),device=X.device)
            x = X[ids//M]
            all_log = self.action_logits(x,U_bank[ids%M]).log_softmax(-1)
            chunks.append(all_log.gather(-1,x.long().unsqueeze(-1)).squeeze(-1).sum(-1))
        return torch.cat(chunks).reshape(B,M)

    def parameter_counts(self):
        return {'backbone':sum(p.numel() for p in self.backbone.parameters()),
                'latent':self.latent_weight.numel(), 'total':sum(p.numel() for p in self.parameters())}
