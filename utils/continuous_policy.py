"""AR policy with Gaussian latent and optional per-solution permutation."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .masked_network import MaskedConditionalNetwork
from .categorical import mix_categorical_logits


class ContinuousARPolicy(nn.Module):
    policy_arch = 'continuous-ar'
    input_encoding = 'masked-onehot+visibility+target-embedding+linear-latent'
    combiner_type = 'per-variable-prefix-mlp+variable-linear-latent'

    def __init__(self, dimension, latent_dim=16, hidden=64, layers=2,
                 embedding_dim=16, likelihood_chunk_size=128, probability_floor=0., uniform_mix=0.,
                 *, latent_conditioning='linear', latent_interaction_rank=4, conditioning_seed=0,
                 action_sizes=None, isolated_latent_init=False):
        super().__init__()
        self.dimension, self.latent_dim = dimension, latent_dim
        self.action_sizes = tuple(action_sizes) if action_sizes is not None else None
        if self.action_sizes is not None and (len(self.action_sizes)!=dimension or min(self.action_sizes)<2):
            raise ValueError('Expected one action cardinality >= 2 per variable')
        self.alphabet_size = max(self.action_sizes) if self.action_sizes is not None else 2
        self.likelihood_chunk_size = likelihood_chunk_size
        if not math.isfinite(probability_floor) or not 0 <= probability_floor < .5:
            raise ValueError('probability_floor must be finite and in [0,0.5)')
        self.probability_floor = probability_floor
        if not 0<=uniform_mix<1 or (uniform_mix and probability_floor):
            raise ValueError('Continuous uniform mixture must be in [0,1) and separate from the hard floor')
        self.uniform_mix = uniform_mix
        self.backbone = MaskedConditionalNetwork(dimension,self.alphabet_size,hidden,layers,embedding_dim)
        if latent_conditioning not in ('linear','bilinear') or latent_interaction_rank<1:
            raise ValueError('Invalid latent conditioning or interaction rank')
        if latent_dim==0 and latent_conditioning!='linear':
            raise ValueError('Bilinear conditioning requires a nonempty latent')
        if self.action_sizes is not None and (latent_conditioning!='linear' or probability_floor):
            raise ValueError('Mixed categorical actions require linear conditioning and no hard floor')
        if self.action_sizes is not None:
            mask = torch.arange(self.alphabet_size) < torch.tensor(self.action_sizes)[:,None]
            self.register_buffer('valid_actions',mask,persistent=False)
        weight_shape = ((dimension,latent_dim) if self.action_sizes is None
                        else (dimension,self.alphabet_size,latent_dim))
        latent_rng = torch.Generator().manual_seed(conditioning_seed+1000000007) if isolated_latent_init else None
        self.latent_weight = (nn.Parameter(torch.empty(weight_shape).normal_(std=.01,generator=latent_rng))
                              if latent_dim else None)
        self.latent_conditioning = latent_conditioning
        self.latent_interaction_rank = latent_interaction_rank
        if latent_conditioning=='bilinear':
            rank = latent_interaction_rank
            generator = torch.Generator(device=self.latent_weight.device)
            generator.manual_seed((conditioning_seed+1000000007)%(2**63-1))
            self.latent_interaction = nn.Parameter(self.latent_weight.new_zeros(dimension,rank,latent_dim))
            self.context_projection = nn.Parameter(
                self.latent_weight.new_empty(rank,hidden).normal_(std=hidden**-.5,generator=generator))
            self.combiner_type += '+bilinear-adapter'
            self.input_encoding = 'masked-onehot+visibility+target-embedding+bilinear-latent'

    def latent_parameters(self):
        if self.latent_conditioning=='bilinear':
            return self.latent_weight,self.latent_interaction,self.context_projection
        return () if self.latent_weight is None else (self.latent_weight,)

    def _bit_logits(self, X, U, visibility, variables, variable_index=None):
        latent = 0 if self.latent_weight is None else (self.latent_weight[variables]*U).sum(-1)
        if self.latent_conditioning=='bilinear':
            raw,hidden = self.backbone(X,visibility,variables,return_hidden=True,variable_index=variable_index)
            if visibility.ndim==3:
                # Teacher forcing is indexed by natural variable ID for every row.
                projected = torch.einsum('nrd,bd->bnr',self.latent_interaction,U[:,0])
            else:
                projected = (self.latent_interaction[variables]@U.unsqueeze(-1)).squeeze(-1)
            interaction = (projected*F.linear(hidden,self.context_projection)).sum(-1)
            latent = latent+interaction/math.sqrt(self.latent_interaction_rank)
        else:
            raw = self.backbone(X,visibility,variables,variable_index=variable_index)
        return raw[...,1]-raw[...,0]+latent

    def _logits(self, X, U, visibility, variables, variable_index=None):
        if self.action_sizes is not None:
            raw = self.backbone(X,visibility,variables,variable_index=variable_index)
            if self.latent_weight is not None:
                raw = raw+(self.latent_weight[variables]*U.unsqueeze(-2)).sum(-1)
            valid = self.valid_actions[variables]
            logs = raw.masked_fill(~valid,-torch.inf).log_softmax(-1)
            if self.uniform_mix:
                uniform_mass = math.log(self.uniform_mix)-valid.sum(-1,keepdim=True).to(raw.dtype).log()
                # Avoid logaddexp(-inf, -inf), whose gradient is undefined.
                logs = torch.logaddexp(logs.masked_fill(~valid,0.)+math.log1p(-self.uniform_mix),uniform_mass)
            return logs.masked_fill(~valid,-torch.inf)
        return self._categorical_logits(self._bit_logits(X,U,visibility,variables,variable_index))

    def _categorical_logits(self, bit_logit):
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
        prefix,variables = self._action_context(X,U,orders)
        return self._logits(X,U[:,None,:],prefix,variables)

    def _natural_prefix(self, X):
        prefix = torch.ones(self.dimension,self.dimension,device=X.device,dtype=torch.bool).tril(-1)
        return prefix.expand(len(X),-1,-1)

    def _action_context(self, X, U, orders=None):
        if X.shape != (len(U),self.dimension) or U.shape != (len(X),self.latent_dim):
            raise ValueError('Incompatible continuous solution/latent shapes')
        if self.action_sizes is not None:
            if X.dtype!=torch.long or ((X<0)|(X>=self.valid_actions.sum(-1))).any():
                raise ValueError('Solution includes an invalid categorical action')
        elif not ((X==0)|(X==1)).all():
            raise ValueError('continuous-ar requires binary solutions')
        variables = torch.arange(self.dimension,device=X.device).expand(len(X),-1)
        if orders is None:
            prefix = self._natural_prefix(X)
        else:
            self._validate_orders(orders,len(X),X.device)
            positions = orders.argsort(-1)
            # Output remains indexed by variable, not by generation step.
            prefix = positions[:,None,:] < positions[:,:,None]
        return prefix,variables

    def _action_bit_logits(self, X, U, orders=None):
        prefix,variables = self._action_context(X,U,orders)
        return self._bit_logits(X,U[:,None,:],prefix,variables)

    @torch.no_grad()
    def latent_context_sensitivity(self, X, Z):
        """Mean over variables of the prefix-wise std of a raw logit contrast."""
        if Z.shape!=(2,self.latent_dim):
            raise ValueError('Expected one latent pair for the prefix panel')
        if self.latent_conditioning=='linear':
            return 0.
        # The backbone cancels in the contrast; the linear bias is constant across prefixes.
        variables = torch.arange(self.dimension,device=X.device).expand(len(X),-1)
        _,hidden = self.backbone(X,self._natural_prefix(X),variables,return_hidden=True)
        projected = self.latent_interaction@(Z[0]-Z[1])
        contrast = (F.linear(hidden,self.context_projection)*projected).sum(-1)
        return contrast.double().std(dim=0,unbiased=False).mean().item()/math.sqrt(self.latent_interaction_rank)

    @torch.no_grad()
    def sample(self, U, return_action_log_probs=False, orders=None, *, generator=None):
        if U.ndim != 2 or U.shape[1] != self.latent_dim:
            raise ValueError('Expected Gaussian latents [B,latent_dim]')
        X = torch.zeros(len(U),self.dimension,dtype=torch.long,device=U.device)
        if orders is not None:
            self._validate_orders(orders,len(U),U.device)
        logs = []
        ordered_logs = torch.empty_like(X,dtype=U.dtype) if orders is not None else None
        prefix = torch.zeros_like(X,dtype=torch.bool)
        uniforms = None
        if generator is not None:
            uniforms = torch.rand(X.shape,device=generator.device,dtype=U.dtype,generator=generator).to(X.device)
        for j in range(self.dimension):
            variables = (torch.full((len(U),),j,device=U.device,dtype=torch.long)
                         if orders is None else orders[:,j])
            logits = self._logits(X,U,prefix,variables,variable_index=j if orders is None else None)
            if uniforms is None:
                bits = torch.distributions.Categorical(logits=logits).sample()
            elif self.action_sizes is not None:
                cdf = logits.softmax(-1).cumsum(-1)
                bits = ((uniforms[:,j,None]>=cdf).sum(-1)
                        .minimum(self.valid_actions[variables].sum(-1)-1))
            else:
                bits = (uniforms[:,j]>=logits.softmax(-1)[:,0]).long()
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
                'latent':0 if self.latent_weight is None else self.latent_weight.numel(),
                **({'latent_adapter':self.latent_interaction.numel()+self.context_projection.numel()}
                   if self.latent_conditioning=='bilinear' else {}),
                'total':sum(p.numel() for p in self.parameters())}
