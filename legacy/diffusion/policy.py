"""Monotone masked categorical diffusion with an explicit reveal trajectory."""
import math
from numbers import Integral

import torch
from torch import nn
from utils.categorical import mix_categorical_logits


class MaskedDiffusionPolicy(nn.Module):
    policy_arch = 'masked-diffusion'

    def __init__(self, dimension, alphabet_size=2, steps=16, hidden=128, layers=3,
                 heads=4, ffn_dim=256, uniform_mix=0., likelihood_chunk_size=128):
        super().__init__()
        if min(dimension,alphabet_size,steps,hidden,layers,heads,ffn_dim)<1 or hidden%heads:
            raise ValueError('Invalid masked diffusion model dimensions or attention heads')
        self.dimension = dimension
        self.alphabet_size = alphabet_size
        self.steps = steps
        self.likelihood_chunk_size = likelihood_chunk_size
        self.mask_token = alphabet_size
        if not 0<=uniform_mix<1:
            raise ValueError('Diffusion uniform mixture must be in [0,1)')
        self.uniform_mix = uniform_mix
        self.token_embedding = nn.Embedding(alphabet_size+1,hidden)
        self.variable_embedding = nn.Embedding(dimension,hidden)
        self.time_embedding = nn.Linear(1,hidden)
        layer = nn.TransformerEncoderLayer(hidden,heads,ffn_dim,dropout=0.,batch_first=True)
        self.encoder = nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.head = nn.Linear(hidden,alphabet_size)
        self.denoiser_forwards = 0

    def denoise_logits(self, state, step):
        """Predict in parallel from a pre-reveal state and a scalar or batched step."""
        time = torch.as_tensor(step,device=state.device,dtype=self.time_embedding.weight.dtype)
        time = time.expand(state.shape[0]).reshape(-1,1,1) / self.steps
        hidden = (self.token_embedding(state) + self.variable_embedding.weight
                  + self.time_embedding(time))
        self.denoiser_forwards += 1
        return mix_categorical_logits(self.head(self.encoder(hidden)),self.uniform_mix)

    def _validate_endpoint(self, endpoint):
        if (endpoint.ndim!=2 or endpoint.shape[1]!=self.dimension or not len(endpoint)
                or endpoint.dtype!=torch.long or ((endpoint<0)|(endpoint>=self.alphabet_size)).any()):
            raise ValueError('Expected a nonempty long [B,n] endpoint in the policy alphabet')

    def sample_training_path(self, endpoint, generator=None):
        self._validate_endpoint(endpoint)
        device = endpoint.device if generator is None else generator.device
        return torch.randint(1,self.steps+1,endpoint.shape,device=device,generator=generator).to(endpoint.device)

    @torch.no_grad()
    def sample(self, batch_size, return_trajectory=True, *, return_log_prob=False):
        if not isinstance(batch_size,Integral) or batch_size<1:
            raise ValueError('Expected a positive diffusion batch size')
        if return_log_prob and not return_trajectory:
            raise ValueError('Rollout log probability requires returning the trajectory')
        device = self.token_embedding.weight.device
        shape = (batch_size,self.dimension)
        reveal = torch.randint(1,self.steps+1,shape,device=device)
        state = torch.full(shape,self.mask_token,device=device,dtype=torch.long)
        token_logs = torch.zeros(shape,device=device,dtype=torch.double) if return_log_prob else None
        for step in range(1,self.steps+1):
            logits = self.denoise_logits(state,step)
            # All openings use the same pre-step state, including ties in the schedule.
            distribution = torch.distributions.Categorical(logits=logits)
            values = distribution.sample()
            opening = reveal==step
            state = torch.where(opening,values,state)
            if token_logs is not None:
                token_logs = torch.where(opening,distribution.log_prob(values).double(),token_logs)
        if token_logs is not None:
            return state,reveal,token_logs.sum(-1)-self.dimension*math.log(self.steps)
        return (state,reveal) if return_trajectory else state

    def path_action_log_probs(self, endpoint, reveal_steps):
        """Return one categorical log distribution per token, at its reveal step."""
        self._validate_endpoint(endpoint)
        if (reveal_steps.shape!=endpoint.shape or reveal_steps.dtype!=torch.long
                or reveal_steps.device!=endpoint.device
                or ((reveal_steps<1)|(reveal_steps>self.steps)).any()):
            raise ValueError('Reveal steps must match the endpoint and lie in [1,T]')
        steps = torch.arange(1,self.steps+1,device=endpoint.device)
        states = torch.where(reveal_steps[:,None,:]<steps[None,:,None],
                             endpoint[:,None,:],self.mask_token)
        logits = self.denoise_logits(states.flatten(0,1),steps.repeat(len(endpoint)))
        logits = logits.reshape(len(endpoint),self.steps,self.dimension,self.alphabet_size)
        opening_logits = logits.gather(1,(reveal_steps-1)[:,None,:,None].expand(
            -1,1,-1,self.alphabet_size)).squeeze(1)
        return opening_logits.log_softmax(-1)

    def score_path(self, endpoint, reveal_steps, *, entropy=False):
        """Teacher force the whole path, batching time as independent encoder inputs."""
        log_probs = self.path_action_log_probs(endpoint,reveal_steps)
        chosen = log_probs.gather(-1,endpoint.unsqueeze(-1)).squeeze(-1)
        token_entropy = None
        if entropy:
            with torch.no_grad():
                token_entropy = -(log_probs.exp()*log_probs).sum(-1).mean()
        return chosen.sum(-1,dtype=torch.double),token_entropy

    def path_token_log_prob(self, endpoint, reveal_steps):
        return self.score_path(endpoint,reveal_steps)[0]

    def log_prob(self, endpoint, reveal_steps):
        """Conditional endpoint log likelihood given the reveal schedule."""
        return self.path_token_log_prob(endpoint,reveal_steps)

    def path_log_prob(self, endpoint, reveal_steps):
        return self.path_token_log_prob(endpoint,reveal_steps)-self.dimension*math.log(self.steps)

    def parameter_counts(self):
        return {'total':sum(parameter.numel() for parameter in self.parameters())}
