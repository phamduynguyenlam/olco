"""Shared history encoder and per-variable projections for AR generators."""
import torch
from torch import nn
from torch.nn import functional as F


HISTORY_FIELDS = ('history_rounds_available','history_encoder_parameter_count','history_encoder_grad_norm')


class HistoryContext(nn.Module):
    def __init__(self, runs, variables, alphabet, width, window, hidden, dimension):
        super().__init__()
        features = 2*alphabet+1
        with torch.random.fork_rng(devices=[]):
            self.encoder = nn.Sequential(nn.Linear(window*features,hidden),nn.Tanh(),nn.Linear(hidden,dimension))
        self.projection = nn.Parameter(torch.zeros(variables,width,dimension))
        self.register_buffer('records',torch.zeros(runs,window,variables,features,dtype=torch.double))
        self.register_buffer('past_min',torch.full((runs,1,1,1),torch.inf,dtype=torch.double))
        self.register_buffer('past_max',torch.full((runs,1,1,1),-torch.inf,dtype=torch.double))
        self.inputs = self.cached = None
        self.alphabet = alphabet

    @torch.no_grad()
    def snapshot(self):
        freq,means,valid = self.records.split((self.alphabet,self.alphabet,1),dim=-1)
        span = self.past_max-self.past_min
        usable = span>0
        minimum = torch.where(usable,self.past_min,0.)
        denominator = torch.where(usable,span,1.)
        normalized = torch.where(usable & (freq>0),(means-minimum)/denominator,0.)
        self.inputs = torch.cat((freq,normalized,valid),dim=-1).transpose(1,2).flatten(2).to(self.projection.dtype)
        self.cached = None

    def forward(self):
        embedding = self.encoder(self.inputs)
        present = self.inputs[..., -1:]
        return torch.einsum('rnd,nhd->rnh', embedding * present, self.projection)

    def biases(self):
        if self.inputs is None:
            self.snapshot()
        return self.cached if self.cached is not None else self()

    @torch.no_grad()
    def observe(self, solutions, rewards):
        actions = F.one_hot(solutions.long(),self.alphabet).double()
        counts = actions.sum(1)
        sums = (actions*rewards.double()[:,:,None,None]).sum(1)
        record = torch.cat((counts/solutions.shape[1],sums/counts.clamp_min(1),
                            torch.ones_like(counts[...,:1])),dim=-1)
        self.records.copy_(self.records.roll(-1,dims=1))
        self.records[:,-1].copy_(record)
        self.past_min.copy_(torch.minimum(self.past_min,rewards.amin(dim=1).reshape_as(self.past_min)))
        self.past_max.copy_(torch.maximum(self.past_max,rewards.amax(dim=1).reshape_as(self.past_max)))
        self.cached = self.inputs = None

    def grad_norm(self):
        norms = [p.grad.detach().norm() for p in self.encoder.parameters() if p.grad is not None]
        return torch.stack(norms).norm().item() if norms else 0.

    def metrics(self):
        return dict(history_rounds_available=int(self.records[0,:,0,-1].sum().item()),
                    history_encoder_parameter_count=sum(p.numel() for p in self.encoder.parameters()))
