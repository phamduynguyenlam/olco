"""Autoregressive mixture of tabular action values and neural prefix experts."""
import torch

from .continuous_policy import ContinuousARPolicy


EXPERT_FIELDS = ('expert_neural_weight_min','expert_neural_weight_mean','expert_neural_weight_max',
                 'expert_value_delta_max','expert_gate_delta_max')


class ExpertARPolicy(ContinuousARPolicy):
    gate_floor = .05
    max_delta = .25
    max_span = 8.

    def __init__(self, *args, uniform_mix, **kwargs):
        super().__init__(*args,uniform_mix=0.,**kwargs)
        self.exploration = uniform_mix
        valid = (torch.ones(self.dimension,self.alphabet_size,dtype=torch.bool)
                 if self.action_sizes is None else self.valid_actions)
        self.register_buffer('expert_valid',valid.clone(),persistent=False)
        self.register_buffer('value_log_weights',torch.zeros(self.dimension,self.alphabet_size))
        self.register_buffer('gate_log_weights',torch.zeros(self.dimension,2))

    def expert_probabilities(self):
        values = self.value_log_weights.masked_fill(~self.expert_valid,-torch.inf).softmax(-1)
        gates = self.gate_floor+(1-2*self.gate_floor)*self.gate_log_weights.softmax(-1)
        return values,gates

    def mixture_logs(self, neural, variables):
        values,gates = self.expert_probabilities()
        rho = gates[variables,1,None]
        valid = self.expert_valid[variables]
        mixture = (1-rho)*values[variables]+rho*neural.softmax(-1)
        uniform = valid/valid.sum(-1,keepdim=True)
        probs = (1-self.exploration)*mixture+self.exploration*uniform
        return probs.masked_fill(~valid,1.).log().masked_fill(~valid,-torch.inf)

    def _logits(self, X, U, visibility, variables, variable_index=None):
        neural = super()._logits(X,U,visibility,variables,variable_index)
        return self.mixture_logs(neural,variables)

    def score_behavior(self, X, U):
        # Natural order, with one neural forward for both the mixture and experts.
        variables = torch.arange(self.dimension,device=X.device)
        prefix = (variables[None,:]<variables[:,None]).expand(len(X),-1,-1)
        neural = super()._logits(X,U[:,None,:],prefix,variables.expand(len(X),-1)).log_softmax(-1)
        return self.mixture_logs(neural,variables).log_softmax(-1),neural

    @torch.no_grad()
    def update_experts(self, behavior, X, advantages, old, neural, value_lr, gate_lr):
        values,gates = behavior.expert_probabilities()
        actions = X.unsqueeze(-1)
        importance = advantages.double()[:,None]/old.gather(-1,actions).squeeze(-1).double().exp()
        indicator = torch.nn.functional.one_hot(X,self.alphabet_size)
        value_score = (importance[...,None]*indicator*gates[None,:,0,None]).mean(0)
        statistical = values.expand(len(X),-1,-1).gather(-1,actions).squeeze(-1)
        neural_action = neural.gather(-1,actions).squeeze(-1).exp()
        gate_score = (importance[...,None]*torch.stack((statistical,neural_action),-1)).mean(0)
        deltas = []
        for table,score,lr in ((self.value_log_weights,value_score,value_lr),
                               (self.gate_log_weights,gate_score,gate_lr)):
            delta = (lr*score).clamp(-self.max_delta,self.max_delta)
            table.add_(delta.to(table))
            relevant = (table.masked_fill(~self.expert_valid,-torch.inf)
                        if table is self.value_log_weights else table)
            table.copy_((table-relevant.amax(-1,keepdim=True)).clamp(-self.max_span,0.))
            deltas.append(delta.abs().max().item())
        rho = self.expert_probabilities()[1][:,1]
        return dict(expert_neural_weight_min=rho.min().item(),expert_neural_weight_mean=rho.mean().item(),
                    expert_neural_weight_max=rho.max().item(),expert_value_delta_max=deltas[0],
                    expert_gate_delta_max=deltas[1])
