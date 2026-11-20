"""Sequential full-policy scratch Adam updates; never promote virtual state."""
import copy
import random
from contextlib import contextmanager
import numpy as np
import torch


def _rng_state():
    return (torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
            random.getstate(),np.random.get_state())


def _set_rng(state):
    cpu,cuda,python,numpy=state
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)
    random.setstate(python)
    np.random.set_state(numpy)


@contextmanager
def preserve_rng(start_state=None):
    state=_rng_state()
    try:
        if start_state is not None:
            _set_rng(start_state)
        yield
    finally:
        _set_rng(state)


class VirtualAdam:
    """One scratch copy per refresh, restored to the SAME live state per candidate.

    Optimizer groups/options are copied but params are remapped by identity to
    scratch params, never copied as optimizer references to the live policy.
    """
    def __init__(self,policy,optimizer):
        if not isinstance(optimizer,torch.optim.Adam):
            raise ValueError('VirtualAdam requires a live Adam optimizer')
        self.policy=copy.deepcopy(policy)
        self.base_state=copy.deepcopy(policy.state_dict())
        self.base_buffers={name:b.detach().clone() for name,b in policy.named_buffers()}
        self.optimizer_state=copy.deepcopy(optimizer.state_dict())
        self.base_rng=_rng_state()
        names={id(p):name for name,p in policy.named_parameters()}
        scratch=dict(self.policy.named_parameters())
        groups=[]
        for group in optimizer.param_groups:
            options={key:copy.deepcopy(value) for key,value in group.items() if key!='params'}
            options['params']=[scratch[names[id(p)]] for p in group['params']]
            groups.append(options)
        self.optimizer=type(optimizer)(groups,**copy.deepcopy(optimizer.defaults))
        self.last_steps=self.last_backwards=0
        self.last_loss=None
        self.reset()

    def reset(self):
        self.policy.load_state_dict(self.base_state,strict=True)
        with torch.no_grad():
            for name,buffer in self.policy.named_buffers():
                buffer.copy_(self.base_buffers[name])
        self.optimizer.load_state_dict(copy.deepcopy(self.optimizer_state))
        self.optimizer.zero_grad(set_to_none=True)
        self.last_steps=self.last_backwards=0
        self.last_loss=None

    def run(self,closure,steps=1,grad_clip=0.):
        if steps<1:
            raise ValueError('Virtual step count must be positive')
        self.reset()
        with preserve_rng(self.base_rng),torch.enable_grad():
            for _ in range(steps):
                self.optimizer.zero_grad(set_to_none=True)
                result=closure(self.policy)
                loss=result.loss if hasattr(result,'loss') else result
                if not torch.isfinite(loss).all():
                    raise FloatingPointError('Nonfinite virtual training loss')
                loss.backward()
                self.last_backwards+=1
                norm=torch.nn.utils.clip_grad_norm_(self.policy.parameters(),grad_clip or float('inf'),error_if_nonfinite=False)
                if not torch.isfinite(norm):
                    raise FloatingPointError('Nonfinite virtual training gradient')
                self.optimizer.step()
                self.last_steps+=1
                self.last_loss=loss.detach().item()
                if any(not torch.isfinite(p).all() for p in self.policy.parameters()):
                    raise FloatingPointError('Nonfinite virtual parameters')
        return self.policy
