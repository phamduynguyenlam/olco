"""One trust-region update per evaluated batch using an additive control variate."""
from collections import deque
import math

import torch
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector

from .Abstract_EDA import Abstract_EDA
from utils.olco_utils import make_policy
from utils.residual_additive import Geometry,fit_additive,geometry_batch,residual_direction,score_matrix


class ResidualAdditive(Abstract_EDA):
    def __init__(self,config,alphabet_size,device):
        self.config = config
        self.device = device
        self.policy = make_policy(config,alphabet_size,device)
        self.optimizer = None
        self.generator_updates = self.population = self.initial_evaluations = 0
        self.latent_records = ()
        self.archive = deque(maxlen=config.resolved_residual_archive_size)
        self.center = torch.full((config.n,),.5,dtype=torch.double,device=device)
        self._pending = None

    def _rng(self,stream):
        seed = self.config.seed+104729*self.population+1000000007*stream
        return torch.Generator(device='cpu').manual_seed(seed%(2**63-1))

    def _geometry(self):
        cfg = self.config
        total = cfg.resolved_residual_geometry_samples
        generator = self._rng(1)
        jacobian = fisher = marginals = None
        # Drawing first avoids repeating the autoregressive rollout for every derivative chunk.
        X = self.policy.sample(total,generator=generator)
        for chunk in X.split(cfg.residual_chunk_size):
            a,f,p = geometry_batch(self.policy,chunk,self.center)
            if jacobian is None:
                jacobian,fisher,marginals = a,f,p
            else:
                jacobian.add_(a)
                fisher.add_(f)
                marginals.add_(p)
        self.center = marginals/total
        return Geometry.build(jacobian/total,fisher/total+cfg.residual_damping)

    def _baseline(self,geometry):
        cfg = self.config
        if not self.archive:
            return self.center.new_zeros(cfg.n+1),None
        samples,rewards = zip(*self.archive)
        X = torch.stack(samples).to(self.device)
        fitness = torch.tensor(rewards,dtype=torch.double,device=self.device)
        age = torch.arange(len(X)-1,-1,-1,dtype=torch.double,device=self.device)
        age_weights = torch.exp2(-age/(cfg.resolved_residual_archive_size/2))
        weights = torch.cat([geometry.norm_squared(geometry.dependency(score_matrix(self.policy,chunk)))
                             for chunk in X.split(cfg.residual_chunk_size)])
        return fit_additive(X.double(),fitness,age_weights*weights)

    def sample_solutions(self,batch_size=None):
        count = self.config.batch_size if batch_size is None else batch_size
        if self.initial_evaluations<self.config.resolved_residual_init_fe:
            X = torch.randint(2,(count,self.config.n),generator=self._rng(0)).to(self.device)
            self._pending = X,None,None,None
        else:
            geometry = self._geometry()
            baseline,ridge = self._baseline(geometry)
            X = self.policy.sample(count,generator=self._rng(2))
            self._pending = X,geometry,baseline,ridge
        return X

    @torch.no_grad()
    def _trust_step(self,geometry,direction):
        cfg = self.config
        squared = geometry.norm_squared(direction).item()
        if not math.isfinite(squared):
            raise FloatingPointError('Nonfinite residual-additive update direction')
        if not squared:
            return 0.,0.,0,0.,False,0
        step = min(1.,math.sqrt(2*cfg.residual_kl_delta/(squared+1e-12)))
        X = self.policy.sample(cfg.residual_kl_samples,generator=self._rng(3))
        old_logits = self.policy.logits(X).double()
        old_probs = old_logits.sigmoid()
        old_normalizer = F.softplus(old_logits)
        parameters = tuple(self.policy.parameters())
        original = parameters_to_vector(parameters).detach()

        def install(vector):
            for parameter,part in zip(parameters,vector.split([p.numel() for p in parameters])):
                parameter.copy_(part.view_as(parameter))

        accepted = False
        try:
            for backtracks in range(cfg.residual_backtracks+1):
                install(original+step*direction.to(original))
                live = self.policy.logits(X).double()
                kl = (F.softplus(live)-old_normalizer-old_probs*(live-old_logits)).sum(1).mean().item()
                if math.isfinite(kl) and kl<=cfg.residual_kl_delta:
                    accepted = True
                    return step,max(kl,0.),backtracks,.5*step**2*squared,True,len(X)
                step *= .5
        finally:
            if not accepted:
                install(original)
        return 0.,0.,cfg.residual_backtracks,0.,False,len(X)

    def updateDistribution(self,X,rewards):
        if self._pending is None or X is not self._pending[0]:
            raise ValueError('Residual-additive update requires the freshly sampled population')
        _,geometry,baseline,ridge = self._pending
        self._pending = None
        metrics = {'residual_phase':'warmup','residual_geometry_samples':0,'residual_kl_samples':0}
        if geometry is None:
            self.initial_evaluations += len(X)
        else:
            cfg = self.config
            scores = torch.cat([score_matrix(self.policy,chunk) for chunk in X.split(cfg.residual_chunk_size)])
            residual = rewards.double()-baseline[0]-X.double()@baseline[1:]
            direction,diagnostics = residual_direction(
                geometry,scores,residual,baseline[1:],cfg.residual_kappa,
                preconditioned=cfg.residual_direction=='preconditioned')
            step,kl,backtracks,quadratic,accepted,kl_samples = self._trust_step(geometry,direction)
            self.generator_updates += int(accepted)
            metrics = {**diagnostics,'residual_phase':'train','residual_step':step,'kl':kl,
                       'residual_backtracks':backtracks,'residual_quadratic_kl':quadratic,
                       'residual_accepted':accepted,'residual_ridge':ridge,
                       'residual_geometry_samples':cfg.resolved_residual_geometry_samples,
                       'residual_kl_samples':kl_samples}
        metrics['residual_archive_size'] = len(self.archive)
        self.archive.extend(zip(X.detach().cpu().unbind(),rewards.detach().double().cpu().tolist()))
        self.population += 1
        return {**metrics,'generator_updates':self.generator_updates,
                'population_unique_fraction':len(torch.unique(X,dim=0))/len(X)}

    def checkpoint_state(self):
        return {'residual_population':self.population,'residual_initial_evaluations':self.initial_evaluations,
                'residual_archive':list(self.archive),'residual_marginal_center':self.center}
