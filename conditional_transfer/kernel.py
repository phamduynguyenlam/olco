"""Anchor-conditioned improvement kernel K(x'|x) for sequential-ct-nll.

The kernel reuses the frozen policy q as a shared base and adds, for target bit j,

    logit K(x'_j = 1 | x'_<j, x) = logit q(x'_j = 1 | x'_<j) + gamma * (2 x_j - 1)
                                   [+ conditional LoRA term on q's first layer]

The copy bias gamma keeps x' near the anchor x; it is adapted online so that the
mean Hamming distance of kernel draws tracks a target distance D_K. With
kernel-train archive, a low-rank adapter conditioned on the anchor is added to the
first per-variable layer of q (pre-activation offset B_j A (2x - 1); A is shared
over variables, B_j is per variable and starts at zero, so the untrained kernel is
exactly q times the copy bias). Only the adapter is trained, on verified archive
pairs (x, x') with f(x') > f(x) + tau and 1 <= Hamming(x, x') <= R; q is frozen.
"""
import math

import torch
from torch import nn

from utils.categorical import mix_categorical_logits
from utils.optim import clip_joint_grad_norm
from .classifier import solution_keys
from .improvement_teacher import SampledTeacherContext, log_teacher_score, target_kl


KERNEL_FIELDS = ('kernel_gamma','kernel_target_distance','kernel_candidate_distance_mean',
                 'kernel_candidate_unique_fraction')
KERNEL_TRAIN_FIELDS = ('kernel_radius','kernel_pairs','kernel_pairs_eligible','kernel_train_steps',
                       'kernel_nll_before','kernel_nll_after','kernel_adapter_norm')
KERNEL_EVALUATE_FIELDS = ('kernel_rows','kernel_fallback_rows','kernel_ppo_rows','kernel_selected_score_mean',
                          'kernel_selected_distance_mean','kernel_improvement_rate','kernel_batch_best_from_kernel')


class AnchorLoRA(nn.Module):
    """First-layer offset B_j A (2x - 1): A [r, n] shared, B [n, hidden, r] per variable, B = 0 at start."""

    def __init__(self, dimension, hidden, rank, generator):
        super().__init__()
        self.down = nn.Parameter(torch.randn(rank,dimension,generator=generator)/math.sqrt(dimension))
        self.up = nn.Parameter(torch.zeros(dimension,hidden,rank))

    def forward(self, anchors, variable_index=None):
        code = (2.*anchors.to(self.down.dtype)-1.)@self.down.T
        if variable_index is None:
            return torch.einsum('jhr,br->bjh',self.up,code)
        return code@self.up[variable_index].T


def kernel_logits(policy, adapter, X, visibility, variables, anchors, gamma, variable_index=None):
    """Mixed log-probabilities of K over bits; variable_index None scores every target column."""
    offset = None if adapter is None else adapter(anchors,variable_index)
    raw = policy.backbone(X,visibility,variables,variable_index=variable_index,first_layer_offset=offset)
    anchor_bits = anchors if variable_index is None else anchors[:,variable_index]
    bit = raw[...,1]-raw[...,0]+gamma*(2.*anchor_bits.to(raw.dtype)-1.)
    return mix_categorical_logits(torch.stack((torch.zeros_like(bit),bit),-1),policy.uniform_mix)


class ImprovementKernel:
    PAIR_CAPACITY = 200000
    GAMMA_RATE = .5
    GAMMA_RANGE = (-10.,20.)

    def __init__(self, config, policy, device):
        if policy.action_sizes is not None or policy.conditioning_dim:
            raise ValueError('The improvement kernel needs an unconditioned binary policy')
        self.config,self.device,self.n = config,torch.device(device),config.n
        self.adapter = self.optimizer = None
        if config.kernel_train=='archive':
            generator = torch.Generator().manual_seed(config.seed+1000000007*61)
            self.adapter = AnchorLoRA(config.n,config.hidden,config.kernel_rank,generator).to(self.device)
        self.gamma = None
        self.solutions = torch.empty(0,config.n,dtype=torch.uint8)
        self.fitness = torch.empty(0,dtype=torch.double)
        self.keys = set()
        self.pair_source = torch.empty(0,dtype=torch.long)
        self.pair_target = torch.empty(0,dtype=torch.long)
        self.pair_gap = torch.empty(0,dtype=torch.double)
        self.pair_distance = torch.empty(0,dtype=torch.long)

    # --- distance targets -------------------------------------------------------------------
    def target_distance(self, classifier):
        """D_K: kernel-distance, else the classifier's current D, else max(1, round(0.02 n))."""
        return min(self.n-1,self.config.kernel_distance or classifier.min_distance or max(1,round(.02*self.n)))

    def radius(self, target):
        return self.config.kernel_radius or min(self.n,2*target)

    def _ensure_gamma(self, target):
        if self.gamma is None:
            target = min(max(target,1),self.n-1)
            self.gamma = math.log((self.n-target)/target)
        return self.gamma

    def _adapt_gamma(self, mean_distance, target):
        """Raise gamma (copy more) when draws are farther than D_K, lower it when closer."""
        low,high = self.GAMMA_RANGE
        self.gamma = min(high,max(low,self.gamma+self.GAMMA_RATE*math.log((mean_distance+.5)/(target+.5))))

    # --- sampling and likelihood ------------------------------------------------------------
    @torch.no_grad()
    def sample(self, policy, anchors, count, generator):
        """count kernel draws per anchor row, in anchor-major order."""
        repeated = anchors.repeat_interleave(count,0)
        size = len(repeated)
        X = torch.zeros(size,self.n,dtype=torch.long,device=repeated.device)
        prefix = torch.zeros_like(X,dtype=torch.bool)
        for j in range(self.n):
            variables = torch.full((size,),j,device=X.device,dtype=torch.long)
            logits = kernel_logits(policy,self.adapter,X,prefix,variables,repeated,self.gamma,variable_index=j)
            X[:,j] = torch.multinomial(logits.softmax(-1),1,generator=generator).squeeze(-1)
            prefix[:,j] = True
        return X,repeated

    def log_probs(self, policy, targets, anchors):
        natural = torch.arange(self.n,device=targets.device)
        prefix = (natural[None,:]<natural[:,None]).expand(len(targets),-1,-1)
        logits = kernel_logits(policy,self.adapter,targets,prefix,natural.expand(len(targets),-1),anchors,self.gamma)
        logs = logits.log_softmax(-1).gather(-1,targets.long().unsqueeze(-1)).squeeze(-1)
        return logs.sum(-1)

    @torch.no_grad()
    def _draw_and_score(self, classifier, policy, anchors, generator):
        target = self.target_distance(classifier)
        gamma = self._ensure_gamma(target)
        count = self.config.kernel_candidates
        pool,repeated = self.sample(policy,anchors,count,generator)
        logits = classifier.model(pool,repeated,classifier.margin/classifier.s0,**classifier.distance_inputs())
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite classifier logits')
        config = self.config
        log_score = log_teacher_score(logits,config.teacher_score_transform,config.teacher_score_power,
                                      config.teacher_prob_floor).reshape(len(anchors),count)
        distance = (pool!=repeated).sum(-1).double()
        keys = solution_keys(pool)
        info = dict(kernel_gamma=gamma,kernel_target_distance=target,
                    kernel_candidate_distance_mean=distance.mean().item(),
                    kernel_candidate_unique_fraction=len(set(keys))/len(keys))
        self._adapt_gamma(info['kernel_candidate_distance_mean'],target)
        return pool,logits.reshape(len(anchors),count),log_score,distance.reshape(len(anchors),count),keys,info

    # --- distill mode: teacher panel --------------------------------------------------------
    def panel(self, classifier, policy, anchors, generator):
        """T(x'|x_a) ∝ K(x'|x_a) s(x', x_a) on count draws per anchor. Draws come from K itself, so the
        weights are the self-normalized classifier-score transforms within each anchor's block; the
        pool holds every anchor's block and weights are zero outside the anchor's own block."""
        pool,logits,log_score,_,keys,info = self._draw_and_score(classifier,policy,anchors,generator)
        anchors_count,count = log_score.shape
        block = log_score.double().softmax(1).cpu()
        columns = torch.arange(anchors_count*count).reshape(anchors_count,count)
        weights = torch.zeros(anchors_count,anchors_count*count,dtype=torch.double).scatter_(1,columns,block)
        scores = torch.zeros_like(weights).scatter_(1,columns,logits.double().sigmoid().cpu())
        novel = torch.tensor([key not in classifier.known_fitness for key in keys])
        metrics = dict(teacher_pool_draws=len(keys),teacher_pool_unique=len(set(keys)),
                       teacher_valid_anchors=anchors_count,teacher_archive_unique=len(classifier.known_fitness),
                       teacher_candidate_novel_fraction=novel.double().mean().item(),
                       teacher_weight_ess=block.square().sum(1).reciprocal().mean().item(),
                       teacher_max_weight=block.max().item(),teacher_target_kl=target_kl(block),**info)
        return SampledTeacherContext(pool,weights,novel,metrics,torch.arange(anchors_count),scores,None)

    # --- evaluate mode: one evaluated candidate per elite anchor --------------------------------
    @torch.no_grad()
    def select(self, classifier, policy, anchors, generator, taken):
        """Draw one unevaluated candidate per anchor from the normalized K * score teacher, restricted to
        candidates neither archived nor already in the batch. Returns picks, their anchor rows and info."""
        pool,logits,log_score,distance,keys,info = self._draw_and_score(classifier,policy,anchors,generator)
        count = log_score.shape[1]
        picks,rows,scores,distances = [],[],[],[]
        for anchor in range(len(anchors)):
            block = range(anchor*count,(anchor+1)*count)
            allowed = torch.tensor([keys[index] not in classifier.known_fitness and keys[index] not in taken
                                    for index in block],device=log_score.device)
            if not allowed.any():
                continue
            weights = log_score[anchor].double().masked_fill(~allowed,-torch.inf).softmax(0)
            choice = torch.multinomial(weights.float(),1,generator=generator).item()
            taken.add(keys[anchor*count+choice])
            picks.append(pool[anchor*count+choice])
            rows.append(anchor)
            scores.append(logits[anchor,choice].sigmoid().item())
            distances.append(distance[anchor,choice].item())
        info.update(kernel_rows=len(picks),kernel_fallback_rows=len(anchors)-len(picks),
                    kernel_selected_score_mean=sum(scores)/len(scores) if scores else None,
                    kernel_selected_distance_mean=sum(distances)/len(distances) if distances else None)
        return (torch.stack(picks) if picks else pool[:0]),rows,info

    # --- verified pairs and adapter training --------------------------------------------------
    def observe(self, solutions, rewards, radius, generator):
        """Add unseen evaluated solutions and every directed improving pair within the radius."""
        if self.adapter is None:
            return
        fresh,seen = [],set()
        for index,key in enumerate(solution_keys(solutions)):
            if key not in self.keys and key not in seen:
                seen.add(key)
                fresh.append(index)
        if not fresh:
            return
        self.keys |= seen
        selected = torch.tensor(fresh,dtype=torch.long)
        rows = solutions.detach().cpu()[selected].to(torch.uint8)
        values = rewards.detach().double().cpu()[selected]
        base = len(self.solutions)
        archive = torch.cat([self.solutions,rows])
        fitness = torch.cat([self.fitness,values])
        # Pairs of each new row with every earlier row (archive and earlier rows of this batch).
        distance = (rows[:,None,:]!=archive[None]).sum(-1)
        new_index = base+torch.arange(len(rows))[:,None]
        earlier = torch.arange(len(archive))[None,:]<new_index
        new_row,other = (earlier&(distance>=1)&(distance<=radius)).nonzero(as_tuple=True)
        gap = values[new_row]-fitness[other]
        keep = gap!=0
        new_row,other,gap = new_row[keep],other[keep],gap[keep]
        improves = gap>0
        fresh_index = base+new_row
        self.pair_source = torch.cat([self.pair_source,torch.where(improves,other,fresh_index)])
        self.pair_target = torch.cat([self.pair_target,torch.where(improves,fresh_index,other)])
        self.pair_gap = torch.cat([self.pair_gap,gap.abs()])
        self.pair_distance = torch.cat([self.pair_distance,distance[new_row,other]])
        self.solutions,self.fitness = archive,fitness
        if len(self.pair_gap)>self.PAIR_CAPACITY:
            keep = torch.randperm(len(self.pair_gap),generator=generator)[:self.PAIR_CAPACITY].sort().values
            self.pair_source,self.pair_target = self.pair_source[keep],self.pair_target[keep]
            self.pair_gap,self.pair_distance = self.pair_gap[keep],self.pair_distance[keep]

    def train(self, policy, margin, radius, generator):
        """NLL of verified improvements x' given x under K; only the adapter is updated (Adam reset)."""
        if self.adapter is None:
            return {}
        config = self.config
        eligible = ((self.pair_gap>margin)&(self.pair_distance<=radius)).nonzero(as_tuple=True)[0]
        metrics = dict(kernel_radius=radius,kernel_pairs=len(self.pair_gap),kernel_pairs_eligible=len(eligible),
                       kernel_train_steps=0,kernel_nll_before=None,kernel_nll_after=None)
        if len(eligible):
            self.optimizer = torch.optim.Adam(self.adapter.parameters(),lr=config.kernel_lr)
            self.adapter.train()

            def batch():
                rows = eligible[torch.randint(len(eligible),(config.kernel_batch_size,),generator=generator)]
                return (self.solutions[self.pair_target[rows]].to(self.device).long(),
                        self.solutions[self.pair_source[rows]].to(self.device).long())

            for step in range(config.kernel_steps):
                targets,anchors = batch()
                loss = -(self.log_probs(policy,targets,anchors)/self.n).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite kernel NLL')
                if step==0:
                    metrics['kernel_nll_before'] = loss.item()
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                clip_joint_grad_norm(self.adapter.parameters(),config.grad_clip)
                self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.adapter.eval()
            with torch.no_grad():
                metrics.update(kernel_train_steps=config.kernel_steps,
                               kernel_nll_after=-(self.log_probs(policy,targets,anchors)/self.n).mean().item())
        metrics['kernel_adapter_norm'] = self.adapter.up.detach().norm().item()
        return metrics

    # --- checkpoints ---------------------------------------------------------------------------
    def state_dict(self):
        state = dict(version=1,gamma=self.gamma)
        if self.adapter is not None:
            state.update(adapter=self.adapter.state_dict(),solutions=self.solutions.clone(),fitness=self.fitness.clone(),
                         pairs=(self.pair_source.clone(),self.pair_target.clone(),self.pair_gap.clone(),
                                self.pair_distance.clone()))
        return state

    def load_state_dict(self, state):
        if not isinstance(state,dict) or state.get('version')!=1 or 'gamma' not in state:
            raise ValueError('Checkpoint is missing valid improvement kernel state')
        self.gamma = state['gamma']
        if self.adapter is None:
            return
        if not {'adapter','solutions','fitness','pairs'}<=state.keys():
            raise ValueError('Checkpoint is missing the kernel adapter or its verified pairs')
        self.adapter.load_state_dict(state['adapter'])
        self.adapter.eval()
        self.solutions,self.fitness = state['solutions'].clone(),state['fitness'].clone()
        self.pair_source,self.pair_target,self.pair_gap,self.pair_distance = (x.clone() for x in state['pairs'])
        self.keys = set(solution_keys(self.solutions))
