"""Threshold classifier trained on past evaluated solutions only."""
from collections import deque
from copy import deepcopy
from hashlib import blake2b
import math
from time import perf_counter

from .margin import warmup_range_margin, signed_margin

import torch
from torch import nn
from torch.nn import functional as F


CLASSIFIER_FIELDS = (
    'transfer_classifier_tau','transfer_classifier_warmup_range',
    'transfer_classifier_ready','transfer_classifier_status','transfer_classifier_past_fe',
    'transfer_classifier_train_size','transfer_classifier_validation_size','transfer_classifier_steps',
    'transfer_classifier_train_bce','transfer_classifier_train_brier','transfer_classifier_train_accuracy',
    'transfer_classifier_validation_bce','transfer_classifier_validation_brier','transfer_classifier_validation_accuracy',
    'transfer_classifier_threshold_mean','transfer_classifier_threshold_std','transfer_classifier_fit_seconds',
    'transfer_threshold_min','transfer_threshold_mean','transfer_threshold_max',
    'transfer_classifier_rank_reference_size','transfer_classifier_rank_percentile_mean',
    'transfer_classifier_rank_margin_mean',
    'transfer_classifier_filtered_train_pairs','transfer_classifier_filtered_validation_pairs',
)


DISTANCE_FIELDS = ('transfer_classifier_min_distance','transfer_classifier_stall_level',
                   'transfer_classifier_distance_from_fe','transfer_classifier_fe_since_improvement')
PANEL_CAP_FIELDS = ('transfer_classifier_min_distance','transfer_classifier_scheduled_distance',
                    'transfer_classifier_panel_distance_cap')
EXTRA_CANDIDATE_FIELDS = ('teacher_best_neighbor_candidates','teacher_perturb_candidates','teacher_perturb_bits',
                          'teacher_extra_weight_mass')


def improvement_labels(fitness, thresholds):
    return (fitness>thresholds).float()


def solution_keys(solutions):
    return [bytes(row) for row in solutions.detach().cpu().tolist()]


def validation_key(key):
    digest = blake2b(key,digest_size=8).digest()
    return int.from_bytes(digest,'little')%5==0


class ImprovementClassifier(nn.Module):
    def __init__(self, action_sizes, hidden):
        super().__init__()
        self.alphabet_size = max(action_sizes)
        allowed = torch.arange(self.alphabet_size)<torch.tensor(action_sizes)[:,None]
        self.register_buffer('features',allowed.flatten().nonzero().flatten(),persistent=False)
        self.net = nn.Sequential(nn.Linear(sum(action_sizes)+1,hidden),nn.SiLU(),
                                 nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,1))

    def forward(self, solutions, normalized_thresholds):
        onehot = F.one_hot(solutions.long(),self.alphabet_size).flatten(1).index_select(1,self.features)
        dtype = self.net[0].weight.dtype
        features = torch.cat((onehot.to(dtype),normalized_thresholds[:,None].to(dtype)),dim=1)
        return self.net(features).squeeze(-1)


class ClassifierTeacher:
    """Round-boundary state for the classifier, optimizer and supervised history."""
    model_type = ImprovementClassifier

    def __init__(self, config, action_sizes, device):
        self.config, self.action_sizes, self.device = config,tuple(action_sizes),torch.device(device)
        self.stochastic = config.problem=='nasbench101'
        # Construct on CPU without advancing the rollout RNG on any device.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.seed+1000000007*35)
            self.model = self._make_model()
        self.model.to(self.device).eval()
        self.optimizer = torch.optim.Adam(self.model.parameters(),lr=config.classifier_lr)
        self.bce = nn.BCEWithLogitsLoss()
        self.known_fitness = {}
        self.training, self.validation = [],[]
        self.past_fe = 0
        self.warmup_min = self.warmup_max = None
        self.mu0 = self.s0 = None
        self.rank_config = None
        self.rank_history = None
        if config.classifier_signal=='rank':
            self.rank_config = (config.classifier_rank_window,config.classifier_rank_rho,config.classifier_rank_kappa)
            self.rank_history = deque(maxlen=config.classifier_rank_window)

    def _make_model(self):
        return self.model_type(self.action_sizes,self.config.classifier_hidden)

    def _record(self, observations):
        incoming = {}
        for key, fitness in observations:
            if (not isinstance(key,bytes) or len(key)!=len(self.action_sizes)
                    or any(action>=size for action,size in zip(key,self.action_sizes))
                    or not math.isfinite(fitness)):
                raise ValueError('Invalid evaluated classifier history entry')
            if not self.stochastic:
                previous = self.known_fitness.get(key,incoming.setdefault(key,fitness))
                if previous!=fitness:
                    raise ValueError('Conflicting fitness for a repeated deterministic solution')
        for key, fitness in observations:
            if not self.stochastic and key in self.known_fitness:
                continue
            # Preserve the first measurement for archive membership and deterministic consistency checks.
            self.known_fitness.setdefault(key,fitness)
            split = self.validation if validation_key(key) else self.training
            split.append((key,fitness))

    def observe(self, solutions, rewards):
        observations = list(zip(solution_keys(solutions),rewards.detach().double().cpu().tolist(),strict=True))
        self._record(observations)
        remaining = max(0,self.config.classifier_warmup_fe-self.past_fe)
        if remaining and self.adaptive_margin:
            for _,value in observations[:remaining]:
                if self.stochastic and value==0:
                    continue
                self.warmup_min = value if self.warmup_min is None else min(self.warmup_min,value)
                self.warmup_max = value if self.warmup_max is None else max(self.warmup_max,value)
        self.past_fe += len(observations)
        if self.rank_history is not None:
            self.rank_history.extend(fitness for _,fitness in observations)

    @property
    def adaptive_margin(self):
        return self.config.classifier_margin_schedule=='warmup-range'

    @property
    def min_distance(self):
        """Hamming distance an improvement must reach to count as a positive label."""
        return self.config.classifier_min_distance

    def distance_inputs(self):
        """Extra keyword inputs of the pair head (none unless D is adaptive)."""
        return {}

    @property
    def margin(self):
        if not self.adaptive_margin:
            positive = max(self.config.margin_floor,self.config.transfer_delta)
        else:
            positive = warmup_range_margin(self.config,self.past_fe,self.config.classifier_warmup_fe,
                                           self.warmup_min,self.warmup_max)
        return signed_margin(self.config,positive,self.past_fe)

    def thresholds(self, rewards):
        fitness = rewards.detach().double().cpu()
        thresholds = fitness+self.margin
        metrics = {}
        if self.rank_history is not None:
            count = len(self.rank_history)
            metrics['transfer_classifier_rank_reference_size'] = count
            if count:
                reference = torch.tensor(list(self.rank_history),dtype=torch.double).sort().values
                left = torch.searchsorted(reference,fitness)
                right = torch.searchsorted(reference,fitness,right=True)
                percentile = (left+right).double()/(2*count)
                margin = (self.config.classifier_rank_kappa*(1-percentile)).clamp(max=self.config.classifier_rank_rho)
                # Inverse empirical CDF, with Q(0) defined as the minimum.
                cdf = torch.arange(1,count+1,dtype=torch.double)/count
                index = torch.searchsorted(cdf,percentile+margin).clamp(max=count-1)
                thresholds = torch.maximum(thresholds,reference[index])
                metrics.update(transfer_classifier_rank_percentile_mean=percentile.mean().item(),
                               transfer_classifier_rank_margin_mean=margin.mean().item())
        metrics.update(transfer_threshold_min=thresholds.min().item(),
                       transfer_threshold_mean=thresholds.mean().item(),
                       transfer_threshold_max=thresholds.max().item())
        return thresholds,metrics

    def _start(self):
        if self.mu0 is not None:
            return 'ready'
        if self.past_fe<self.config.classifier_warmup_fe:
            return 'warmup'
        if not self.training:
            return 'no_training_history'
        fitness = torch.tensor([value for split in (self.training,self.validation) for _,value in split],
                               dtype=torch.double)
        std, mean = fitness.std(unbiased=False).item(),fitness.mean().item()
        if not math.isfinite(std) or not math.isfinite(mean) or std<=1e-8:
            return 'no_fitness_dispersion'
        self.mu0,self.s0 = mean,std
        return 'ready'

    def logits(self, solutions, thresholds):
        normalized = (thresholds.to(device=self.device,dtype=torch.double)-self.mu0)/self.s0
        return self.model(solutions.to(self.device),normalized)

    def _sample_pairs(self, split, anchors, generator, training_fitness):
        count = self.config.classifier_batch_size
        rows = torch.randint(len(split),(count,),generator=generator).tolist()
        keys, fitness = zip(*(split[row] for row in rows),strict=True)
        xs = torch.frombuffer(bytearray(b''.join(keys)),dtype=torch.uint8).reshape(count,-1).to(self.device)
        anchor_count = count if self.rank_history is not None else count//2
        threshold_rows = torch.randint(len(anchors),(anchor_count,),generator=generator)
        thresholds = anchors[threshold_rows]
        if anchor_count<count:
            history_rows = torch.randint(len(training_fitness),(count-anchor_count,),generator=generator)
            history_thresholds = training_fitness[history_rows]
            history_thresholds = history_thresholds+self.margin
            thresholds = torch.cat((thresholds,history_thresholds))
        labels = improvement_labels(torch.tensor(fitness,dtype=torch.double),thresholds).to(self.device)
        return xs,thresholds,labels

    def _pair_metrics(self, split, anchors, generator, training_fitness):
        X, thresholds, labels = self._sample_pairs(split,anchors,generator,training_fitness)
        logits = self.logits(X,thresholds)
        detached = logits.detach()
        brier = (detached.sigmoid()-labels).square().mean()
        accuracy = ((detached>=0)==labels.bool()).float().mean()
        return self.bce(logits,labels),brier,accuracy

    def fit(self, anchor_thresholds, generator, validation_generator):
        started = perf_counter() if self.config.debug else None
        status = self._start()
        metrics = dict.fromkeys(CLASSIFIER_FIELDS)
        metrics.update(transfer_classifier_ready=status=='ready',transfer_classifier_status=status,
                       transfer_classifier_tau=self.margin,
                       transfer_classifier_warmup_range=(None if self.warmup_min is None else
                                                         self.warmup_max-self.warmup_min),
                       transfer_classifier_past_fe=self.past_fe,transfer_classifier_steps=0,
                       transfer_classifier_train_size=len(self.training),
                       transfer_classifier_validation_size=len(self.validation),
                       transfer_classifier_threshold_mean=self.mu0,transfer_classifier_threshold_std=self.s0)
        if status=='ready':
            training_fitness = torch.tensor([value for _,value in self.training],dtype=torch.double)
            self.model.train()
            train_metrics = torch.zeros(3,device=self.device,dtype=torch.double)
            completed = retained = 0
            for _ in range(self.config.classifier_steps):
                self.optimizer.zero_grad(set_to_none=True)
                pair_metrics = self._pair_metrics(self.training,anchor_thresholds,generator,training_fitness)
                if pair_metrics is None:
                    continue
                bce,brier,accuracy = pair_metrics
                bce.backward()
                self.optimizer.step()
                train_metrics += torch.stack((bce.detach(),brier,accuracy))
                completed += 1
                retained += getattr(self,'_filtered_pair_count',0)
            self.optimizer.zero_grad(set_to_none=True)
            self.model.eval()
            bce,brier,accuracy = (train_metrics/max(1,completed)).tolist()
            if not all(map(math.isfinite,(bce,brier))):
                raise FloatingPointError('Nonfinite threshold classifier training metrics')
            metrics.update(transfer_classifier_steps=completed,
                           transfer_classifier_train_bce=bce,transfer_classifier_train_brier=brier,
                           transfer_classifier_train_accuracy=accuracy)
            if self.config.classifier_distance_mode=='train-filter':
                metrics['transfer_classifier_filtered_train_pairs'] = retained
                if not completed:
                    metrics.update(transfer_classifier_ready=False,transfer_classifier_status='no-eligible-training-pairs',
                        transfer_classifier_train_bce=None,transfer_classifier_train_brier=None,
                        transfer_classifier_train_accuracy=None)
            if self.validation:
                with torch.no_grad():
                    validation_metrics = self._pair_metrics(
                        self.validation,anchor_thresholds,validation_generator,training_fitness)
                if validation_metrics is not None:
                    bce,brier,accuracy = validation_metrics
                    metrics.update(transfer_classifier_validation_bce=bce.item(),
                                   transfer_classifier_validation_brier=brier.item(),
                                   transfer_classifier_validation_accuracy=accuracy.item())
                if self.config.classifier_distance_mode=='train-filter':
                    metrics['transfer_classifier_filtered_validation_pairs'] = self._filtered_pair_count
        if self.config.debug:
            metrics['transfer_classifier_fit_seconds'] = perf_counter()-started
        return metrics

    def state_dict(self):
        state = dict(version=1,action_sizes=self.action_sizes,model=self.model.state_dict(),
                    optimizer=self.optimizer.state_dict(),past_fe=self.past_fe,mu0=self.mu0,s0=self.s0,
                    training=list(self.training),validation=list(self.validation))
        if self.adaptive_margin:
            state['warmup_extrema'] = (self.warmup_min,self.warmup_max)
        if self.rank_history is not None:
            state.update(rank_config=self.rank_config,rank_history=list(self.rank_history))
        return state

    def load_state_dict(self, state):
        required = {'version','action_sizes','model','optimizer','past_fe','mu0','s0','training','validation'}
        if not isinstance(state,dict) or not required<=state.keys() or state['version']!=1:
            raise ValueError('Checkpoint is missing valid classifier teacher state')
        if tuple(state['action_sizes'])!=self.action_sizes:
            raise ValueError('Classifier checkpoint action sizes mismatch')
        if self.adaptive_margin:
            if 'warmup_extrema' not in state:
                raise ValueError('Classifier checkpoint is missing warmup extrema')
            self.warmup_min,self.warmup_max = state['warmup_extrema']
        mu0,s0 = state['mu0'],state['s0']
        if ((mu0 is None)!=(s0 is None) or (s0 is not None and
                (not math.isfinite(mu0) or not math.isfinite(s0) or s0<=1e-8))):
            raise ValueError('Invalid classifier checkpoint threshold normalization')
        data = [*state['training'],*state['validation']]
        if (type(state['past_fe']) is not int or state['past_fe']<len(data)
                or (self.stochastic and state['past_fe']!=len(data))):
            raise ValueError('Invalid classifier checkpoint history length')
        if state.get('rank_config')!=self.rank_config:
            raise ValueError('Classifier checkpoint signal or rank settings mismatch')
        if self.rank_history is not None:
            history = state.get('rank_history')
            if (not isinstance(history,list) or len(history)!=min(self.rank_history.maxlen,state['past_fe'])
                    or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in history)):
                raise ValueError('Invalid classifier rank reference history')
            self.rank_history.clear()
            self.rank_history.extend(history)
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(deepcopy(state['optimizer']))
        self.training,self.validation,self.known_fitness = [],[],{}
        self._record(data)
        if self.training!=state['training'] or self.validation!=state['validation']:
            raise ValueError('Classifier checkpoint history split mismatch')
        self.past_fe,self.mu0,self.s0 = state['past_fe'],mu0,s0
        self.model.eval()


class PairwiseImprovementClassifier(nn.Module):
    """Shared solution encoder with a directed, margin-conditioned comparison head.

    With distance_feature the head also sees the normalized Hamming distance between the
    pair, so a distance-dependent label (classifier-min-distance) is directly learnable.
    With min_distance_feature it is also conditioned on the current required distance D/n
    (like the margin), so one network serves an adaptive D schedule.
    """
    def __init__(self, action_sizes, hidden, distance_feature=False, min_distance_feature=False):
        super().__init__()
        self.alphabet_size = max(action_sizes)
        self.distance_feature = distance_feature
        self.min_distance_feature = min_distance_feature
        allowed = torch.arange(self.alphabet_size)<torch.tensor(action_sizes)[:,None]
        self.register_buffer('features',allowed.flatten().nonzero().flatten(),persistent=False)
        self.encoder = nn.Sequential(nn.Linear(sum(action_sizes),hidden),nn.SiLU())
        self.head = nn.Sequential(nn.Linear(2*hidden+1+distance_feature+min_distance_feature,hidden),nn.SiLU(),
                                  nn.Linear(hidden,1))

    def encode(self, solutions):
        features = F.one_hot(solutions.long(),self.alphabet_size).flatten(1).index_select(1,self.features)
        return self.encoder(features.to(self.encoder[0].weight.dtype))

    def compare(self, x, y, normalized_margin, distance=None, normalized_min_distance=None):
        parts = [x,y,x.new_full((*x.shape[:-1],1),normalized_margin)]
        if self.distance_feature:
            parts.append(distance.to(x.dtype)[...,None])
        if self.min_distance_feature:
            parts.append(x.new_full((*x.shape[:-1],1),normalized_min_distance))
        return self.head(torch.cat(parts,dim=-1)).squeeze(-1)

    def forward(self, x, y, normalized_margin, normalized_min_distance=None):
        distance = (x!=y).sum(-1)/x.shape[-1] if self.distance_feature else None
        return self.compare(self.encode(x),self.encode(y),normalized_margin,distance,normalized_min_distance)

    def panel_logits(self, candidates, anchors, normalized_margin, normalized_min_distance=None):
        x,y = self.encode(candidates),self.encode(anchors)
        distance = ((candidates[None]!=anchors[:,None]).sum(-1)/candidates.shape[-1]
                    if self.distance_feature else None)
        return self.compare(x[None].expand(len(y),-1,-1),y[:,None].expand(-1,len(x),-1),normalized_margin,
                            distance,normalized_min_distance)


def far_enough(candidates, anchors, min_distance):
    """Hamming(candidate, anchor) >= min_distance; all True when the requirement is off."""
    if not min_distance:
        return torch.ones(candidates.shape[:-1],dtype=torch.bool,device=candidates.device)
    return (candidates!=anchors).sum(-1)>=min_distance


class PairwiseClassifierTeacher(ClassifierTeacher):
    """Pairwise classifier; optionally with a minimum improvement distance D.

    classifier-distance-schedule adaptive sets D = min(D_max, D_fe + stall_level * D_step):
    D_fe rises linearly to classifier-distance-fe-fraction * n over the FE budget, and
    stall_level grows by one whenever the best fitness has not improved for
    classifier-distance-stall-fe FE (since the last improvement or the last raise), and
    resets to 0 on every improvement. Early on D stays small (close improvements pull the
    policy to the modes); once the search stalls, only distant improvements are positives.
    """
    model_type = PairwiseImprovementClassifier

    ELITE_BASES = 10

    def __init__(self, config, action_sizes, device):
        super().__init__(config,action_sizes,device)
        self.best_fitness = None
        self.last_improvement_fe = self.last_raise_fe = 0
        self.stall_level = 0
        # classifier-distance-panel-quantile: D is capped by the given quantile of the
        # candidate-anchor Hamming distances of the latest teacher panel.
        self.panel_distance_cap = None

    @property
    def adaptive_distance(self):
        return self.config.classifier_distance_schedule=='adaptive'

    @property
    def conditioned_distance(self):
        """The pair head receives D/n because D changes during the run."""
        return self.adaptive_distance or bool(self.config.classifier_distance_panel_quantile)

    def _make_model(self):
        if self.conditioned_distance:
            return self.model_type(self.action_sizes,self.config.classifier_hidden,distance_feature=True,
                                   min_distance_feature=True)
        if not self.config.classifier_min_distance:
            # Same construction (and parameter initialization) as before the option existed.
            return super()._make_model()
        return self.model_type(self.action_sizes,self.config.classifier_hidden,distance_feature=True)

    @property
    def distance_step(self):
        return max(1,round(self.config.classifier_distance_step_fraction*len(self.action_sizes)))

    @property
    def distance_cap(self):
        return max(1,round(self.config.classifier_distance_max_fraction*len(self.action_sizes)))

    @property
    def distance_from_fe(self):
        progress = min(1.,self.past_fe/self.config.budget)
        return math.floor(self.config.classifier_distance_fe_fraction*len(self.action_sizes)*progress)

    @property
    def scheduled_distance(self):
        if not self.adaptive_distance:
            return self.config.classifier_min_distance
        return min(self.distance_cap,self.distance_from_fe+self.stall_level*self.distance_step)

    @property
    def min_distance(self):
        scheduled = self.scheduled_distance
        return scheduled if self.panel_distance_cap is None else min(scheduled,self.panel_distance_cap)

    def distance_inputs(self):
        return dict(normalized_min_distance=self.min_distance/len(self.action_sizes)) if self.conditioned_distance else {}

    @torch.no_grad()
    def observe_panel(self, pool, anchors):
        """Cap D by a quantile of the panel's candidate-anchor distances, so some candidates can be positive."""
        q = self.config.classifier_distance_panel_quantile
        if not q or not len(anchors):
            return
        distances = (pool[None]!=anchors[:,None].to(pool.device)).sum(-1).flatten().double()
        self.panel_distance_cap = int(distances.quantile(q).floor().item())

    def elite_solutions(self, count):
        ranked = sorted(self.known_fitness.items(),key=lambda item:item[1],reverse=True)[:count]
        return torch.tensor([list(key) for key,_ in ranked],dtype=torch.long)

    @torch.no_grad()
    def panel_extras(self, rng):
        """Extra teacher candidates: unevaluated Hamming-1 neighbours of the best solution
        (teacher-best-neighbors) and teacher-perturb-candidates copies of top-10 elites with
        k = max(1, D) distinct variables changed to other valid categories. With adaptive D,
        perturbations start once the search stalls. Binary proposals retain their RNG sequence.
        """
        config,n = self.config,len(self.action_sizes)
        binary = all(size==2 for size in self.action_sizes)
        mutable = torch.tensor([i for i,size in enumerate(self.action_sizes) if size>1],dtype=torch.long)
        parts,info = [],dict(teacher_best_neighbor_candidates=0,teacher_perturb_candidates=0,teacher_perturb_bits=None)
        if not self.known_fitness or not len(mutable):
            return None,info
        if config.teacher_best_neighbors:
            best = self.elite_solutions(1)[0]
            if binary:
                neighbours = best.repeat(n,1)
                neighbours[torch.arange(n),torch.arange(n)] ^= 1
            else:
                neighbours = []
                for i,size in enumerate(self.action_sizes):
                    for value in range(size):
                        if value!=int(best[i]):
                            neighbour = best.clone()
                            neighbour[i] = value
                            neighbours.append(neighbour)
                neighbours = torch.stack(neighbours)
            fresh = [row for row,key in zip(neighbours,solution_keys(neighbours)) if key not in self.known_fitness]
            if fresh:
                parts.append(torch.stack(fresh))
                info['teacher_best_neighbor_candidates'] = len(fresh)
        count = config.teacher_perturb_candidates
        if count and (not self.adaptive_distance or self.stall_level>0):
            bits = min(len(mutable),max(1,self.min_distance))
            bases = self.elite_solutions(self.ELITE_BASES)
            rows = torch.randint(len(bases),(count,),generator=rng)
            flips = mutable[torch.rand(count,len(mutable),generator=rng).argsort(-1)[:,:bits]]
            perturbed = bases[rows].clone()
            current = perturbed.gather(1,flips)
            if binary:
                replacement = 1-current
            else:
                sizes = torch.tensor(self.action_sizes)[flips]
                alternatives = torch.arange(max(self.action_sizes))[None,None,:]
                allowed = (alternatives<sizes[...,None]) & (alternatives!=current[...,None])
                replacement = torch.multinomial(allowed.reshape(-1,allowed.shape[-1]).float(),1,
                                                generator=rng).reshape_as(current)
            perturbed.scatter_(1,flips,replacement)
            parts.append(perturbed)
            info.update(teacher_perturb_candidates=count,teacher_perturb_bits=bits)
        return (torch.cat(parts) if parts else None),info

    def observe(self, solutions, rewards):
        super().observe(solutions,rewards)
        if not self.adaptive_distance or not len(rewards):
            return
        batch_best = rewards.detach().double().max().item()
        if self.best_fitness is None or batch_best>self.best_fitness:
            self.best_fitness = batch_best
            self.last_improvement_fe = self.last_raise_fe = self.past_fe
            self.stall_level = 0
        elif self.past_fe-max(self.last_improvement_fe,self.last_raise_fe)>=self.config.classifier_distance_stall_fe:
            self.stall_level += 1
            self.last_raise_fe = self.past_fe

    def fit(self, anchor_thresholds, generator, validation_generator):
        metrics = super().fit(anchor_thresholds,generator,validation_generator)
        if self.adaptive_distance:
            metrics.update(transfer_classifier_min_distance=self.min_distance,
                           transfer_classifier_stall_level=self.stall_level,
                           transfer_classifier_distance_from_fe=self.distance_from_fe,
                           transfer_classifier_fe_since_improvement=self.past_fe-self.last_improvement_fe)
        if self.config.classifier_distance_panel_quantile:
            metrics.update(transfer_classifier_min_distance=self.min_distance,
                           transfer_classifier_scheduled_distance=self.scheduled_distance,
                           transfer_classifier_panel_distance_cap=self.panel_distance_cap)
        return metrics

    def state_dict(self):
        state = super().state_dict()
        if self.config.classifier_distance_mode!='label':
            state['distance_mode'] = self.config.classifier_distance_mode
        if self.adaptive_distance:
            state['distance_schedule'] = (self.best_fitness,self.last_improvement_fe,self.last_raise_fe,self.stall_level)
        if self.config.classifier_distance_panel_quantile:
            state['panel_distance_cap'] = self.panel_distance_cap
        return state

    def load_state_dict(self, state):
        if state.get('distance_mode','label')!=self.config.classifier_distance_mode:
            raise ValueError('Classifier checkpoint distance mode mismatch')
        super().load_state_dict(state)
        if self.adaptive_distance:
            if 'distance_schedule' not in state:
                raise ValueError('Classifier checkpoint is missing the adaptive distance schedule')
            self.best_fitness,self.last_improvement_fe,self.last_raise_fe,self.stall_level = state['distance_schedule']
        if self.config.classifier_distance_panel_quantile:
            if 'panel_distance_cap' not in state:
                raise ValueError('Classifier checkpoint is missing the panel distance cap')
            self.panel_distance_cap = state['panel_distance_cap']

    def _start(self):
        if self.past_fe<self.config.classifier_warmup_fe:
            return 'warmup'
        if not self.training:
            return 'no_training_history'
        if self.mu0 is None:
            fitness = torch.tensor([value for _,value in self.training],dtype=torch.double)
            self.mu0,self.s0 = 0.,max(fitness.std(unbiased=False).item(),1e-7)
        return 'ready'

    def _pair_metrics(self, split, _anchors, generator, _training_fitness):
        count = self.config.classifier_batch_size
        indices = torch.randint(len(split),(2,count),generator=generator).flatten().tolist()
        keys,fitness = zip(*(split[row] for row in indices),strict=True)
        solutions = torch.frombuffer(bytearray(b''.join(keys)),dtype=torch.uint8).reshape(2*count,-1).to(self.device)
        x,y = solutions.chunk(2)
        fx,fy = torch.tensor(fitness,dtype=torch.double).chunk(2)
        margin = self.margin
        # Strict improvement: p(f(x) > f(y) + tau); ties are not improvements. With
        # classifier-min-distance, improvements closer than that Hamming distance are negatives.
        distant = far_enough(x,y,self.min_distance)
        if self.config.classifier_distance_mode=='train-filter':
            self._filtered_pair_count = int(distant.sum())
            if not self._filtered_pair_count:
                return None
            x,y = x[distant],y[distant]
            fx,fy = fx[distant.cpu()],fy[distant.cpu()]
            labels = (fx>fy+margin).float().to(self.device)
        else:
            labels = ((fx>fy+margin)&distant.cpu()).float().to(self.device)
        logits = self.model(x,y,margin/self.s0,**self.distance_inputs())
        probs = logits.detach().sigmoid()
        return self.bce(logits,labels),(probs-labels).square().mean(),((probs>=.5)==labels.bool()).float().mean()
