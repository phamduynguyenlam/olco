"""Threshold classifier trained on past evaluated solutions only."""
from copy import deepcopy
from hashlib import blake2b
import math
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F


CLASSIFIER_FIELDS = (
    'transfer_classifier_ready','transfer_classifier_status','transfer_classifier_past_fe',
    'transfer_classifier_train_size','transfer_classifier_validation_size','transfer_classifier_steps',
    'transfer_classifier_train_bce','transfer_classifier_train_brier',
    'transfer_classifier_validation_bce','transfer_classifier_validation_brier',
    'transfer_classifier_threshold_mean','transfer_classifier_threshold_std','transfer_classifier_fit_seconds',
)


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
    def __init__(self, config, action_sizes, device):
        self.config, self.action_sizes, self.device = config,tuple(action_sizes),torch.device(device)
        self.stochastic = config.problem=='nasbench101'
        # Construct on CPU without advancing the rollout RNG on any device.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.seed+1000000007*35)
            self.model = ImprovementClassifier(self.action_sizes,config.classifier_hidden)
        self.model.to(self.device).eval()
        self.optimizer = torch.optim.Adam(self.model.parameters(),lr=config.classifier_lr)
        self.bce = nn.BCEWithLogitsLoss()
        self.known_fitness = {}
        self.training, self.validation = [],[]
        self.past_fe = 0
        self.mu0 = self.s0 = None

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
            # For randomly sampled NAS repeats, use the first measured outcome for exact lookup.
            self.known_fitness.setdefault(key,fitness)
            split = self.validation if validation_key(key) else self.training
            split.append((key,fitness))

    def observe(self, solutions, rewards):
        observations = list(zip(solution_keys(solutions),rewards.detach().double().cpu().tolist(),strict=True))
        self._record(observations)
        self.past_fe += len(observations)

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
        threshold_rows = torch.randint(len(anchors),(count//2,),generator=generator)
        history_rows = torch.randint(len(training_fitness),(count-count//2,),generator=generator)
        thresholds = torch.cat((anchors[threshold_rows],training_fitness[history_rows]))
        labels = improvement_labels(torch.tensor(fitness,dtype=torch.double),thresholds).to(self.device)
        return xs,thresholds,labels

    def _pair_metrics(self, split, anchors, generator, training_fitness):
        X, thresholds, labels = self._sample_pairs(split,anchors,generator,training_fitness)
        logits = self.logits(X,thresholds)
        return self.bce(logits,labels),(logits.detach().sigmoid()-labels).square().mean()

    def fit(self, anchor_thresholds, generator, validation_generator):
        started = perf_counter()
        status = self._start()
        metrics = dict.fromkeys(CLASSIFIER_FIELDS)
        metrics.update(transfer_classifier_ready=status=='ready',transfer_classifier_status=status,
                       transfer_classifier_past_fe=self.past_fe,transfer_classifier_steps=0,
                       transfer_classifier_train_size=len(self.training),
                       transfer_classifier_validation_size=len(self.validation),
                       transfer_classifier_threshold_mean=self.mu0,transfer_classifier_threshold_std=self.s0)
        if status=='ready':
            training_fitness = torch.tensor([value for _,value in self.training],dtype=torch.double)
            self.model.train()
            train_metrics = torch.zeros(2,device=self.device,dtype=torch.double)
            for _ in range(self.config.classifier_steps):
                self.optimizer.zero_grad(set_to_none=True)
                bce,brier = self._pair_metrics(self.training,anchor_thresholds,generator,training_fitness)
                bce.backward()
                self.optimizer.step()
                train_metrics += torch.stack((bce.detach(),brier))
            self.optimizer.zero_grad(set_to_none=True)
            self.model.eval()
            bce,brier = (train_metrics/self.config.classifier_steps).tolist()
            if not all(map(math.isfinite,(bce,brier))):
                raise FloatingPointError('Nonfinite threshold classifier training metrics')
            metrics.update(transfer_classifier_steps=self.config.classifier_steps,
                           transfer_classifier_train_bce=bce,transfer_classifier_train_brier=brier)
            if self.validation:
                with torch.no_grad():
                    bce,brier = self._pair_metrics(self.validation,anchor_thresholds,validation_generator,training_fitness)
                metrics.update(transfer_classifier_validation_bce=bce.item(),
                               transfer_classifier_validation_brier=brier.item())
        metrics['transfer_classifier_fit_seconds'] = perf_counter()-started
        return metrics

    def state_dict(self):
        return dict(version=1,action_sizes=self.action_sizes,model=self.model.state_dict(),
                    optimizer=self.optimizer.state_dict(),past_fe=self.past_fe,mu0=self.mu0,s0=self.s0,
                    training=list(self.training),validation=list(self.validation))

    def load_state_dict(self, state):
        required = {'version','action_sizes','model','optimizer','past_fe','mu0','s0','training','validation'}
        if not isinstance(state,dict) or not required<=state.keys() or state['version']!=1:
            raise ValueError('Checkpoint is missing valid classifier teacher state')
        if tuple(state['action_sizes'])!=self.action_sizes:
            raise ValueError('Classifier checkpoint action sizes mismatch')
        mu0,s0 = state['mu0'],state['s0']
        if ((mu0 is None)!=(s0 is None) or (s0 is not None and
                (not math.isfinite(mu0) or not math.isfinite(s0) or s0<=1e-8))):
            raise ValueError('Invalid classifier checkpoint threshold normalization')
        data = [*state['training'],*state['validation']]
        if (type(state['past_fe']) is not int or state['past_fe']<len(data)
                or (self.stochastic and state['past_fe']!=len(data))):
            raise ValueError('Invalid classifier checkpoint history length')
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(deepcopy(state['optimizer']))
        self.training,self.validation,self.known_fitness = [],[],{}
        self._record(data)
        if self.training!=state['training'] or self.validation!=state['validation']:
            raise ValueError('Classifier checkpoint history split mismatch')
        self.past_fe,self.mu0,self.s0 = state['past_fe'],mu0,s0
        self.model.eval()
