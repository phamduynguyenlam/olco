"""Elite archive and an optional autoregressive teacher trained between rounds."""
from copy import deepcopy
from time import perf_counter

import torch

from .estimators import clip_joint_grad_norm
from .loss import empirical_prior_loss


class EliteArchive:
    def __init__(self, capacity):
        self.capacity = capacity
        self._entries = {}

    def __len__(self):
        return len(self._entries)

    def add(self, solutions, fitness, round_id):
        previous = self._entries
        entries = previous.copy()
        for row, score in zip(solutions.detach().tolist(), fitness.detach().tolist(), strict=True):
            key = tuple(row)
            if key not in entries or score > entries[key][0]:
                entries[key] = (score, round_id)
        ranked = sorted(entries.items(), key=lambda item: (-item[1][0], item[0]))
        self._entries = dict(ranked[:self.capacity])
        return self._entries != previous

    def top_elites(self):
        return tuple(self._entries)

    def sample_uniform(self, batch_size, generator):
        indices = torch.randint(len(self), (batch_size,), generator=generator)
        elites = self.top_elites()
        return torch.tensor([elites[i] for i in indices.tolist()], dtype=torch.long)

    def state_dict(self):
        return {'capacity': self.capacity, 'entries': list(self._entries.items())}

    def load_state_dict(self, state):
        entries = state['entries']
        if state['capacity'] != self.capacity or len(entries) > self.capacity:
            raise ValueError('Prior archive checkpoint does not match its configured capacity')
        self._entries = {tuple(bits): tuple(info) for bits, info in entries}


class OnlinePrior:
    def __init__(self, policy, config, device):
        self.config = config
        self.device = device
        self.archive = EliteArchive(config.prior_capacity)
        self.model = deepcopy(policy) if config.prior_mode == 'learned' else None
        self.optimizer = (torch.optim.Adam(self.model.parameters(), lr=config.prior_lr)
                          if self.model is not None else None)
        self.panel_rng = torch.Generator().manual_seed(config.seed + 1086690071)
        self.fit_rng = torch.Generator().manual_seed(config.seed + 1560149207)
        self.ready = False
        self.version = self.updates = self.fe = self.round_id = 0

    @torch.no_grad()
    def prepare_auxiliary(self):
        if not self.ready:
            return None
        if self.model is None:
            samples = self.archive.sample_uniform(self.config.prior_samples, self.panel_rng)
            return samples.to(self.device), None
        samples = self.model.sample(self.config.prior_samples, self.panel_rng)
        return samples, self.model.action_logits(samples).log_softmax(-1).detach()

    def _fit(self):
        for _ in range(self.config.prior_steps):
            samples = self.archive.sample_uniform(self.config.prior_batch_size, self.fit_rng).to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            loss = empirical_prior_loss(self.model.action_logits(samples).log_softmax(-1), samples)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite prior fit loss')
            loss.backward()
            clip_joint_grad_norm(self.model.parameters(), 10.)
            self.optimizer.step()
            self.updates += 1
        self.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            # Score the updated prior on the entire training archive.
            elites = torch.tensor(self.archive.top_elites(), dtype=torch.long, device=self.device)
            chunks = elites.split(self.config.prior_batch_size)
            total_nll = sum(-self.model.log_prob(chunk).sum() for chunk in chunks)
            return total_nll.item() / elites.numel()

    def observe(self, solutions, fitness, round_id):
        changed = self.archive.add(solutions, fitness, round_id)
        self.fe += len(solutions)
        self.round_id = round_id
        due = self.fe >= self.config.prior_warmup_fe and round_id % self.config.prior_every == 0
        trained = due and self.model is not None
        nll, seconds = None, 0.
        if trained:
            start = perf_counter()
            nll = self._fit()
            seconds = perf_counter() - start
            self.version += 1
            self.ready = True
        elif self.model is None and (due or self.ready):
            if changed or not self.ready:
                self.version += 1
            self.ready = True
        return {
            'prior_fit_this_round': trained, 'prior_fit_train_nll': nll, 'prior_fit_val_nll': None,
            'prior_fit_seconds': seconds, 'prior_version_after': self.version,
            'prior_updates_total': self.updates, 'prior_archive_size': len(self.archive),
        }

    def state_dict(self):
        return {
            'mode': self.config.prior_mode, 'archive': self.archive.state_dict(),
            'ready': self.ready, 'version': self.version, 'updates': self.updates,
            'fe': self.fe, 'round_id': self.round_id,
            'panel_rng': self.panel_rng.get_state(), 'fit_rng': self.fit_rng.get_state(),
            'model': self.model.state_dict() if self.model is not None else None,
            'optimizer': self.optimizer.state_dict() if self.optimizer is not None else None,
        }

    def load_state_dict(self, state):
        learned = self.model is not None
        if (state['mode'] != self.config.prior_mode or (state['model'] is not None) != learned
                or (state['optimizer'] is not None) != learned):
            raise ValueError('Prior checkpoint does not match its configured mode')
        self.archive.load_state_dict(state['archive'])
        self.ready, self.version, self.updates = state['ready'], state['version'], state['updates']
        self.fe, self.round_id = state['fe'], state['round_id']
        self.panel_rng.set_state(state['panel_rng'].cpu())
        self.fit_rng.set_state(state['fit_rng'].cpu())
        if learned:
            self.model.load_state_dict(state['model'], strict=True)
            self.optimizer.load_state_dict(state['optimizer'])
