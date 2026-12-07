"""Best-of-Traps instances, raw fitness, and exact optimum coverage."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


BOT_METRICS = ('best_normalized', 'optimal_modes_seen', 'optimal_mode_coverage',
               'first_optimum_fe', 'all_optima_fe')
FORMAT_VERSION = 1


def validate_shape(n, k, modes):
    if any(type(value) is not int for value in (n, k, modes)):
        raise ValueError('BoT n, k, and modes must be integers')
    if n < 1 or k < 2 or n % k or modes < 1 or (modes - 1).bit_length() > n:
        raise ValueError('BoT requires n > 0, k >= 2, k dividing n, and 1 <= modes <= 2**n')


def instance_filename(n, k, modes, instance):
    return f'bot_n{n}_k{k}_m{modes}_i{instance}.json'


class BestOfTraps:
    alphabet_size = 2
    maximize = True

    def __init__(self, n, k, modes, instance_id, instance_seed, permutations, optima):
        validate_shape(n, k, modes)
        if type(instance_seed) is not int or instance_seed < 0 or not str(instance_id):
            raise ValueError('BoT requires a nonnegative integer instance_seed and a nonempty instance_id')
        permutations, optima = torch.as_tensor(permutations), torch.as_tensor(optima)
        if permutations.shape != (modes, n) or optima.shape != (modes, n):
            raise ValueError('BoT permutations and optima must have shape [modes, n]')
        if not torch.equal(permutations.sort(dim=1).values, torch.arange(n, device=permutations.device).expand(modes, -1)):
            raise ValueError('Every BoT permutation must contain each variable index exactly once')
        if not ((optima == 0) | (optima == 1)).all() or len(optima.unique(dim=0)) != modes:
            raise ValueError('BoT optima must be distinct binary bitstrings')
        self.dimension, self.k, self.modes = n, k, modes
        self.instance_id, self.instance_seed = str(instance_id), instance_seed
        self.permutations = permutations.long().cpu().clone()
        self.optima = optima.long().cpu().clone()
        self._device_data = {}
        self.instance_metadata = {
            'format_version': FORMAT_VERSION, 'n': n, 'k': k, 'modes': modes,
            'instance_id': self.instance_id, 'instance_seed': instance_seed, 'raw_optimum': n,
        }
        self.instance_metadata['sha256'] = hashlib.sha256(self.to_bytes()).hexdigest()

    @classmethod
    def generated(cls, n, k, modes, instance_id, instance_seed):
        validate_shape(n, k, modes)
        if type(instance_seed) is not int or instance_seed < 0:
            raise ValueError('BoT instance_seed must be a nonnegative integer')
        label = hashlib.sha256(str(instance_id).encode('utf-8')).digest()
        entropy = [instance_seed, n, k, int.from_bytes(label, 'little')]
        permutations, optima, seen = [], [], set()
        for child in np.random.SeedSequence(entropy).spawn(modes):
            rng = np.random.default_rng(child)
            permutations.append(rng.permutation(n).tolist())
            while (target := tuple(rng.integers(0, 2, size=n).tolist())) in seen:
                pass
            seen.add(target)
            optima.append(target)
        return cls(n, k, modes, instance_id, instance_seed, permutations, optima)

    def to_bytes(self):
        data = {key: value for key, value in self.instance_metadata.items()
                if key not in ('sha256', 'source', 'raw_optimum')}
        data.update(permutations=self.permutations.tolist(), optima=self.optima.tolist())
        return (json.dumps(data, indent=2) + '\n').encode('utf-8')

    def write(self, path):
        path = Path(path)
        content = self.to_bytes()
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open('xb') as stream:
                stream.write(content)
        except FileExistsError:
            if path.read_bytes() != content:
                raise FileExistsError(f'Refusing to overwrite a different BoT instance: {path}') from None

    @classmethod
    def load(cls, path, *, n, k, modes):
        path = Path(path)
        raw = path.read_bytes()
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get('format_version') != FORMAT_VERSION:
            raise ValueError('Unsupported BoT instance format')
        try:
            instance = cls(*(data[key] for key in (
                'n', 'k', 'modes', 'instance_id', 'instance_seed', 'permutations', 'optima')))
        except (KeyError, TypeError, RuntimeError) as error:
            raise ValueError(f'Invalid BoT instance: {error}') from error
        if (instance.dimension, instance.k, instance.modes) != (n, k, modes):
            raise ValueError('BoT file n, k, or modes differs from CLI configuration')
        instance.instance_metadata.update(source=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest())
        return instance

    def evaluate(self, X):
        if X.ndim != 2 or X.shape[1] != self.dimension:
            raise ValueError('BoT expects a solution batch of shape [B, n]')
        if not ((X == 0) | (X == 1)).all():
            raise ValueError('BoT solutions must be binary')
        if X.device not in self._device_data:
            indices = self.permutations.to(X.device)
            targets = self.optima.to(X.device).gather(1, indices)
            self._device_data[X.device] = indices, targets
        indices, targets = self._device_data[X.device]
        k = self.k
        matches = X[:, indices].eq(targets)
        counts = matches.reshape(len(X), self.modes, self.dimension // k, k).sum(-1)
        scores = torch.where(counts == k, k, k - 1 - counts).sum(-1)
        return scores.amax(-1).float()


class OptimumCoverage:
    """Track exact targets and their discovery FE in evaluation order."""

    def __init__(self, benchmark):
        self.dimension = benchmark.dimension
        self.targets = {tuple(row) for row in benchmark.optima.tolist()}
        self.seen = set()
        self.first_fe = self.all_fe = None

    def observe(self, solutions, scores, fe_before, best):
        # Raw score n is necessary for a target, so only copy those rows.
        hits = (scores == self.dimension).nonzero(as_tuple=True)[0]
        for offset, row in zip(hits.tolist(), solutions[hits].tolist(), strict=True):
            target = tuple(row)
            if target not in self.targets or target in self.seen:
                continue
            self.seen.add(target)
            if self.first_fe is None:
                self.first_fe = fe_before + offset + 1
            if self.seen == self.targets:
                self.all_fe = fe_before + offset + 1
        return dict(best_normalized=best / self.dimension, optimal_modes_seen=len(self.seen),
                    optimal_mode_coverage=len(self.seen) / len(self.targets),
                    first_optimum_fe=self.first_fe, all_optima_fe=self.all_fe)
