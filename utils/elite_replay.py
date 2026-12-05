"""Bounded unique candidate pool with deterministic elite selection."""
import math

import torch


def sample_preference_winners(rewards, elites, temperature, generator):
    """Pick one strictly fitter historical winner for each eligible fresh row."""
    fitness = torch.tensor([entry['fitness'] for entry in elites],dtype=torch.double)
    rewards = rewards.detach().double().cpu()
    eligible = fitness[None,:]>rewards[:,None]
    rows = eligible.any(1).nonzero(as_tuple=True)[0]
    if not rows.numel():
        return None
    logits = ((fitness-fitness.max())/temperature).expand(len(rows),-1)
    probabilities = logits.masked_fill(~eligible[rows],-torch.inf).softmax(1)
    indices = torch.multinomial(probabilities,1,generator=generator).squeeze(1)
    winners = torch.stack([elites[index]['solution'] for index in indices.tolist()])
    return rows,winners,fitness[indices],fitness[indices]-rewards[rows]


class EliteReplayBuffer:
    def __init__(self, pool_size, capacity, topk, *, selection='diverse', action_sizes=None):
        if selection not in ('top','diverse'):
            raise ValueError('Replay selection must be top or diverse')
        if not pool_size>=capacity>=1:
            raise ValueError('Replay requires pool_size >= capacity >= 1')
        if selection=='diverse' and not capacity>=topk>=1:
            raise ValueError('Replay requires pool_size >= capacity >= topk >= 1')
        self.pool_size, self.capacity, self.topk = pool_size, capacity, topk
        self.selection = selection
        self.action_sizes = tuple(action_sizes) if action_sizes is not None else None
        self._pool = {}
        self._elites = None

    def __len__(self):
        return len(self._pool)

    @staticmethod
    def _key(solution):
        return bytes(solution.tolist())

    def _ranked(self):
        return sorted(self._pool.items(),key=lambda pair:(-pair[1]['fitness'],pair[0]))

    def _valid_solutions(self, solutions):
        if self.action_sizes is None:
            return ((solutions==0)|(solutions==1)).all()
        if solutions.dtype!=torch.long or solutions.shape[-1]!=len(self.action_sizes):
            return False
        sizes = solutions.new_tensor(self.action_sizes)
        return ((solutions>=0)&(solutions<sizes)).all()

    def add(self, solutions, rewards, generation_latents, round_id):
        if (solutions.ndim!=2 or generation_latents.ndim!=2
                or rewards.shape!=(len(solutions),) or len(generation_latents)!=len(solutions)):
            raise ValueError('Replay solutions, fitness and latents must share batch rows')
        if (not self._valid_solutions(solutions) or not torch.isfinite(rewards).all()
                or not torch.isfinite(generation_latents).all()):
            raise ValueError('Replay requires allowed categorical actions and finite fitness/latents')
        solutions = solutions.detach().to(device='cpu',dtype=torch.long)
        rewards = rewards.detach().double().cpu().tolist()
        generation_latents = generation_latents.detach().cpu()
        changed = False
        for solution,fitness,latent in zip(solutions,rewards,generation_latents):
            key = self._key(solution)
            if key in self._pool:
                continue
            self._pool[key] = {'solution':solution.clone(),'fitness':fitness,
                               'generation_latent':latent.clone(),'round_found':int(round_id)}
            changed = True
        if changed:
            if len(self)>self.pool_size:
                self._pool = dict(self._ranked()[:self.pool_size])
            self._elites = None

    def select_elites(self):
        if self._elites is not None:
            return self._elites
        ranked = [entry for _,entry in self._ranked()]
        if self.selection=='top':
            self._elites = tuple(ranked[:self.capacity])
            return self._elites
        top = min(self.topk,len(ranked))
        count = min(self.capacity,len(ranked))
        selected = list(range(top))
        if count>top:
            solutions = torch.stack([entry['solution'] for entry in ranked])
            # Counts have the same order as normalized Hamming distances.
            distances = (solutions[:,None,:]!=solutions[None,:top,:]).sum(-1).amin(-1)
            distances[:top] = -1
            while len(selected)<count:
                index = int(distances.argmax())  # Ranked order breaks distance ties.
                selected.append(index)
                distances = torch.minimum(distances,(solutions!=solutions[index]).sum(-1))
                distances[index] = -1
        self._elites = tuple(ranked[index] for index in selected)
        return self._elites

    def sample(self, batch_size, temperature, generator, *, include_latents=False):
        if batch_size<1 or not math.isfinite(temperature) or temperature<=0:
            raise ValueError('Replay batch size and temperature must be positive')
        elites = self.select_elites()
        if not elites:
            raise ValueError('Cannot sample empty replay buffer')
        fitness = torch.tensor([entry['fitness'] for entry in elites],dtype=torch.double)
        weights = ((fitness-fitness.max())/temperature).softmax(0)
        indices = torch.multinomial(weights,batch_size,replacement=True,generator=generator)
        entries = [elites[index] for index in indices.tolist()]
        solutions = torch.stack([entry['solution'] for entry in entries])
        result = solutions,fitness[indices],weights.square().sum().reciprocal().item()
        if include_latents:
            return (*result,torch.stack([entry['generation_latent'] for entry in entries]))
        return result

    def state_dict(self):
        entries = [{**entry,'solution':entry['solution'].clone(),
                    'generation_latent':entry['generation_latent'].clone()} for _,entry in self._ranked()]
        return {'version':1,'pool_size':self.pool_size,'capacity':self.capacity,
                'topk':self.topk,'selection':self.selection,'entries':entries}

    def load_state_dict(self, state):
        expected = (1,self.pool_size,self.capacity)
        if tuple(state.get(key) for key in ('version','pool_size','capacity'))!=expected:
            raise ValueError('Replay buffer version or capacity mismatch')
        if state.get('selection','diverse')!=self.selection:
            raise ValueError('Replay buffer selection mismatch')
        if self.selection=='diverse' and state.get('topk')!=self.topk:
            raise ValueError('Replay buffer topk mismatch')
        entries = state['entries']
        if len(entries)>self.pool_size:
            raise ValueError('Replay state exceeds candidate pool size')
        pool = {}
        for entry in entries:
            solution = entry['solution'].detach().cpu()
            latent = entry['generation_latent'].detach().cpu()
            fitness = float(entry['fitness'])
            if (solution.ndim!=1 or not self._valid_solutions(solution)
                    or latent.ndim!=1 or not torch.isfinite(latent).all() or not math.isfinite(fitness)):
                raise ValueError('Invalid replay entry')
            solution = solution.long()
            key = self._key(solution)
            if key in pool:
                raise ValueError('Duplicate solution in replay state')
            pool[key] = {'solution':solution.clone(),'fitness':fitness,
                         'generation_latent':latent.clone(),'round_found':int(entry['round_found'])}
        self._pool = pool
        self._elites = None
