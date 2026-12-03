"""Optional preference transfer on the native RL-EDA training masks."""
import copy
import math

import torch

from utils.elite_replay import EliteReplayBuffer,sample_preference_winners
from utils.loss import preference_transfer_loss


REPLAY_FIELDS = (
    'fresh_policy_loss','replay_enabled','replay_pool_size','replay_buffer_size',
    'replay_valid_pairs','replay_fitness_gap_mean','replay_preference_margin_after',
    'replay_preference_loss_after','replay_loss_weighted',
)


def add_replay_options(parser):
    parser.add_argument('--replay-coef',type=float,default=0.,help='Preference-transfer coefficient; 0 disables replay')
    parser.add_argument('--replay-pool-size',type=int,default=512)
    parser.add_argument('--replay-capacity',type=int,default=128)
    parser.add_argument('--replay-topk',type=int,default=64)
    parser.add_argument('--replay-temperature',type=float,default=200.)
    parser.add_argument('--grad-clip',type=float,default=0.,help='Generator gradient norm cap; 0 preserves the original update')


def validate_replay_options(parser,args):
    if not math.isfinite(args.grad_clip) or args.grad_clip<0:
        parser.error('--grad-clip must be finite and nonnegative')
    if not math.isfinite(args.replay_coef) or args.replay_coef<0:
        parser.error('--replay-coef must be finite and nonnegative')
    if args.replay_coef==0:
        return
    if not args.replay_pool_size>=args.replay_capacity>=args.replay_topk>=1:
        parser.error('Replay requires pool size >= capacity >= topk >= 1')
    if not math.isfinite(args.replay_temperature) or args.replay_temperature<=0:
        parser.error('--replay-temperature must be finite and positive')
    if (args.type_problem not in ('QUBO','NK') or args.type_strategy!='RL_EDA'
            or args.train_pairing!='independent' or args.isUnivariate
            or args.knownIG or args.fixSamplingOrder or args.fixUpdateOrder or args.learnOrder
            or args.dropoutGen or args.dropoutTrain or args.coeff_dropout!=1
            or args.withoutCausalMaskTraining or args.modeCritic or args.shareParameters
            or args.mode_gibbs_sampling):
        parser.error('Preference transfer requires vanilla binary (sigma,sigma) RL-EDA with independent permutations')


class RLReplay:
    def __init__(self,args):
        self.args = args

    def reset(self,count):
        self.archives = [EliteReplayBuffer(self.args.replay_pool_size,self.args.replay_capacity,self.args.replay_topk)
                         for _ in range(count)]
        self.population = 0

    def select(self,strategy,endpoints,fitness):
        """Keep dense population dimensions for the upstream batched generator."""
        winners = endpoints.clone()
        selected = torch.zeros_like(fitness,dtype=torch.bool)
        gap = []
        elites = [buffer.select_elites() for buffer in self.archives]
        metrics = dict.fromkeys(REPLAY_FIELDS)
        metrics.update(replay_enabled=False,replay_pool_size=sum(map(len,self.archives)),
                       replay_buffer_size=sum(map(len,elites)),replay_valid_pairs=0,replay_loss_weighted=0.)
        for run,entries in enumerate(elites):
            seed = self.args.seed+104729*self.population+1000000007*21+15485863*run
            rng = torch.Generator(device='cpu').manual_seed(seed%(2**63-1))
            result = sample_preference_winners(fitness[run],entries,self.args.replay_temperature,rng)
            if result is not None:
                rows,solutions,_,gaps = result
                rows = rows.to(winners.device)
                winners[run,rows] = solutions.to(winners)
                selected[run,rows] = True
                gap.append(gaps)
        self.metrics = metrics
        self.behavior = None
        if gap:
            gaps = torch.cat(gap)
            self.winners,self.losers,self.selected = winners,endpoints,selected
            self.behavior = copy.deepcopy(strategy.generator).requires_grad_(False)
            for layer in getattr(self.behavior,'list_hidden_layer',()):
                layer.requires_grad_(False)
            metrics.update(replay_enabled=True,replay_valid_pairs=len(gaps),replay_fitness_gap_mean=gaps.mean().item())

    @staticmethod
    def _joint(probs,endpoint):
        return torch.where(endpoint==1,probs,1-probs).log().sum(-1,dtype=torch.double)

    def loss(self,strategy,dag,live_loser_probs):
        def score(model,endpoint):
            probs = model(endpoint,dag,strategy.mask_categorical)
            return -strategy.second_threshold(-strategy.first_threshold(probs))

        with torch.no_grad():
            old_winner = self._joint(score(self.behavior,self.winners),self.winners)[self.selected]
            old_loser = self._joint(score(self.behavior,self.losers),self.losers)[self.selected]
        live_winner = self._joint(score(strategy.generator,self.winners),self.winners)[self.selected]
        live_loser = self._joint(live_loser_probs,self.losers)[self.selected]
        loss,info = preference_transfer_loss(live_winner,live_loser,old_winner,old_loser,dimension=strategy.N)
        return loss,info['preference_margin']

    def finish(self,strategy,endpoints,fitness):
        strategy.last_update_metrics.update(self.metrics)
        # This variant never reads a stored generation context.
        for buffer,solutions,rewards in zip(self.archives,endpoints,fitness):
            buffer.add(solutions,rewards,solutions.new_empty(len(solutions),0),self.population)
        self.population += 1
        self.behavior = None
