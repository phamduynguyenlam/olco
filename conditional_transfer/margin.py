"""Adaptive margin for empirical teachers with known fitness."""
import math

import torch


MARGIN_FIELDS = (
    'transfer_margin','transfer_margin_target','transfer_margin_status',
    'transfer_margin_base_anchors','transfer_margin_protected_fraction',
    'transfer_margin_retained_mean','transfer_unique_endpoints',
)


def signed_margin(config, positive, past_fe):
    if config.margin_mode=='zero':
        return 0.
    if config.margin_mode=='negative-after-fe' and past_fe>=config.margin_negative_start_fe:
        return -positive
    return positive


class FixedMargin:
    def __init__(self, config):
        self.config,self.fe = config,0

    @property
    def margin(self):
        return signed_margin(self.config,max(self.config.margin_floor,self.config.transfer_delta),self.fe)

    def advance(self, batch_size, gaps=None, logits=None):
        return dict(transfer_margin=self.margin,transfer_margin_status='fixed')

    def observe(self, rewards):
        self.fe += len(rewards)

    def state_dict(self):
        return {'fe':self.fe}

    def load_state_dict(self, state):
        if type(state.get('fe')) is not int or state['fe']<0:
            raise ValueError('Invalid fixed margin checkpoint state')
        self.fe = state['fe']


class RetainedMassMargin:
    def __init__(self, config):
        self.config = config
        self.fe = 0
        self.margin = 0.

    def state_dict(self):
        return {'fe':self.fe,'margin':self.margin}

    def load_state_dict(self, state):
        if (not isinstance(state,dict) or type(state.get('fe')) is not int or state['fe']<0
                or not isinstance(state.get('margin'),(int,float)) or not math.isfinite(state['margin'])
                or state['margin']<0):
            raise ValueError('Invalid retained-mass margin checkpoint state')
        self.fe,self.margin = state['fe'],state['margin']

    def advance(self, batch_size, gaps=None, logits=None):
        self.fe += batch_size
        metrics = dict.fromkeys(MARGIN_FIELDS)
        metrics.update(transfer_margin=0.,transfer_margin_target=0.,transfer_margin_base_anchors=0,
                       transfer_margin_status='empty_archive',transfer_unique_endpoints=0)
        if gaps is None:
            self.margin = 0.
            return metrics

        log_prior = logits.expand_as(gaps)
        base = log_prior.masked_fill(gaps<=0,-torch.inf).logsumexp(dim=1)
        anchors = base.isfinite()
        count = int(anchors.sum())
        metrics['transfer_margin_base_anchors'] = count
        if count==0:
            self.margin = 0.
            metrics['transfer_margin_status'] = 'no_base_teacher'
            return metrics
        active_gaps,active_prior,base = gaps[anchors],log_prior[anchors],base[anchors]
        # Preserve inclusive retention at floating-point equality.
        log_required = math.log(self.config.transfer_margin_retain)-8*torch.finfo(base.dtype).eps

        def retained(margin):
            return active_prior.masked_fill(active_gaps<=margin,-torch.inf).logsumexp(dim=1)-base

        target = 0.
        if self.fe<=self.config.transfer_margin_warmup_fe:
            self.margin = 0.
            status = 'warmup'
        else:
            # Feasibility is monotone on the finite grid. Index zero is feasible.
            grid = torch.cat((gaps.new_zeros(1),gaps[gaps>0].unique(sorted=True)))
            low,high = 0,len(grid)-1
            while low<high:
                mid = (low+high+1)//2
                if int((retained(grid[mid])>=log_required).sum())/count>=self.config.transfer_margin_anchor_fraction:
                    low = mid
                else:
                    high = mid-1
            target = grid[low].item()
            self.margin = min(target,self.margin+self.config.transfer_margin_rise*(target-self.margin))
            status = 'active'
        achieved = retained(self.margin)
        metrics.update(transfer_margin=self.margin,transfer_margin_target=target,transfer_margin_status=status,
                       transfer_margin_protected_fraction=int((achieved>=log_required).sum())/count,
                       transfer_margin_retained_mean=achieved.exp().mean().item())
        return metrics


def warmup_range_margin(config, past_fe, warmup_fe, low, high):
    """Frozen historical range; strictly positive by default, including degenerate ranges."""
    progress = min(1.,max(0.,(past_fe-warmup_fe)/max(1,config.budget-warmup_fe)))
    fraction = config.margin_end_fraction+(config.margin_start_fraction-config.margin_end_fraction)*(1-progress)
    span = 0. if low is None else max(0.,high-low)
    return max(config.margin_floor,fraction*span) if past_fe>=warmup_fe else config.margin_floor


class WarmupRangeMargin:
    """Replay margin computed before a round, observed only after its actor update."""
    def __init__(self, config):
        self.config = config
        self.fe = 0
        self.low = self.high = None

    @property
    def margin(self):
        positive = warmup_range_margin(self.config,self.fe,self.config.transfer_margin_warmup_fe,self.low,self.high)
        return signed_margin(self.config,positive,self.fe)

    def advance(self, batch_size, gaps=None, logits=None):
        return dict(transfer_margin=self.margin,transfer_margin_target=self.margin,
                    transfer_margin_status='warmup' if self.fe<self.config.transfer_margin_warmup_fe else 'active')

    def observe(self, rewards):
        values = rewards.detach().double().cpu().tolist()
        remaining = max(0,self.config.transfer_margin_warmup_fe-self.fe)
        for value in values[:remaining]:
            if self.config.problem=='nasbench101' and value==0:
                continue
            self.low = value if self.low is None else min(self.low,value)
            self.high = value if self.high is None else max(self.high,value)
        self.fe += len(values)

    def state_dict(self):
        return dict(fe=self.fe,low=self.low,high=self.high)

    def load_state_dict(self, state):
        low,high = state.get('low'),state.get('high')
        if (type(state.get('fe')) is not int or state['fe']<0 or (low is None)!=(high is None)
                or (low is not None and (not math.isfinite(low) or not math.isfinite(high) or low>high))):
            raise ValueError('Invalid warmup-range margin checkpoint state')
        self.fe,self.low,self.high = state['fe'],low,high
