"""Adaptive margin for empirical teachers with known fitness."""
import math

import torch


MARGIN_FIELDS = (
    'transfer_margin','transfer_margin_target','transfer_margin_status',
    'transfer_margin_base_anchors','transfer_margin_protected_fraction',
    'transfer_margin_retained_mean','transfer_unique_endpoints',
)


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
