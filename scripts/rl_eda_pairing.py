"""Standalone population pairing helper copied to upstream utils/ot_pairing.py.

No dependence on the parent OLCO package. Bank and matching use distinct local
CPU generators, so they neither consume rollout RNG nor affect each other's bank.
"""
import hashlib
import copy
import math
from time import perf_counter
import torch
from dataclasses import dataclass
from utils.soft_coupling import normalize_plan,validate_alpha,SOFT_FIELDS
from collections import deque
try:
    from .rl_eda_cost import column_cost, output_forward, reference_gradient, upper_tail_scores, expected_improvement_scores, best_of_two_scores, entropy_fitness_column, population_bank_scores
except ImportError:
    from utils.cost import column_cost, output_forward, reference_gradient, upper_tail_scores, expected_improvement_scores, best_of_two_scores, entropy_fitness_column, population_bank_scores


@torch.no_grad()
def sinkhorn(cost, epsilon=.1, max_iters=200, tol=1e-6):
    if cost.ndim != 2 or cost.shape[0] != cost.shape[1] or not torch.isfinite(cost).all():
        raise ValueError('Sinkhorn expects a finite square cost matrix')
    if not math.isfinite(epsilon) or epsilon <= 0 or max_iters < 1:
        raise ValueError('Invalid Sinkhorn epsilon/iteration limit')
    n = len(cost)
    kernel = -cost.double()/epsilon
    log_r = torch.zeros(n, device=cost.device, dtype=torch.double)
    log_s = torch.zeros_like(log_r)
    log_mass = -math.log(n)
    for iteration in range(1, max_iters+1):
        log_r = log_mass-torch.logsumexp(kernel+log_s[None, :], dim=1)
        log_s = log_mass-torch.logsumexp(kernel+log_r[:, None], dim=0)
        plan = (kernel+log_r[:, None]+log_s[None, :]).exp()
        error = max((plan.sum(0)-1/n).abs().max().item(), (plan.sum(1)-1/n).abs().max().item())
        if error <= tol:
            break
    return plan, error, iteration


def entropy_transport(fitness, entropy):
    """Maximize entropy projection subject to uniform-bank fitness baseline.

    Inputs are maximize-direction scores, not minimization costs. Return an
    unregularized balanced coupling with mass 1, solved independently per run.
    Rescaling improves numerical conditioning without changing the problem.
    """
    import numpy as np
    from scipy.optimize import linprog
    A = np.asarray(fitness, dtype=np.float64)
    E = np.asarray(entropy, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or E.shape != A.shape or not A.size:
        raise ValueError('Entropy LP requires two equally sized square score matrices')
    if not np.isfinite(A).all() or not np.isfinite(E).all():
        raise ValueError('Entropy LP scores must be finite')
    n = len(A)
    centered = A-A.mean()
    a_scale = np.abs(centered).max() or 1.
    e_scale = np.abs(E).max() or 1.
    rows = np.repeat(np.eye(n), n, axis=1)
    cols = np.tile(np.eye(n), (1, n))
    result = linprog(-E.ravel()/e_scale,
                     A_ub=-centered.reshape(1,-1)/a_scale, b_ub=[0.],
                     A_eq=np.concatenate((rows,cols)), b_eq=np.full(2*n,1/n),
                     bounds=(0,None), method='highs',
                     options={'primal_feasibility_tolerance': 1e-9,
                              'dual_feasibility_tolerance': 1e-9})
    if not result.success:
        raise RuntimeError('Entropy LP failed: '+result.message)
    plan = result.x.reshape(n,n).clip(min=0)
    error = max(np.abs(plan.sum(0)-1/n).max(),np.abs(plan.sum(1)-1/n).max())
    slack = float((plan*A).sum()-A.mean())
    if error > 1e-7 or slack/a_scale < -1e-7:
        raise RuntimeError('Entropy LP solution violates numerical feasibility checks')
    return plan, {
        'lp_fitness_baseline': float(A.mean()),
        'lp_fitness_expected': float((plan*A).sum()),
        'lp_fitness_slack': slack,
        'lp_entropy_baseline': float(E.mean()),
        'lp_entropy_expected': float((plan*E).sum()),
        'lp_dual_lambda': float(-result.ineqlin.marginals[0]*e_scale/a_scale),
        'lp_marginal_error': float(error), 'lp_iters': int(result.nit),
    }


def decompose_coupling(plan):
    """Birkhoff decomposition of B*Gamma; no Hungarian rounding of the LP.

    Return weights and entire bijections, checking reconstruction after dropping
    at most numerical residual mass. Sampling these weights preserves the plan
    in expectation up to the reported numerical tolerance.
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    plan = np.asarray(plan,dtype=np.float64)
    n = len(plan)
    if plan.shape != (n,n) or not np.isfinite(plan).all() or (plan < 0).any():
        raise ValueError('Invalid coupling for Birkhoff decomposition')
    target = n*plan
    if max(np.abs(target.sum(0)-1).max(),np.abs(target.sum(1)-1).max()) > 1e-7:
        raise ValueError('Coupling must have uniform 1/B marginals')
    residual = target.copy()
    weights, permutations = [], []
    for _ in range(n*n+1):
        if residual.sum()/n <= 1e-10:
            break
        rows, cols = linear_sum_assignment(np.where(residual > 0,0.,1.))
        weight = float(residual[rows,cols].min())
        if weight <= 0:
            break
        permutation = np.empty(n,dtype=np.int64)
        permutation[rows] = cols
        weights.append(weight)
        permutations.append(permutation)
        residual[rows,cols] -= weight
    if not weights:
        raise RuntimeError('Could not decompose entropy coupling')
    weights = np.asarray(weights)
    weights /= weights.sum()
    reconstructed = np.zeros_like(target)
    for weight, cols in zip(weights,permutations):
        reconstructed[np.arange(n),cols] += weight
    error = float(np.abs(reconstructed-target).max())
    if error > 1e-7:
        raise RuntimeError('Birkhoff decomposition reconstruction failed')
    return weights, permutations, error


@dataclass
class SoftContexts:
    bank: torch.Tensor
    alpha: torch.Tensor


def soft_loss(strategy,X,old_actions,old_probs,weights,contexts,chunk_size=1,backward=True):
    """Column-chunked binary surrogate, axes [run,solution,bit], no optimizer step."""
    runs,batch,n=X.shape
    bank,alpha=contexts.bank.detach(),contexts.alpha.detach()
    validate_alpha(alpha,(runs,batch,bank.shape[1]))
    if chunk_size<1:
        raise ValueError('soft-coupling-chunk-size must be positive')
    old_actions,old_probs,weights=(t.detach() for t in (old_actions,old_probs,weights))
    total=kl_total=actor_total=0.
    for start in range(0,bank.shape[1],chunk_size):
        terms=[]
        for m in range(start,min(start+chunk_size,bank.shape[1])):
            masks=bank[:,m:m+1].expand(-1,batch,-1,-1)
            p=strategy.generator(X,masks,strategy.mask_categorical)
            p=-strategy.second_threshold(-strategy.first_threshold(p))
            if p.shape!=X.shape:
                p=p.reshape_as(X)
            active=alpha[:,:,m]>0
            if not active.any():
                continue
            q=p[active]
            observed=torch.where(X[active]==1,q,1-q)
            ratio=observed/old_actions[active]
            a=old_probs[active]
            kl=torch.distributions.kl_divergence(torch.distributions.Bernoulli(probs=a),
                                                torch.distributions.Bernoulli(probs=q))
            mass=alpha[:,:,m][active].unsqueeze(-1)
            rank=weights.expand(runs,batch)[active].unsqueeze(-1)
            actor=-(mass*rank*ratio).sum()/(runs*batch*n)
            divergence=(mass*kl).sum()/(runs*batch*n)
            contribution=actor+strategy.beta*divergence
            if not torch.isfinite(contribution) or not torch.isfinite(ratio).all():
                raise FloatingPointError('Nonfinite active soft RL-EDA contribution')
            terms.append(contribution)
            kl_total+=divergence.detach().item()
            actor_total+=actor.detach().item()
        if terms:
            chunk=sum(terms)
            total+=chunk.detach().item()
            if backward:
                chunk.backward()
            del chunk,terms
    return X.new_tensor(total),X.new_tensor(kl_total),actor_total


class PopulationPairing:
    def __init__(self, mode='independent', seed=0, epsilon=.1, max_iters=200, refresh='population', cost='nll', refresh_every=1,
                 tail_window=10, tail_quantile=.8, tail_temp_floor=1., bank_filter='none', candidates=None):
        if refresh not in ('population', 'epoch'):
            raise ValueError('Unknown pairing refresh interval')
        self.mode, self.seed, self.epsilon, self.max_iters = mode, seed, epsilon, max_iters
        self.refresh = refresh
        if mode=='sinkhorn-soft' and (not math.isfinite(epsilon) or epsilon<=0 or max_iters<1):
            raise ValueError('Invalid Sinkhorn epsilon/iteration limit')
        if mode == 'entropy-lp' and cost == 'nll':
            cost = 'entropy-fitness'
        if (mode == 'entropy-lp') != (cost == 'entropy-fitness'):
            raise ValueError('entropy-lp requires entropy-fitness scores and vice versa')
        self.cost, self.refresh_every = cost, refresh_every
        if cost not in ('nll', 'alignment', 'conditional-kl', 'upper-tail-alignment', 'ei-alignment', 'best-of-two-alignment', 'entropy-fitness') or refresh_every < 1:
            raise ValueError('Invalid pairing cost/refresh interval')
        self.population = 0
        self.epoch_records = []
        self.cost_generator = None
        self.context = None
        if tail_window < 1 or not 0 < tail_quantile < 1 or not math.isfinite(tail_temp_floor) or tail_temp_floor <= 0:
            raise ValueError('Invalid upper-tail window/quantile/temperature floor')
        self.tail_history = deque(maxlen=tail_window)
        self.tail_quantile, self.tail_temp_floor = tail_quantile, tail_temp_floor
        self.tail_metrics = {}
        self.ei_zero_counts = None
        self.ei_populations = 0
        if bank_filter not in ('none', 'low-pop-likelihood') or (candidates is not None and candidates < 1):
            raise ValueError('Invalid bank filter/candidate count')
        if mode == 'independent' and (bank_filter != 'none' or candidates is not None):
            raise ValueError('Bank filtering/candidates require a bank pairing mode')
        self.bank_filter, self.candidates = bank_filter, candidates

    def rng(self, stream, epoch=None):
        seed = (int(self.seed)+104729*self.population+1000000007*stream
                + (0 if epoch is None else 1000000000039*(epoch+1))) % (2**63-1)
        return torch.Generator(device='cpu').manual_seed(seed)

    @torch.no_grad()
    def begin_population(self, strategy, X=None, fitness=None, generation_masks=None, old_probs=None, old_actions=None):
        self.epoch_records = []
        self.cost_generator = (copy.deepcopy(strategy.generator).eval().requires_grad_(False)
                               if self.mode != 'independent' and self.refresh == 'epoch' else None)
        self.context = None
        self.tail_metrics = {}
        if self.mode != 'independent' and self.cost != 'nll':
            if X is None or old_probs is None or old_actions is None:
                raise ValueError('Missing sorted generation-context pairing data')
            self.context = {'old_probs': old_probs.detach(), 'old_actions': old_actions.detach()}
            if self.cost in ('alignment', 'upper-tail-alignment', 'ei-alignment', 'best-of-two-alignment', 'entropy-fitness'):
                signal = fitness
                if self.cost in ('best-of-two-alignment', 'entropy-fitness'):
                    signal = best_of_two_scores(fitness)
                    self.tail_metrics = {
                        'best_of_two_score_mean': signal.mean(1).cpu().tolist(),
                        'best_of_two_positive_fraction': (signal > 0).float().mean(1).cpu().tolist(),
                        'best_of_two_all_zero': (~(signal > 0).any(1)).cpu().tolist(),
                    }
                if self.cost in ('upper-tail-alignment', 'ei-alignment'):
                    if self.cost == 'ei-alignment':
                        signal, self.tail_metrics = expected_improvement_scores(fitness, self.tail_history, self.tail_quantile)
                        zeros = torch.tensor(self.tail_metrics['ei_all_zero'], dtype=torch.long)
                        if self.ei_zero_counts is None:
                            self.ei_zero_counts = torch.zeros_like(zeros)
                        self.ei_zero_counts += zeros
                        self.ei_populations += 1
                        self.tail_metrics['ei_all_zero_rate'] = (self.ei_zero_counts.double()/self.ei_populations).tolist()
                        self.tail_metrics['ei_populations'] = self.ei_populations
                    else:
                        signal, self.tail_metrics = upper_tail_scores(fitness, self.tail_history,
                                                                     self.tail_quantile, self.tail_temp_floor)
                    # Append AFTER freezing the thresholds and signal, never within epochs.
                    self.tail_history.append(fitness.detach().cpu().clone())
                generator = self.cost_generator if self.cost_generator is not None else strategy.generator
                q, hidden, derivative = output_forward(generator, X, generation_masks, strategy)
                self.context['reference'] = reference_gradient(hidden, q, derivative, X, signal,
                    stable_center=self.cost in ('upper-tail-alignment', 'ei-alignment'),
                    center=self.cost not in ('best-of-two-alignment', 'entropy-fitness'))
                if self.cost == 'entropy-fitness':
                    fw, fb = self.context['reference']
                    self.tail_metrics['fitness_reference_norm'] = (fw.square().sum((1,2))+fb.square().sum(1)).sqrt().cpu().tolist()
                    observed = torch.where(X == 1,q,1-q)
                    surprisal = -observed.log().mean(-1)
                    self.context['entropy_reference'] = reference_gradient(
                        hidden,q,derivative,X,surprisal,center=False)
                    w, b = self.context['entropy_reference']
                    self.tail_metrics['entropy_reference_norm'] = (w.square().sum((1,2))+b.square().sum(1)).sqrt().cpu().tolist()
                    self.tail_metrics['generation_surprisal_mean'] = surprisal.mean(1).cpu().tolist()
                if self.cost == 'best-of-two-alignment':
                    w, b = self.context['reference']
                    self.tail_metrics['best_of_two_reference_norm'] = (w.square().sum((1,2))+b.square().sum(1)).sqrt().cpu().tolist()
                if self.cost in ('upper-tail-alignment', 'ei-alignment'):
                    w, b = self.context['reference']
                    self.tail_metrics['tail_reference_norm'] = (w.square().sum((1,2))+b.square().sum(1)).sqrt().cpu().tolist()

    def finish_epochs(self):
        records = self.epoch_records
        if not records:
            raise RuntimeError('No epoch pairing records')
        if self.mode=='sinkhorn-soft':
            result={**records[-1],'pairing_epochs':records.copy(),'pairing_refreshes':len(records),
                'pairing_seconds':sum(r['pairing_seconds'] for r in records),
                'pairing_marginal_error':max(r['pairing_marginal_error'] for r in records),
                'pairing_iters':max(r['pairing_iters'] for r in records)}
            for key in SOFT_FIELDS:
                result[key]=(all(r[key] for r in records) if key=='pairing_converged' else
                             max(r[key] for r in records) if 'error' in key else
                             sum(r[key] for r in records)/len(records))
            self.population+=1
            self.cost_generator=self.context=None
            self.epoch_records=[]
            return result
        result = {**records[-1], 'pairing_epochs': records.copy(), 'pairing_refreshes': len(records),
                  'pairing_seconds': sum(r['pairing_seconds'] for r in records),
                  'pairing_marginal_error': max(r['pairing_marginal_error'] for r in records),
                  'pairing_iters': max(r['pairing_iters'] for r in records),
                  'pairing_columns_valid': all(r['pairing_columns_valid'] for r in records),
                  'pairing_mean_cost': sum(r['pairing_mean_cost'] for r in records)/len(records),
                  'pairing_matched_cost': sum(r['pairing_matched_cost'] for r in records)/len(records)}
        self.population += 1
        self.cost_generator = None
        self.context = None
        self.epoch_records = []
        return result

    @torch.no_grad()
    def match(self, strategy, sorted_population, epoch=None, cost_generator=None):
        if self.mode == 'independent':
            return None, {}
        if self.mode not in ('random-bank', 'sinkhorn', 'sinkhorn-soft', 'hungarian', 'entropy-lp'):
            raise ValueError('Unknown pairing mode')
        device = sorted_population.device
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        started = perf_counter()
        runs, batch, n = sorted_population.shape
        candidate_count = batch if self.candidates is None else self.candidates
        if candidate_count < batch or (self.bank_filter != 'none' and candidate_count <= batch):
            raise ValueError('Candidate count must be >= B; low-pop-likelihood requires M > B')
        orders = torch.rand(runs, candidate_count, n, generator=self.rng(1, epoch)).argsort(-1)
        candidate_hash = hashlib.sha256(orders.numpy().tobytes()).hexdigest()
        P = torch.nn.functional.one_hot(orders.to(device), n).float()
        A = torch.ones(n, n, device=device).triu(1)
        bank = P.transpose(-1, -2) @ A @ P
        generator = (cost_generator if cost_generator is not None else
                     self.cost_generator if self.cost_generator is not None else strategy.generator)
        candidate_log_probs, scores = None, None
        # Cache reverse-NLL scores: filtering and NLL matching share forwards.
        # Old default non-NLL modes do not incur extra likelihood forwards.
        if self.cost == 'nll' or self.candidates is not None or self.bank_filter != 'none':
            candidate_log_probs = sorted_population.new_empty(runs,batch,candidate_count)
            for column in range(candidate_count):
                masks = bank[:,column:column+1].expand(-1,batch,-1,-1)
                candidate_log_probs[:,:,column] = column_cost('nll',generator,sorted_population,masks,strategy)
            if not torch.isfinite(candidate_log_probs).all():
                raise FloatingPointError('Nonfinite candidate likelihoods')
            scores = population_bank_scores(-candidate_log_probs,n)
        selected = (scores.argsort(dim=1,stable=True)[:,:batch] if self.bank_filter != 'none' else
                    torch.arange(batch,device=device).expand(runs,-1))
        bank = bank.gather(1,selected[:,:,None,None].expand(-1,-1,n,n))
        selected_orders = orders.gather(1,selected.cpu()[:,:,None].expand(-1,-1,n))
        # Rows remain exactly the fitness-sorted input_pop order.
        costs = sorted_population.new_empty(runs, batch, batch)
        fitness_scores = torch.empty_like(costs) if self.mode == 'entropy-lp' else None
        for column in range(batch):
            masks = bank[:, column:column+1].expand(-1, batch, -1, -1)
            if self.mode == 'entropy-lp':
                a, e = entropy_fitness_column(generator,sorted_population,masks,strategy,self.context)
                fitness_scores[:,:,column] = a
                costs[:,:,column] = -e
            elif self.cost == 'nll':
                costs[:,:,column] = candidate_log_probs.gather(2,selected[:,None,:].expand(-1,batch,-1))[:,:,column]
            else:
                costs[:, :, column] = column_cost(self.cost, generator, sorted_population, masks, strategy, self.context)
        if not torch.isfinite(costs).all():
            raise FloatingPointError('Nonfinite pairing costs')
        if self.mode=='sinkhorn-soft':
            alphas,plans,records=[],[],[]
            for run in range(runs):
                plan,error,count=sinkhorn(costs[run],self.epsilon,self.max_iters)
                alpha,record=normalize_plan(plan,costs[run],self.epsilon,count)
                plans.append(plan);alphas.append(alpha);records.append(record)
            if device.type=='cuda':
                torch.cuda.synchronize(device)
            info={key:(all(r[key] for r in records) if key=='pairing_converged' else
                       max(r[key] for r in records) if 'error' in key or key=='pairing_iters' else
                       sum(r[key] for r in records)/runs) for key in records[0]}
            info.update(train_pairing=self.mode,pairing_seconds=perf_counter()-started,
                pairing_columns_valid=None,pairing_columns=None,pairing_matched_cost=None,
                pairing_mean_cost=costs.mean().item(),pairing_population=self.population,
                pairing_bank_sha256=hashlib.sha256(selected_orders.numpy().tobytes()).hexdigest(),
                pairing_candidate_bank_sha256=candidate_hash,
                pairing_bank_filter=self.bank_filter,pairing_candidates=candidate_count,
                pairing_bank_selected_columns=selected.cpu().tolist(),
                pairing_candidate_scores=None if scores is None else scores.cpu().tolist(),
                pairing_bank_max_score=None if scores is None else scores.gather(1,selected).amax(1).cpu().tolist(),
                pairing_candidates_negative_score=None if scores is None else (scores<0).sum(1).cpu().tolist(),
                pairing_plan=torch.stack(plans).cpu().tolist(),pairing_alpha=torch.stack(alphas).cpu().tolist(),
                coupling_shape=[runs,batch,batch],coupling_convention='Gamma marginals 1/B; alpha row sums 1',
                pairing_errors_per_run=[r['pairing_marginal_error'] for r in records],
                pairing_iters_per_run=[r['pairing_iters'] for r in records],
                pairing_refresh=self.refresh,pairing_refreshes=1,pairing_epoch=epoch,
                pairing_cost=self.cost,pairing_refresh_every=self.refresh_every,
                pairing_cost_reference='population-snapshot',ot_eps=self.epsilon,ot_max_iters=self.max_iters)
            info.update(self.tail_metrics)
            if epoch is None:
                self.population+=1
            else:
                self.epoch_records.append(info)
            return SoftContexts(bank.detach(),torch.stack(alphas).detach()),info
        errors, iterations, assignment, selected_mass = [], [], [], []
        random_rng = self.rng(2, epoch)
        coupling_rng = self.rng(3, epoch)
        lp_records = []
        if self.mode in ('sinkhorn', 'hungarian'):
            from scipy.optimize import linear_sum_assignment
        for run in range(runs):
            if self.mode == 'random-bank':
                columns = torch.randperm(batch, generator=random_rng).to(device)
                errors.append(0.)
                iterations.append(0)
                selected_mass.append(0.)
            elif self.mode == 'entropy-lp':
                a = fitness_scores[run].double().cpu().numpy()
                e = -costs[run].double().cpu().numpy()
                plan, record = entropy_transport(a,e)
                weights, permutations, reconstruction_error = decompose_coupling(plan)
                selected_component = int(torch.multinomial(torch.from_numpy(weights),1,generator=coupling_rng).item())
                cols = permutations[selected_component]
                columns = torch.as_tensor(cols,device=device)
                record.update(lp_plan=plan.tolist(), lp_mixture_weights=weights.tolist(),
                              lp_mixture_columns=[p.tolist() for p in permutations],
                              lp_mixture_selected=selected_component, lp_reconstruction_error=reconstruction_error,
                              lp_fitness_sampled=float(a[list(range(batch)),cols].mean()),
                              lp_entropy_sampled=float(e[list(range(batch)),cols].mean()),
                              lp_constraint_scope='expectation-over-sampled-permutations')
                record['lp_fitness_mixture_expected'] = float(sum(
                    w*a[list(range(batch)),p].mean() for w,p in zip(weights,permutations)))
                record['lp_entropy_mixture_expected'] = float(sum(
                    w*e[list(range(batch)),p].mean() for w,p in zip(weights,permutations)))
                lp_records.append(record)
                errors.append(record['lp_marginal_error'])
                iterations.append(record['lp_iters'])
                selected_mass.append(float(plan[list(range(batch)),cols].sum()))
            elif self.mode == 'sinkhorn':
                plan, error, count = sinkhorn(costs[run], self.epsilon, self.max_iters)
                rows, cols = linear_sum_assignment(-plan.cpu().numpy())
                columns = torch.empty(batch, device=device, dtype=torch.long)
                columns[torch.as_tensor(rows, device=device)] = torch.as_tensor(cols, device=device)
                errors.append(error)
                iterations.append(count)
                selected_mass.append(plan[torch.arange(batch, device=device), columns].sum().item())
            else:
                rows, cols = linear_sum_assignment(costs[run].cpu().numpy())
                columns = torch.empty(batch, device=device, dtype=torch.long)
                columns[torch.as_tensor(rows, device=device)] = torch.as_tensor(cols, device=device)
                errors.append(0.)
                iterations.append(0)
                selected_mass.append(0.)
            if not torch.equal(columns.sort().values, torch.arange(batch, device=device)):
                raise RuntimeError('Pairing must use every bank column exactly once per run')
            assignment.append(columns)
        columns = torch.stack(assignment)
        matched = bank.gather(1, columns[:, :, None, None].expand(-1, -1, n, n)).detach()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        info = {'train_pairing': self.mode, 'pairing_seconds': perf_counter()-started,
                'pairing_marginal_error': max(errors), 'pairing_iters': max(iterations),
                'pairing_columns_valid': True, 'pairing_population': self.population,
                'pairing_columns': columns.cpu().tolist(), 'pairing_errors_per_run': errors,
                'pairing_iters_per_run': iterations, 'pairing_selected_mass': selected_mass,
                'pairing_mean_cost': costs.mean().item(),
                'pairing_matched_cost': costs.gather(2, columns[:, :, None]).mean().item(),
                'pairing_bank_sha256': hashlib.sha256(selected_orders.numpy().tobytes()).hexdigest(),
                'pairing_candidate_bank_sha256': candidate_hash,
                'pairing_bank_filter': self.bank_filter, 'pairing_candidates': candidate_count,
                'pairing_bank_selected_columns': selected.cpu().tolist(),
                'pairing_candidate_scores': None if scores is None else scores.cpu().tolist(),
                'pairing_bank_max_score': None if scores is None else scores.gather(1,selected).amax(1).cpu().tolist(),
                'pairing_candidates_negative_score': None if scores is None else (scores < 0).sum(1).cpu().tolist()}
        info.update(pairing_refresh=self.refresh, pairing_refreshes=1, pairing_epoch=epoch,
                    pairing_cost=self.cost, pairing_refresh_every=self.refresh_every,
                    pairing_cost_reference='population-snapshot' if epoch is not None else 'population-current')
        info.update(self.tail_metrics)
        if lp_records:
            info['entropy_lp_per_run'] = lp_records
        if epoch is None:
            self.population += 1
        else:
            self.epoch_records.append(info)
        return matched, info
