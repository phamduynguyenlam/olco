"""Detached pairing costs; deployed as upstream utils/cost.py.

Alignment uses only per-variable output weights/bias. Reference signals use
generation contexts; best-of-two uses uncentered pairwise improvement scores.
g_im maximizes rank*observed_probability/generation_denominator - beta*KL,
averaged over bits. This is not an unbiased out-of-batch fitness predictor.
"""
import math
import torch


@torch.no_grad()
def upper_tail_scores(fitness, history, quantile=.8, temp_floor=1.):
    """Thresholds use PRIOR populations only, independently for each run.

    With no past population, return a constant .5 (zero centered reference).
    Current fitness must be appended to history only after calling this function.
    """
    if not history:
        return torch.full_like(fitness, .5), {'tail_warmup': True, 'tail_history_populations': 0,
                                            'tail_threshold': None, 'tail_temperature': None}
    past = torch.stack(list(history), 1).double().reshape(fitness.shape[0], -1)
    threshold = torch.quantile(past, quantile, dim=1)
    temperature = (.5*(torch.quantile(past, .9, dim=1)-torch.quantile(past, .5, dim=1))).clamp_min(temp_floor)
    scores = ((fitness.detach().double().cpu()-threshold[:, None])/temperature[:, None]).sigmoid().to(fitness)
    return scores, {'tail_warmup': False, 'tail_history_populations': len(history),
                    'tail_threshold': threshold.tolist(), 'tail_temperature': temperature.tolist(),
                    'tail_score_mean': scores.mean(1).cpu().tolist(),
                    'tail_batch_exceedance': (fitness.detach().cpu()>threshold[:,None]).float().mean(1).tolist()}


@torch.no_grad()
def expected_improvement_scores(fitness, history, quantile=.8):
    """Positive improvement over a per-run threshold from prior populations only."""
    if not history:
        scores = torch.zeros_like(fitness)
        threshold = None
    else:
        past = torch.stack(list(history), 1).double().reshape(fitness.shape[0], -1)
        threshold = torch.quantile(past, quantile, dim=1)
        scores = (fitness.detach().double().cpu()-threshold[:, None]).clamp_min(0).to(fitness)
    all_zero = ~(scores > 0).any(1)
    return scores, {
        'tail_warmup': not bool(history), 'tail_history_populations': len(history),
        'tail_threshold': None if threshold is None else threshold.tolist(),
        'ei_score_mean': scores.mean(1).cpu().tolist(),
        'ei_positive_fraction': (scores > 0).float().mean(1).cpu().tolist(),
        'ei_all_zero': all_zero.cpu().tolist(),
    }


@torch.no_grad()
def best_of_two_scores(fitness):
    """Mean positive margin against other batch members, separately per run.

    No sample-mean baseline: the opponent already supplies the baseline.
    A singleton has no opponent and therefore receives zero signal.
    """
    batch = fitness.shape[1]
    if batch < 2:
        return torch.zeros_like(fitness)
    margins = (fitness.detach()[:, :, None]-fitness.detach()[:, None, :]).clamp_min(0)
    return margins.sum(-1)/(batch-1)


def bounded(strategy, p):
    return -strategy.second_threshold(-strategy.first_threshold(p))


@torch.no_grad()
def population_bank_scores(nll, dimension):
    """Worst log-likelihood ratio to whole-solution candidate mixture.

    nll must be POSITIVE mean negative log probability, independently of the
    reversed-sign `nll` pairing cost. Axes: [runs, evaluated solutions, orders].
    """
    log_q = -dimension*nll.double()
    log_q_ref = torch.logsumexp(log_q, dim=2, keepdim=True)-math.log(nll.shape[2])
    return (log_q-log_q_ref).amax(dim=1)


@torch.no_grad()
def output_forward(generator, X, masks, strategy):
    if getattr(generator, 'linear', False) or getattr(generator, 'shareParameters', False):
        raise ValueError('Alignment requires vanilla NeuralNet with per-variable output layer')
    captured = {}
    def hook(layer, args, output):
        captured['hidden'] = args[0].detach()
        captured['logits'] = output.detach()
    handle = generator.output_layer.register_forward_hook(hook)
    try:
        p = generator(X, masks, strategy.mask_categorical)
    finally:
        handle.remove()
    hidden, logits = captured['hidden'], captured['logits']
    if logits.shape != p.shape:
        logits = logits.squeeze(-1)
    if hidden.shape[:3] != X.shape or logits.shape != X.shape:
        raise ValueError('Unexpected upstream output-layer shapes')
    # Thresholds have zero derivative outside (.001,.999); upstream uses the
    # boundary derivative at equality is also zero (torch.nn.Threshold).
    raw = logits.sigmoid()
    q = bounded(strategy, p)
    derivative = raw*(1-raw)*((raw > strategy.epsilon) & (raw < 1-strategy.epsilon))
    return q, hidden, derivative


@torch.no_grad()
def reference_gradient(hidden, q, derivative, X, fitness, stable_center=False, center=True):
    if not center:
        centered = fitness
    elif stable_center:
        shifted = fitness-fitness[:, :1]
        centered = shifted-shifted.mean(1, keepdim=True)
    else:
        centered = fitness-fitness.mean(1, keepdim=True)
    observed = torch.where(X == 1, q, 1-q)
    coefficient = centered[:, :, None]*(2*X-1)*derivative/observed
    batch = X.shape[1]
    return ((coefficient[:, :, :, None]*hidden).sum(1)/batch,
            coefficient.sum(1)/batch)


@torch.no_grad()
def alignment_cost(hidden, q, derivative, X, old_probs, old_actions, ranks, beta, reference):
    coefficient = (ranks[None, :, None]*(2*X-1)/old_actions
                   - beta*(q-old_probs)/(q*(1-q))) * derivative / X.shape[-1]
    ref_weight, ref_bias = reference
    projections = (hidden*ref_weight[:, None]).sum(-1)+ref_bias[:, None]
    return -(coefficient*projections).sum(-1)


@torch.no_grad()
def entropy_fitness_column(generator, X, masks, strategy, context):
    """Two maximize-direction projections from ONE forward per bank column."""
    q, hidden, derivative = output_forward(generator, X, masks, strategy)
    args = (hidden, q, derivative, X, context['old_probs'], context['old_actions'],
            strategy.weights.to(X), strategy.beta)
    return (-alignment_cost(*args, context['reference']),
            -alignment_cost(*args, context['entropy_reference']))


@torch.no_grad()
def column_cost(name, generator, X, masks, strategy, context=None):
    if name == 'nll':
        q = bounded(strategy, generator(X, masks, strategy.mask_categorical))
        return torch.where(X == 1, q, 1-q).log().mean(-1)
    if context is None:
        raise ValueError('Reward/context data required for alignment or conditional KL')
    if name == 'conditional-kl':
        q = bounded(strategy, generator(X, masks, strategy.mask_categorical))
        p = context['old_probs']
        return (p*(p/q).log()+(1-p)*((1-p)/(1-q)).log()).mean(-1)
    if name not in ('alignment', 'upper-tail-alignment', 'ei-alignment', 'best-of-two-alignment'):
        raise ValueError('Unknown pairing cost')
    q, hidden, derivative = output_forward(generator, X, masks, strategy)
    return alignment_cost(hidden, q, derivative, X, context['old_probs'], context['old_actions'],
                          strategy.weights.to(X), strategy.beta, context['reference'])
