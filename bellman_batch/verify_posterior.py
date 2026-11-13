"""Exact finite-prior verifier: python -m bellman_batch.verify_posterior --gammas 0 .5 .9 .99 1"""
import argparse
from functools import lru_cache
import itertools
import json
import numpy as np


def verify(gamma):
    if not 0 <= gamma <= 1:
        raise ValueError('gamma must be in [0,1]')
    points = np.array(list(itertools.product((0, 1), repeat=3)))
    spins = 2*points-1
    functions = np.stack([spins[:, 0]*spins[:, 1], 2-spins[:, 0]*spins[:, 1],
                          2-spins[:, 0]*spins[:, 2]]).astype(float)
    prior = np.array([.4, .35, .25])
    initial = ((7, 1.),)  # 111: all three functions agree, optima differ.
    optima = functions.argmax(1)  # lexicographic domain order resolves ties.

    def posterior(archive):
        weights = prior.copy()
        for i, y in archive:
            weights *= np.isclose(functions[:, i], y, atol=1e-12, rtol=0)
        assert weights.sum() > 0
        return weights/weights.sum()

    def best(archive):
        return min(archive, key=lambda pair: (-pair[1], pair[0]))[0]

    p = np.zeros(8)
    weights = posterior(initial)
    for f, weight in enumerate(weights):
        p[optima[f]] += weight
    assert np.count_nonzero(p) >= 2

    @lru_cache(None)
    def bellman(archive):
        mass = np.zeros(8)
        mass[best(archive)] = 1.
        if len(archive) == 8:
            return mass
        query = min(set(range(8)) - {i for i, _ in archive})
        continuation = np.zeros(8)
        weights = posterior(archive)
        for y in set(functions[weights > 0, query]):
            probability = weights[np.isclose(functions[:, query], y)].sum()
            successor = tuple(sorted((*archive, (query, float(y)))))
            continuation += probability*bellman(successor)
        return (1-gamma)*mass+gamma*continuation

    q = bellman(initial)
    # Independent forward geometric stopping calculation, not the recursion.
    forward = np.zeros(8)
    expected_discount = 0.
    for f, weight in enumerate(weights):
        archive = list(initial)
        unseen = sorted(set(range(8)) - {i for i, _ in archive})
        hit = 0 if optima[f] in dict(initial) else unseen.index(int(optima[f]))+1
        expected_discount += weight*gamma**hit
        for t, query in enumerate(unseen):
            forward[best(archive)] += weight*(1-gamma)*gamma**t
            archive.append((query, functions[f, query]))
        forward[best(archive)] += weight*gamma**len(unseen)
    assert np.allclose(q, forward, atol=1e-12)
    tv = .5*np.abs(q-p).sum()
    bound = 1-expected_discount
    assert tv <= bound+1e-12
    assert np.isclose(q.sum(), 1.)
    return {'gamma': gamma, 'TV': float(tv), 'bound': float(bound), 'p_D': p.tolist(),
            'q_gamma': q.tolist(), 'posterior_optima': int(np.count_nonzero(p))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gammas', type=float, nargs='+', default=[0., .5, .9, .99, 1.])
    for gamma in parser.parse_args().gammas:
        print(json.dumps(verify(gamma)))


if __name__ == '__main__':
    main()
