"""Uniform unseen continuation and bounded filtered real-query proposals."""
import bisect
import random
import torch


def uniform_unseen(n, archive, count):
    """Uniform subset without replacement; no binary-domain enumeration."""
    seen = sorted(int(''.join(map(str, x)), 2) for x in archive)
    size = 2**n-len(seen)
    count = min(count, size)
    ranks = set()
    chosen = []
    while len(chosen) < count:
        r = random.randrange(size)
        if r not in ranks:
            ranks.add(r)
            chosen.append(r)
    points = []
    for r in chosen:
        low, high = r, r+len(seen)
        while low < high:
            mid = (low+high)//2
            if mid+1-bisect.bisect_right(seen, mid) >= r+1:
                high = mid
            else:
                low = mid+1
        points.append(tuple(int(c) for c in format(low, f'0{n}b')))
    return points


@torch.no_grad()
def real_batch(model, archive, gamma, count, uniform_prob, proposal_limit):
    points, occupied = [], dict(archive)
    filtered = attempts = 0
    count = min(count, 2**model.n-len(archive))
    while len(points) < count and attempts < proposal_limit:
        attempts += 1
        if random.random() < uniform_prob:
            x = uniform_unseen(model.n, occupied, 1)[0]
        else:
            x = tuple(model.sample(archive, gamma, 1)[0].cpu().tolist())
        if x in occupied:
            filtered += 1
        else:
            points.append(x)
            occupied[x] = 0.
    fallback = uniform_unseen(model.n, occupied, count-len(points))
    return points+fallback, filtered, attempts, len(fallback)


def virtual_transition(archive, posterior, eta, batch_size):
    successor = dict(archive)
    points = uniform_unseen(posterior.n, archive, batch_size)
    if points:
        values = posterior.predict(points, eta).tolist()
        successor.update(zip(points, values))
    return successor
