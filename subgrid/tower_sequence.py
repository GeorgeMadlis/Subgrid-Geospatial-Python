"""Stationary renewal inference on one-dimensional likelihoods. Standard library only."""
import json
import math
import sys


def marginals(weights, mass):
    """Probability of a support at each position, summing over unknown phase and count.

    mass[d] is the probability of a gap of d samples. At the left boundary the
    waiting time to the first support is length-biased, P(gap > i)/E[gap].
    """
    if not mass or mass[0] or min(mass) < 0 or not math.isclose(sum(mass), 1.0):
        raise ValueError('Expected a probability mass over strictly positive gaps')
    if not weights or not all(math.isfinite(x) and x > 0 for x in weights):
        raise ValueError('Expected finite positive likelihoods')
    n = len(weights)
    gaps = [(i, p) for i, p in enumerate(mass) if p]
    mean = sum(i * p for i, p in gaps)
    tail = [0.] * n
    for i in range(min(n, len(mass) - 1)):
        tail[i] = sum(mass[i + 1:])

    def messages(w):
        result = []
        for i, x in enumerate(w):
            total = tail[i]
            for d, p in gaps:
                if d > i:
                    break
                total += result[i-d] * p
            result.append(total * x)
        return result

    left = messages(weights)
    right = messages(weights[::-1])[::-1]
    # The first term covers windows containing no renewal at all.
    normaliser = max(mean - sum(tail), 0.) + sum(s * r for s, r in zip(tail, right))
    return [l * r / (w * normaliser) for l, r, w in zip(left, right, weights)]


def solve(job):
    return {name: marginals(values, job['mass']) for name, values in job['profiles'].items()}


if __name__ == '__main__':
    json.dump(solve(json.load(sys.stdin)), sys.stdout, allow_nan=False, separators=(',', ':'))
