"""One-to-one position evaluation. All references and scoring stay on the MacBook."""
from collections import defaultdict
import hashlib
import json
import math

import numpy as np
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from subgrid.corridor_data import load, save, sha
from subgrid.tower_worker import OUT, WORKER

TOLERANCE = 20.
REPEATS = 256
TRANSFER = ('test_se', 'test_v5')


def matched(calls, route):
    """Credit each support and each call at most once in descending confidence order."""
    points = np.asarray(route['xy'])
    labels = np.asarray(route['refs'])
    tree = cKDTree(labels) if len(labels) else None
    used = set()
    for i, score in sorted(calls, key=lambda x: (-x[1], x[0])):
        nearby = set(tree.query_ball_point(points[i], TOLERANCE)) - used if tree else set()
        best = min(nearby, key=lambda j: (np.linalg.norm(points[i] - labels[j]), j), default=None)
        if best is not None:
            used.add(best)
        yield float(score), int(i), best


def peaks(scores):
    # Include the boundaries of the trimmed study window.
    idx = find_peaks(np.r_[-np.inf, scores, -np.inf], distance=15)[0] - 1
    return [(i, scores[i]) for i in idx]


def fixed_marginals(weights, gap):
    """Uniform prior over phases. Positions in one phase must tie exactly at a cut."""
    # The likelihood of a phase is the product over its support positions.
    # Empty phases are possible when the profile is shorter than one period.
    logs = [math.fsum(map(math.log, weights[i::gap])) for i in range(gap)]
    maximum = max(logs)
    likelihood = [math.exp(x - maximum) for x in logs]
    total = math.fsum(likelihood)
    phase = [value / total for value in likelihood]
    return [phase[i % gap] for i in range(len(weights))]


def random_calls(n, mass, rng):
    """Simulate a stationary renewal process. No knowledge of endpoints or radar."""
    length_biased = np.arange(len(mass)) * mass
    gap = rng.choice(len(mass), p=length_biased / length_biased.sum())
    start = rng.integers(gap)
    gaps = rng.choice(len(mass), size=1 + n // np.flatnonzero(mass)[0], p=mass)
    indices = start + np.r_[0, np.cumsum(gaps)]
    return [(i, rng.random()) for i in indices if i < n]


def operating_point(pairs, km):
    """Lowest possible threshold within one unmatched prediction/km, respecting ties."""
    wrong = sorted((s for s, _, j in pairs if j is None), reverse=True)
    budget = int(km + 1e-8)
    return float(np.nextafter(wrong[budget], np.inf)) if len(wrong) > budget else 0.


def report(pairs, km, n, cut, repeats):
    tp = sum(j is not None for s, _, j in pairs if s >= cut) / repeats
    fp = sum(j is None for s, _, j in pairs if s >= cut) / repeats
    return {'support_n': n, 'km': km, 'hits': tp, 'recall': tp / n if n else None,
            'false': fp, 'false_per_km': fp / km, 'threshold': cut}


def evaluate(routes, by_id, repeats):
    def group(rows, cut=None):
        data = [q for r in rows for q in by_id[r['id']]]
        km = sum(r['km'] for r in rows)
        n = sum(len(r['refs']) for r in rows)
        if cut is None:
            cut = operating_point(data, km * repeats)
        return report(data, km, n, cut, repeats)

    dev = group([r for r in routes if r['split'] == 'dev'])
    cut = dev['threshold']
    transfer = [r for r in routes if r['split'] in TRANSFER]
    scores = {'dev': dev, 'transfer': group(transfer, cut), 'matched_budget': group(transfer),
              'by_area': {}, 'drop_area_matched_recall': {}}
    for split in (*TRANSFER, 'road'):
        scores[split] = group([r for r in routes if r['split'] == split], cut)
    for aid in sorted({r['aoi'] for r in transfer}):
        scores['by_area'][aid] = group([r for r in transfer if r['aoi'] == aid], cut)
        scores['drop_area_matched_recall'][aid] = group([r for r in transfer if r['aoi'] != aid])['recall']
    return scores


def orbit_summary(info):
    result = {}
    grid = info['offsets_m']
    for direction in ('asc', 'desc'):
        shift = info['shifts'][direction + '_shift']
        for name, splits in [('dev', ('dev',)), ('transfer', TRANSFER)]:
            rows = [r[direction] for r in info['paired'] if r['split'] in splits]
            curves = np.array([r['delta_db'] for r in rows])
            baseline = curves[:, grid.index(0)]
            shifted = curves[:, grid.index(shift)]
            result[f'{direction}_{name}'] = {
                'shift_m': shift, 'n': len(rows), 'spans': sum(r['spans'] for r in rows),
                'unshifted_db': float(baseline.mean()), 'shifted_db': float(shifted.mean()),
                'improved': int(sum(shifted > baseline)), 'mean_db_by_shift': curves.mean(0).tolist()}
    return result


def main():
    job, scores, info = [load(OUT / (key + '.json')) for key in ('job', 'scores', 'inputs')]
    raw = json.dumps(job, allow_nan=False, separators=(',', ':')).encode()
    records = [load(OUT / f'{k}.json') for k in ('mini', 'local') if (OUT / f'{k}.json').exists()]
    if not any(r['input_sha256'] == hashlib.sha256(raw).hexdigest() and
               r['worker_sha256'] == sha(WORKER) and r['output_sha256'] == sha(OUT / 'scores.json')
               for r in records):
        raise ValueError('Re-run worker for these inputs')
    mass = np.asarray(job['mass'])
    fixed_gap = int(np.rint(np.median(info['gaps']) / 5))
    routes = info['routes']
    predictions = defaultdict(dict)
    rng = np.random.default_rng(20261219)
    for r in routes:
        key = r['id']
        predictions['spacing'][key] = [
            record for _ in range(REPEATS)
            for record in matched(random_calls(len(r['xy']), mass, rng), r)]
        vv = job['profiles'][key + '_vv']
        predictions['fixed_vv'][key] = list(matched(peaks(fixed_marginals(vv, fixed_gap)), r))
        for tag in info['shifts']:
            k = key + '_' + tag
            predictions['radar_' + tag][key] = list(matched(peaks(job['profiles'][k]), r))
            predictions['variable_' + tag][key] = list(matched(peaks(scores[k]), r))
    metrics = {m: evaluate(routes, by_id, REPEATS if m == 'spacing' else 1)
               for m, by_id in predictions.items()}
    for m, row in metrics.items():
        print(m, 'transfer', row['transfer']['hits'], 'FP/km', round(row['transfer']['false_per_km'], 3),
              'matched', row['matched_budget']['hits'], 'roads/km', round(row['road']['false_per_km'], 3))
    orbits = orbit_summary(info)
    for key, row in orbits.items():
        print(key, {k: v for k, v in row.items() if k != 'mean_db_by_shift'})
    save(OUT / 'metrics.json', {'methods': metrics, 'orbits': orbits, 'fixed_m': 5 * fixed_gap,
                                'scores_sha256': sha(OUT / 'scores.json'), 'inputs_sha256': sha(OUT / 'inputs.json')})
    del predictions['spacing']
    save(OUT / 'ranked_peaks.json', predictions)


if __name__ == '__main__':
    main()
