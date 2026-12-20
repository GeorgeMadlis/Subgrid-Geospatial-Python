"""Reconcile saved calls with mapped positions and plot the two pooled VV searches."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from subgrid.corridor_data import load, save, sha
from subgrid.tower_placement import TOLERANCE, TRANSFER
from subgrid.tower_profiles import STEP
from subgrid.tower_worker import OUT

SEARCHES = ('radar_vv', 'variable_vv')


def check_calls(route, calls):
    """Check all saved peak assignments in ground coordinates, before thresholding."""
    xy = np.asarray(route['xy'])
    refs = np.asarray(route['refs']).reshape(-1, 2)
    used = set()
    for _, i, match in calls:
        dist = np.linalg.norm(refs - xy[i], axis=1)
        available = [j for j in np.flatnonzero(dist <= TOLERANCE) if j not in used]
        nearest = min(available, key=dist.__getitem__, default=None)
        if nearest != match:
            raise ValueError(f"Incorrect match in route {route['id']} at sample {i}")
        if match is not None:
            used.add(match)


def selections(routes, peaks, metrics, mode):
    """Keep local support indices and unmatched samples for each transfer route."""
    rows = []
    for r in routes:
        row = {k: r[k] for k in ('id', 'aoi', 'way', 'km')}
        row['supports'] = len(r['refs'])
        for key in SEARCHES:
            cut = metrics[key][mode]['threshold']
            calls = [(i, j) for s, i, j in peaks[key][r['id']] if s >= cut]
            row[key] = {'hits': sorted(j for _, j in calls if j is not None),
                        'extra': sorted(i for i, j in calls if j is None)}
        a, b = [set(row[k]['hits']) for k in SEARCHES]
        row.update(both=len(a & b), radar_only=len(a-b), variable_only=len(b-a))
        rows.append(row)
    for key in SEARCHES:
        for field, metric in [('hits', 'hits'), ('extra', 'false')]:
            if sum(len(r[key][field]) for r in rows) != metrics[key][mode][metric]:
                raise ValueError(f'Inconsistent count for {key} {mode} {field}')
    return rows


def plot(routes, rows, coverage):
    ink, muted, hit, extra = '#112f43', '#496579', '#007562', '#ba481d'
    pale, grid = '#9bafbb', '#dce6ec'
    fig, ax = plt.subplots(figsize=(12, 8.4))
    fig.subplots_adjust(left=.025, right=.985, bottom=.143, top=.80)
    n = len(rows)
    ax.set(xlim=(-5.25, 14.55), ylim=(-.52, n-.36))
    ax.set_axis_off()
    fig.text(.028, .943, 'Where did radar locate mapped supports?', fontsize=20, weight='bold', color=ink)
    fig.text(.028, .900, 'Each pair compares radar alone (VV) with radar plus variable spacing (VV+). '
             'Both use the same mapped route, simplified at 20 m.', color=muted, fontsize=10)
    fig.text(.028, .852, '●   Matched within 20 m', color=hit, weight='bold', fontsize=10)
    fig.text(.253, .852, '○   Missed support', color=muted, fontsize=10)
    fig.text(.434, .852, '|   Unmatched call', color=extra, weight='bold', fontsize=10)
    fig.text(.635, .852, 'Thresholds set on development routes', color=muted, fontsize=10)
    for x, label, align in ((-5.18, 'Area / way', 'left'), (-2.32, 'Spans¹', 'center'),
                            (0, 'Distance from start of search window (km)', 'left'),
                            (12.52, 'Hits', 'center'), (13.94, 'Extra', 'center')):
        ax.text(x, n-.43, label, ha=align, color=ink, fontsize=10, weight='bold')
    for x in range(0, 12, 2):
        ax.plot([x, x], [-.46, n-.59], lw=.8, color=grid, zorder=0)
        ax.text(x, -.75, str(x), color=muted, fontsize=9, ha='center')
    for i, (r, row) in enumerate(zip(routes, rows, strict=True)):
        y = n - i - 1
        ax.text(-5.18, y+.14, r['aoi'], fontsize=9.6, weight='bold', color=ink, va='center')
        ax.text(-5.18, y-.18, str(r['way']), fontsize=9, color=muted, va='center')
        span = coverage.get((r['aoi'], r['way']))
        if span is None and r['split'] == 'test_v5':
            raise ValueError(f"Missing corridor review for {r['aoi']} {r['way']}")
        value = f"{span['moss_review_spans']}/{span['spans']}" if span else '—'
        ax.text(-2.32, y, value, fontsize=10, color=ink, va='center', ha='center')
        # Snap reference markers to the nearest 5 m sample for plotting only.
        x = cKDTree(r['xy']).query(r['refs'])[1] * STEP / 1000
        for key, label, offset in zip(SEARCHES, ('VV', 'VV+'), (.165, -.165)):
            h = y + offset
            hits = row[key]['hits']
            calls = np.array(row[key]['extra']) * STEP / 1000
            ax.text(-.31, h, label, fontsize=8.5, color=muted, ha='right', va='center')
            ax.plot([0, r['km']], [h, h], lw=.8, color=pale, zorder=1)
            ax.scatter(x, np.full(len(x), h), s=19, facecolors='white', edgecolors=pale, lw=.9, zorder=2)
            ax.scatter(x[hits], np.full(len(hits), h), s=26, color=hit, lw=0, zorder=3)
            ax.vlines(calls, h-.10, h+.10, color=extra, lw=1.1, zorder=4)
            ax.text(12.52, h, f'{len(hits)}/{len(x)}', color=hit, fontsize=9.5, ha='center', va='center')
            ax.text(13.94, h, str(len(calls)), color=extra, fontsize=9.5, ha='center', va='center')
        ax.plot([-5.18, 14.5], [y-.49]*2, color=grid, lw=.65, zorder=0)
    fig.text(.028, .067, '¹ Spans near a path shortlisted using MOSS / all mapped spans on that route. '
             'The south-east had no v5 layer for this separate corridor check.', color=ink, fontsize=9)
    fig.text(.028, .032, 'Exploratory comparison   •   © OpenStreetMap contributors (ODbL)   •   '
             'Copernicus Sentinel-1 RTC, June–August 2025 via Microsoft Planetary Computer', color=muted, fontsize=8.5)
    fig.savefig(OUT / 'route_comparison.png', dpi=150)
    plt.close(fig)


def main():
    result = load(OUT / 'metrics.json')
    paths = ['inputs', 'scores', 'metrics', 'review', 'ranked_peaks']
    hashes = {p: sha(OUT / f'{p}.json') for p in paths}
    if any(hashes[p] != result[p + '_sha256'] for p in ('inputs', 'scores')):
        raise ValueError('Inputs have changed since scoring')
    routes = load(OUT / 'inputs.json')['routes']
    peaks = load(OUT / 'ranked_peaks.json')
    for key, by_route in peaks.items():
        for r in routes:
            check_calls(r, by_route[r['id']])
    transfer = [r for r in routes if r['split'] in TRANSFER]
    data = {k: selections(transfer, peaks, result['methods'], k) for k in ('transfer', 'matched_budget')}
    coverage = {(c['aoi'], c['way']): c for c in load(OUT / 'review.json')['coverage']}
    plot(transfer, data['transfer'], coverage)
    save(OUT / 'route_comparison.json', {'sha256': hashes, **data})
    for mode, rows in data.items():
        print(mode, {k: sum(row[k] for row in rows) for k in ('both', 'radar_only', 'variable_only')})


if __name__ == '__main__':
    main()
