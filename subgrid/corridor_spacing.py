"""After-the-run check of how well a fixed period can fit even known support positions."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import shape

from subgrid import linked_corridors as lc
from subgrid import moss_las_eval as las
from subgrid.corridor_data import load, save


def best_fit(distances, periods):
    """Generous geometric check: extend the grid in both directions, including at the ends.

    Maximise the number of supports within 10 m of a tooth. Phase and period use the scan's
    discrete grid, but their choice here uses mapped supports and no radar.
    """
    best = None
    for p in periods:
        phase = np.arange(las.S1_STEP / 2, p, las.S1_STEP)
        residual = (distances[None, :] - phase[:, None] + p/2) % p - p/2
        close = np.abs(residual) <= 10
        counts = close.sum(1)
        j = counts.argmax()
        if best is None or counts[j] > best['matches']:
            best = {'period_m': int(p), 'phase_m': float(phase[j]), 'matches': int(counts[j]),
                    'fraction': float(counts[j] / len(distances)), 'aligned': close[j].tolist()}
    return best


def control_rows():
    areas = {a['aoi_id']: a for a in load(las.OUT / 'aois.json')['aois']}
    towers = {t['aoi']: t for t in load(las.OUT / 'towers.json')['towers']}
    for group in load(lc.OUT / 'results.json')['areas']:
        if not group['controls']:
            continue
        aid = group['aoi']
        spans = las.osm_supports(areas[aid])[1]
        tower = towers[aid]
        if [s['way'] for s in spans] != tower['span_way']:
            raise ValueError(f'OSM snapshot mismatch in {aid}')
        # The all-AOI JSON serialises missing values at the raster edge as null.
        valid = np.isfinite(np.asarray([tower['vv_span_ends'], tower['vv_span_mid']], float)).all(axis=0)
        runs = [r for r in lc.hv_runs(spans, valid=valid) if len(r) >= lc.N_SPANS]
        for run, row in zip(runs, group['controls'], strict=True):
            distances = np.cumsum([0.] + [spans[i]['m'] for i in run])
            if row['way'] != spans[run[0]]['way'] or not np.isclose(distances[-1], row['length_m']):
                raise ValueError(f'Mapped control mismatch in {aid}')
            fits = {k: best_fit(distances, periods) for k, periods in lc.BANDS.items()}
            yield row | {'aoi': aid, 'distances_m': distances.tolist(), 'fit': fits}


def axis_pairs():
    """Describe shorter runs too, without lowering the threshold for a paired test."""
    towers = {t['aoi']: t for t in load(las.OUT / 'towers.json')['towers']}
    for area in load(las.OUT / 'aois.json')['aois']:
        if area['split'] != 'test_v5':
            continue
        aid = area['aoi_id']
        spans = las.osm_supports(area)[1]
        for f in load(lc.OUT / 'axes' / f'{aid}_epsg3301.geojson')['features']:
            for run in lc.hv_runs(spans, shape(f['geometry'])):
                row = lc.paired(run, spans, towers[aid])
                yield row | {'aoi': aid, 'map': f['properties']['map'], 'span_indices': run,
                             'length_m': sum(spans[i]['m'] for i in run)}


def plot(rows):
    ink, muted, teal, amber = '#142f43', '#496478', '#007362', '#b34813'
    n = len(rows)
    fig, ax = plt.subplots(figsize=(11.6, 8.2))
    fig.subplots_adjust(left=.025, right=.985, bottom=.105, top=.825)
    ax.set(xlim=(-4.65, 16.5), ylim=(-.6, n + .15))
    ax.set_axis_off()
    fig.text(.028, .945, 'How well does regular spacing fit mapped supports?', fontsize=20,
             weight='bold', color=ink)
    fig.text(.028, .904, 'Each row is one high-voltage route with at least ten consecutive spans. '
             'The fit uses the mapped positions to choose the best spacing.', fontsize=10, color=muted)
    fig.text(.028, .866, '●   Within 10 m of the best grid', color=teal, fontsize=10, weight='bold')
    fig.text(.282, .866, '○   Outside 10 m', color=muted, fontsize=10)
    fig.text(.459, .866, 'The last two columns show separate VV tests. Shading marks p < 0.05.', color=muted, fontsize=10)
    for x, label, align in [(-4.58, 'Area', 'left'), (-2.25, 'OSM way', 'left'), (0, 'Distance along route (km)', 'left'),
                            (12.65, 'Fit', 'center'), (14.2, 'Known p', 'center'), (15.8, 'Blind p', 'center')]:
        ax.text(x, n-.03, label, ha=align, color=ink, fontsize=9.6, weight='bold')
    for x in range(0, 13, 2):
        ax.plot([x, x], [-.5, n-.48], lw=.6, color='#e1e9ed', zorder=0)
        ax.text(x, -.95, str(x), color=muted, fontsize=9, ha='center')
    for i, row in enumerate(rows):
        y = n - i - 1
        fit = row['fit']['narrow']
        x = np.array(row['distances_m']) / 1000
        ok = np.array(fit['aligned'])
        ax.text(-4.58, y, row['aoi'], va='center', color=ink, fontsize=9)
        ax.text(-2.25, y, str(row['way']), va='center', color=muted, fontsize=8.5)
        ax.plot([0, x[-1]], [y, y], color='#bdccd4', linewidth=1)
        ax.scatter(x, np.full_like(x, y), s=19, facecolors='white', edgecolors='#8ba1b1', lw=.9, zorder=2)
        ax.scatter(x[ok], np.full(ok.sum(), y), s=24, color=teal, lw=0, zorder=3)
        ax.text(12.65, y, f"{fit['matches']}/{len(x)}", ha='center', va='center', color=teal, fontsize=9)
        for pos, p in ((14.2, row['p']), (15.8, row['narrow_vv']['p'])):
            if p < .05:
                ax.add_patch(plt.Rectangle((pos-.66, y-.4), 1.32, .8, color='#ffeade', lw=0))
            ax.text(pos, y, f'{p:.3f}' if p >= .001 else '<0.001', ha='center', va='center',
                    color=amber if p < .05 else muted, fontsize=9, weight='bold' if p < .05 else 'normal')
    fig.text(.028, .045, 'Known positions use support versus mid-span VV. The blind scan searches 250–330 m periods '
             'on the mapped route with support positions withheld.', color=ink, fontsize=9)
    fig.text(.028, .02, 'Exploratory, unadjusted tests   •   © OpenStreetMap contributors (ODbL)   •   Copernicus Sentinel-1 RTC, '
             'June–August 2025 via Microsoft Planetary Computer', color=muted, fontsize=8)
    fig.savefig(lc.OUT / 'spacing_diagnostic.png', dpi=155)
    plt.close(fig)


def main():
    rows = sorted(control_rows(), key=lambda r: (r['length_m'], r['aoi']))
    for band in lc.BANDS:
        fit = [r['fit'][band] for r in rows]
        print(band, 'median share', np.median([r['fraction'] for r in fit]),
              'matches', sum(r['matches'] for r in fit), '/', sum(len(r['aligned']) for r in fit))
    save(lc.OUT / 'spacing_diagnostic.json', rows)
    pairs = list(axis_pairs())
    save(lc.OUT / 'axis_pairs.json', pairs)
    for pair in pairs:
        print(pair)
    plot(rows)


if __name__ == '__main__':
    main()
