"""Plot ordered high-voltage span outcomes from the paired v5 trace."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

STAGES = {
    'extraction': ('Missing at extraction', '#dce3e8'),
    'strict_nfa': ('Filtered out', '#e4a241'),
    'disconnected': ('Disconnected', '#ad6c9a'),
    'ranking': ('Below shortlist', '#4b78b8'),
    'selected': ('Shortlisted', '#007660'),
}


def plot(root):
    grouped = defaultdict(list)
    with (root / 'paths' / 'span_trace.csv').open() as f:
        for r in csv.DictReader(f):
            if r['group'] == 'long':
                grouped[(r['aoi'][-2:], r['way'], int(float(r['kv'])))].append(r)
    spans = [r for g in grouped.values() for r in g]
    count = Counter(r['outcome'] for r in spans)
    if set(count) - STAGES.keys() or len(spans) != 213 or len(grouped) != 7:
        raise ValueError('Expected the original seven high-voltage routes')
    ink, muted = '#132e40', '#445d70'
    fig = plt.figure(figsize=(13, 6.7), facecolor='white')
    fig.text(.035, .92, 'Where the corridor search loses high-voltage spans', fontsize=20,
             weight='bold', color=ink)
    fig.text(.035, .865, 'Each block represents one mapped span in route order. Block width is independent of distance.',
             fontsize=12, color=muted)
    for (stage, (label, colour)), x in zip(STAGES.items(), [.035, .289, .45, .628, .828]):
        fig.add_artist(Rectangle((x, .781), .014, .03, transform=fig.transFigure, color=colour))
        fig.text(x+.020, .796, f'{count[stage]}  {label}', fontsize=10.6, va='center', color=ink)
    ax = fig.add_axes([.035, .157, .93, .57])
    ax.set_xlim(-14, 53)
    ax.set_ylim(len(grouped)-.4, -1.0)
    ax.set_axis_off()
    for x, name, align in [(-14, 'Area', 'left'), (-11, 'OSM way', 'left'), (-2, 'kV', 'right'),
                           (0, 'Span in route order', 'left'), (52.9, 'Shortlisted', 'right')]:
        ax.text(x, -.75, name, fontsize=10.5, color=muted, weight='bold', ha=align)
    for i, ((a, way, kv), rows) in enumerate(grouped.items()):
        if a == '03':
            ax.axhspan(i-.5, i+.5, color='#f4f7f9', zorder=-1)
        n = len(rows)
        hits = sum(int(r['shortlist']) for r in rows)
        for x, label, align in [(-14, a, 'left'), (-11, way, 'left'), (-2, str(kv), 'right'),
                                (52.9, f'{hits} / {n}', 'right')]:
            ax.text(x, i, label, fontsize=11, ha=align, va='center', color=ink)
        for j, r in enumerate(rows):
            ax.add_patch(Rectangle((j+.04,i-.28),.92,.56, facecolor=STAGES[r['outcome']][1]))
            if r['outcome'] == 'extraction' and r['union'] == 'True':
                ax.plot(j+.5, i, 'o', ms=3.5, color=ink)
    extra = sum(r['outcome'] == 'extraction' and r['union'] == 'True' for r in spans)
    fig.text(.035, .092, f'●  In {extra} missing spans, the wider power candidate set reaches both ends and the midpoint, possibly via different lines.',
             fontsize=11, color=ink)
    fig.text(.035, .036, 'Seven supplied routes in the four reused v5 areas   •   40 m tolerance   •   © OpenStreetMap contributors, December 2026',
             fontsize=10, color=muted)
    fig.savefig(root / 'span_outcomes.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    plot(parser.parse_args().root)
