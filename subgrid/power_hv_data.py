"""Fresh 10 x 10 km areas for the power v6 test (tasks/power-hv-v6-decision-rules.md, section 3).

    python -m subgrid.power_hv_data select        # -> runs/power-hv-20261221/fresh/cohort.json
    python -m subgrid.power_hv_data replace --drop AID --reason TEXT   # rules section 5 replacement
    python -m subgrid.power_hv_data acquire       # Sentinel-2 2020-2025, WorldCover, OSM power (v3) + ETAK/OSM linear
    python -m subgrid.power_hv_data prepare       # v4 feature caches -> fresh/cache/
    python -m subgrid.power_hv_data labels        # v4 LAS labels and reference GeoJSON -> fresh/labels/
    python -m subgrid.power_hv_data pv4           # P_v4 refitted on the 29 development areas -> fresh/pred/HGB_P_v4.npz
    python -m subgrid.power_hv_data stage-unet --job DIR   # inputs for power_unet_worker

``--set v7`` (before the subcommand) works on the v7 fresh areas instead (tasks/power-hv-v7-test-rules.md):
runs/power-hv-20261222/fresh, the v6 cohorts added to the used registry, no stratum quota, ids fresh_v7_NN and a
scene-coverage fallback in acquisition.

Selection uses only OSM line geometry, names and IDs, the earlier AOI boxes and WorldCover fractions.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import time
import unicodedata
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import box, mapping

from subgrid.corridor_data import commit, load, now, save, sha
from subgrid.linear_v4_data import (ALL_CLASSES, CLASSES, ETAK_ATTR, ETAK_LAYERS, FETCH_BUFFER_M, ROOT, build_labels,
                                    osm_query, overpass_allow_empty)

OUT = ROOT / 'runs' / 'power-hv-20261221' / 'fresh'
AOIS = OUT / 'aois'
CACHE = OUT / 'cache'
LABELS = OUT / 'labels'
PRED = OUT / 'pred'
COHORT = OUT / 'cohort.json'
ETAK = ROOT / 'data' / 'raw' / 'etak-linear-fresh-20261221'
OSM = ROOT / 'data' / 'raw' / 'osm-linear-fresh-20261221'
LINES = ROOT / 'data' / 'raw' / 'osm-power-lines-estonia-20261208' / 'overpass_lines.json'
USED = ['runs/moss-las/aois.json', 'runs/corridor-v3/cohort.json', 'runs/corridor-v3/cohort-dev29.json',
        'runs/linear-v5/cohort-test.json']
SIZE = 10000.0
SEED = 20261221
N = 8
PREFIX = 'fresh_hv'
QUOTA = {'>=220 kV': N // 2, '110 kV': N - N // 2}
RULES = ROOT / 'tasks' / 'power-hv-v6-decision-rules.md'
SCENE_FALLBACK = False
MIN_CLEAR = 0.98
FALLBACK_LOG = []
LAYERS = ('NDVI', 'NDMI', 'B11', 'B08', 'B04', 'myNDVI_med', 'myNDVI_iqr', 'myB11_med',
          'wc_tree', 'wc_grass', 'wc_crop', 'wc_built', 'wc_water')


def configure(name):
    """Point the module at one fresh-area set (v6, the default, or v7)."""
    global OUT, AOIS, CACHE, LABELS, PRED, COHORT, ETAK, OSM, USED, PREFIX, QUOTA, RULES, SCENE_FALLBACK, N
    if name == 'v6':
        return
    if name != 'v7':
        raise ValueError(name)
    v6 = 'runs/power-hv-20261221/fresh'
    OUT = ROOT / 'runs' / 'power-hv-20261222' / 'fresh'
    AOIS, CACHE, LABELS, PRED, COHORT = OUT / 'aois', OUT / 'cache', OUT / 'labels', OUT / 'pred', OUT / 'cohort.json'
    ETAK = ROOT / 'data' / 'raw' / 'etak-linear-fresh-20261222'
    OSM = ROOT / 'data' / 'raw' / 'osm-linear-fresh-20261222'
    USED = USED + [f'{v6}/cohort_original.json', f'{v6}/cohort.json']
    PREFIX, QUOTA, N = 'fresh_v7', {'>=220 kV': 10 ** 6, '110 kV': 10 ** 6}, None
    RULES = ROOT / 'tasks' / 'power-hv-v7-test-rules.md'
    SCENE_FALLBACK = True


def picker_with_fallback(orig):
    """v7 rules section 2: if the usual top-five search returns a scene with AOI clear fraction < MIN_CLEAR,
    scan the remaining candidates in the same order; take the first >= MIN_CLEAR, else the best found."""
    from datetime import datetime
    from rasterio.enums import Resampling
    from subgrid.corridor_v3_data import CLEAR_SCL, read_window

    def pick(features, year, grid, h, w):
        best = orig(features, year, grid, h, w)
        if best is not None and best[2] >= MIN_CLEAR:
            return best
        target = datetime(year, 7, 25)
        cands = []
        for f in features:
            dt = datetime.fromisoformat(f['properties']['datetime'][:10])
            if dt.year == year and datetime(year, 5, 15) <= dt <= datetime(year, 9, 25):
                cands.append((f['properties'].get('eo:cloud_cover', 100.0), abs((dt - target).days), f))
        cands.sort(key=lambda x: (x[0], x[1]))
        log = {'year': year, 'first_pick': best[0]['id'] if best else None,
               'first_clear_fraction': round(best[2], 4) if best else None, 'scanned': []}
        for _, _, f in cands[5:]:
            try:
                scl, _ = read_window(f['assets']['SCL']['href'], grid, h, w, Resampling.nearest, 'uint8')
            except Exception:  # noqa: BLE001
                continue
            cf = float(np.isin(scl, CLEAR_SCL).mean())
            log['scanned'].append([f['id'], round(cf, 4)])
            if best is None or cf > best[2]:
                best = (f, scl, cf)
            if cf >= MIN_CLEAR:
                break
        log['final_pick'], log['final_clear_fraction'] = (best[0]['id'], round(best[2], 4)) if best else (None, None)
        FALLBACK_LOG.append(log)
        return best
    return pick


def norm(s):
    return re.sub(r'[^a-z0-9]+', '', unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower())


def shuffled_candidates():
    """Every eligible window centre in the seeded shuffled order used by select (and replace)."""
    from subgrid.corridor_v3_data import describe_window, lines_ge_kv
    lines = lines_ge_kv(LINES, min_kv=35.0)
    tree = shapely.STRtree([l['geom'] for l in lines])
    used = []
    for f in USED:
        used += [box(*e['bounds']) for e in load(ROOT / f)['aois']]
    used_idx = sorted({int(i) for u in used for i in tree.query(u, predicate='intersects')})
    used_ids = {lines[i]['id'] for i in used_idx}
    used_names = {norm(lines[i]['name']) for i in used_idx if lines[i]['name']}
    ends = np.array([c for i in used_idx for c in (lines[i]['geom'].coords[0], lines[i]['geom'].coords[-1])])
    end_tree = shapely.STRtree(shapely.points(ends))

    def excluded(g):
        for i in tree.query(g, predicate='intersects'):
            l = lines[i]
            if l['kv'] < 110:
                continue
            if l['id'] in used_ids:
                return 'way_id'
            if l['name'] and norm(l['name']) in used_names:
                return 'name'
            e = shapely.points([l['geom'].coords[0], l['geom'].coords[-1]])
            if len(end_tree.query(e, predicate='dwithin', distance=1.0)[0]):
                return 'end_node'
        return None
    reasons, cands = {}, []
    for l in lines:
        if l['kv'] < 110:
            continue
        for dd in np.arange(1000.0, l['geom'].length, 2000.0):
            p = l['geom'].interpolate(dd)
            b = [round(p.x - SIZE / 2, 2), round(p.y - SIZE / 2, 2), round(p.x + SIZE / 2, 2), round(p.y + SIZE / 2, 2)]
            g = box(*b)
            if min(g.distance(u) for u in used) < 10000:
                continue
            info = describe_window(b, lines, tree)
            if info['hv_length_m'] < 6000:
                continue
            why = excluded(g)
            if why:
                reasons[why] = reasons.get(why, 0) + 1
                continue
            cands.append({'bounds': b, 'cx': round(p.x, 1), 'cy': round(p.y, 1), 'centre_way': l['id'], **info})
    rng = np.random.default_rng(SEED)
    rng.shuffle(cands)
    return cands, reasons, used, used_ids, used_names


def select(a):
    from subgrid.corridor_v3_data import worldcover_stats
    cands, reasons, used, used_ids, used_names = shuffled_candidates()
    chosen, boxes, skipped_wc = [], [], 0
    want = {330.0: QUOTA['>=220 kV'], 110.0: QUOTA['110 kV']}
    order = []
    for c in cands:
        k = 330.0 if (c['max_kv'] or 0) >= 220 else 110.0
        if want[k] <= 0:
            continue
        g = box(*c['bounds'])
        if any(g.distance(b) < 10000 for b in boxes):
            continue
        try:
            wc = worldcover_stats(c['bounds'])
        except Exception:  # noqa: BLE001
            skipped_wc += 1
            continue
        if not (0.25 <= wc['tree_fraction'] <= 0.85 and wc['water_fraction'] < 0.10 and wc['valid_fraction'] > 0.98):
            continue
        c.update(wc)
        c['stratum'] = '>=220 kV' if k == 330.0 else '110 kV'
        chosen.append(c)
        boxes.append(g)
        want[k] -= 1
        if N and len(chosen) == N:
            break
    for i, c in enumerate(chosen, 1):
        c.update({'aoi_id': f'{PREFIX}_{i:02d}', 'split': PREFIX})
    doc = {'created_utc': now(), 'python_source_commit': commit(), 'source_sha256': sha(__file__),
           'rules_sha256': sha(RULES), 'rules': str(RULES.relative_to(ROOT)),
           'lines_sha256': sha(LINES), 'used_registries': {f: sha(ROOT / f) for f in USED},
           'criteria': {'size_m': SIZE, 'min_distance_m': 10000, 'min_spacing_m': 10000, 'min_line_m': 6000,
                        'tree_fraction': [0.25, 0.85], 'max_water': 0.10, 'min_valid': 0.98, 'seed': SEED,
                        'strata': QUOTA if N else 'no quota: every qualifying window',
                        'exclusion': 'way ID, normalised name or end node (<= 1 m) of any >= 35 kV way '
                                     'intersecting a used AOI'},
           'audit': {'n_used_boxes': len(used), 'n_used_ways': len(used_ids), 'n_used_names': len(used_names),
                     'n_candidates': len(cands), 'excluded': reasons, 'worldcover_errors': skipped_wc,
                     'shortfall': N - len(chosen) if N else None},
           'aois': chosen}
    OUT.mkdir(parents=True, exist_ok=True)
    save(COHORT, doc)
    for c in chosen:
        print(c['aoi_id'], c['stratum'], c['bounds'], c['max_kv'], c['hv_length_m'], c['names'],
              round(c['tree_fraction'], 2))
    print(doc['audit'])


def replace(a):
    """Replace one area that cannot be acquired (rules section 5) by the next eligible window in the shuffled order.

    The other areas are kept unchanged. A window qualifies if it is in the dropped area's stratum, is not already in
    the cohort, lies at least 10 km from every original area (the dropped one included) and passes the WorldCover
    criteria. The original cohort is kept as cohort_original.json and the swap is recorded in the new cohort.
    """
    from subgrid.corridor_v3_data import worldcover_stats
    orig_path = OUT / 'cohort_original.json'
    if not orig_path.exists():
        shutil.copy2(COHORT, orig_path)
    doc = load(COHORT)
    drop = next(e for e in doc['aois'] if e['aoi_id'] == a.drop)
    all_boxes = [box(*e['bounds']) for e in load(orig_path)['aois']] + [box(*e['bounds']) for e in doc['aois']]
    taken = {tuple(e['bounds']) for e in load(orig_path)['aois']} | {tuple(e['bounds']) for e in doc['aois']}
    k = drop['stratum']
    cands = shuffled_candidates()[0]
    pick, scanned = None, 0
    for c in cands:
        scanned += 1
        if ('>=220 kV' if (c['max_kv'] or 0) >= 220 else '110 kV') != k or tuple(c['bounds']) in taken:
            continue
        g = box(*c['bounds'])
        if any(g.distance(b) < 10000 for b in all_boxes):
            continue
        wc = worldcover_stats(c['bounds'])
        if not (0.25 <= wc['tree_fraction'] <= 0.85 and wc['water_fraction'] < 0.10 and wc['valid_fraction'] > 0.98):
            continue
        pick = c | wc
        break
    if pick is None:
        raise ValueError('No eligible replacement window')
    n = max(int(e['aoi_id'].rsplit('_', 1)[1]) for e in load(orig_path)['aois'] + doc['aois']) + 1
    pick.update({'stratum': k, 'aoi_id': f'fresh_hv_{n:02d}', 'split': 'fresh_hv', 'replaces': a.drop})
    doc['aois'] = [e for e in doc['aois'] if e['aoi_id'] != a.drop] + [pick]
    doc.setdefault('replacements', []).append({
        'utc': now(), 'dropped': a.drop, 'replacement': pick['aoi_id'], 'reason': a.reason,
        'rule': 'tasks/power-hv-v6-decision-rules.md section 5', 'original_cohort_sha256': sha(orig_path),
        'previous_cohort_sha256': sha(COHORT), 'shuffled_position': scanned, 'python_source_commit': commit(),
        'source_sha256': sha(__file__)})
    save(COHORT, doc)
    print(pick['aoi_id'], k, pick['bounds'], pick['max_kv'], pick['hv_length_m'], pick['names'],
          round(pick['tree_fraction'], 2), 'position', scanned)


def acquire(a):
    from subgrid import corridor_v3_data as cv3
    from subgrid.linear_v5_data import fetch_etak_paged
    if SCENE_FALLBACK:
        cv3.pick_best_year_item = picker_with_fallback(cv3.pick_best_year_item)
    for e in load(COHORT)['aois']:
        aid = e['aoi_id']
        t0 = time.time()
        FALLBACK_LOG.clear()
        cv3.acquire_aoi(e, AOIS)
        if FALLBACK_LOG:
            save(AOIS / aid / 'scene_fallback.json', {'utc': now(), 'min_clear': MIN_CLEAR, 'years': FALLBACK_LOG})
            print(aid, 'scene fallback', FALLBACK_LOG, flush=True)
        b = tuple(e['bounds'])
        fb = (b[0] - FETCH_BUFFER_M, b[1] - FETCH_BUFFER_M, b[2] + FETCH_BUFFER_M, b[3] + FETCH_BUFFER_M)
        ed = ETAK / aid
        ed.mkdir(parents=True, exist_ok=True)
        mp = ed / 'manifest.json'
        man = load(mp) if mp.exists() else {'aoi_id': aid, 'fetch_bounds_epsg3301': fb, 'layers': {}}
        for layer in ETAK_LAYERS:
            p = ed / f'{layer}.geojson'
            if p.exists() and layer in man['layers']:
                continue
            urls, fc = fetch_etak_paged(layer, fb)
            save(p, fc)
            man['layers'][layer] = {'urls': urls, 'retrieved_utc': now(), 'features': len(fc['features']), 'sha256': sha(p)}
            save(mp, man | {'attribution': ETAK_ATTR})
            time.sleep(1.0)
        od = OSM / aid
        od.mkdir(parents=True, exist_ok=True)
        op = od / 'overpass_linear.json'
        if not op.exists():
            q = osm_query(fb)
            (od / 'linear.ql').write_text(q)
            url, content, data, failures = overpass_allow_empty(q)
            op.write_bytes(content)
            save(od / 'manifest.json', {'aoi_id': aid, 'provider': url, 'retrieved_utc': now(),
                                        'timestamp_osm_base': data['osm3s'].get('timestamp_osm_base'),
                                        'ways': len(data['elements']), 'failures': failures, 'sha256': sha(op),
                                        'attribution': '© OpenStreetMap contributors; ODbL 1.0'})
        print(aid, f'acquired in {time.time() - t0:.0f}s', flush=True)


def prepare(a):
    from subgrid.linear_v4 import prepare_aoi
    for e in load(COHORT)['aois']:
        if a.aid and e['aoi_id'] != a.aid:
            continue
        t0 = time.time()
        prepare_aoi(e['aoi_id'], AOIS, CACHE)
        with np.load(CACHE / f"{e['aoi_id']}.npz") as z:
            vf = float(z['valid'].mean())
        print(e['aoi_id'], f'{time.time() - t0:.0f} s', f'valid fraction {vf:.4f}', flush=True)


def labels(a):
    LABELS.mkdir(parents=True, exist_ok=True)
    summary = {}
    for e in load(COHORT)['aois']:
        aid = e['aoi_id']
        y, cls, dist, refs = build_labels(aid, AOIS, ETAK, OSM)
        np.savez_compressed(LABELS / f'{aid}.npz', y=y, cls=cls,
                            **{f'd{c}': np.minimum(dist[c], 999).astype('float16') for c in ALL_CLASSES})
        aoi = box(*e['bounds'])
        feats = [{'type': 'Feature', 'geometry': mapping(g),
                  'properties': {'cls': r['cls'], 'cls_name': ALL_CLASSES[r['cls']], 'source': r['source']}}
                 for r in refs for g in [r['geom'].intersection(aoi.buffer(FETCH_BUFFER_M))] if not g.is_empty]
        save(LABELS / f'{aid}_reference_epsg3301.geojson', {'type': 'FeatureCollection', 'features': feats})
        summary[aid] = {'positive_px': int((y == 1).sum()), 'ignore_px': int((y == -1).sum()),
                        'positive_by_class_px': {CLASSES[c]: int((cls == c).sum()) for c in CLASSES}}
        print(aid, summary[aid], flush=True)
    save(LABELS / 'labels_summary.json', {'created_utc': now(), 'python_source_commit': commit(), 'aois': summary})


def pv4(a):
    """Refit P_v4 exactly as linear_v5.test() did and apply it to the fresh areas (and one spent area as a check)."""
    from subgrid import linear_v5 as v5
    from subgrid.linear_v4 import hgb, load_items, sample_xy
    dev = load_items(v5.DEV_COHORT)
    n3, n4 = len(dev[0]['n3']), len(dev[0]['n4'])
    X, y = sample_xy(dev, range(len(dev)), list(range(n3 + n4)), 'yP', max_pos=None)
    clf = hgb().fit(X, y)
    del X, y, dev
    PRED.mkdir(parents=True, exist_ok=True)
    out = {}
    targets = [(e['aoi_id'], CACHE / f"{e['aoi_id']}.npz") for e in load(COHORT)['aois']]
    targets.append(('test_v5_03', v5.OUT / 'test_cache' / 'test_v5_03.npz'))
    for aid, path in targets:
        z = np.load(path)
        Xt = np.concatenate([z['X3'], z['X4']], axis=-1)
        h, w = z['valid'].shape
        q = clf.predict_proba(Xt.reshape(h * w, -1))[:, 1].reshape(h, w).astype('float32')
        q[~z['valid']] = np.nan
        out[aid] = q
        print(aid, 'P_v4 applied', flush=True)
    saved = np.load(v5.OUT / 'test_pred' / 'HGB_P_v4.npz')['test_v5_03']
    m = np.isfinite(saved)
    check = {'max_abs_diff_test_v5_03': float(np.abs(out['test_v5_03'][m] - saved[m]).max())}
    print('reproduction check', check)
    if check['max_abs_diff_test_v5_03'] > 1e-5:
        raise ValueError('P_v4 refit does not reproduce the frozen v5 map')
    del out['test_v5_03']
    np.savez_compressed(PRED / 'HGB_P_v4.npz', **out)
    save(PRED / 'HGB_P_v4.json', {'created_utc': now(), 'python_source_commit': commit(), **check})


def stage_unet(a):
    job = Path(a.job)
    (job / 'input' / 'models').mkdir(parents=True, exist_ok=False)
    (job / 'incoming').mkdir()
    shutil.copy2(Path(__file__).parent / 'power_unet_worker.py', job / 'input')
    tags = [f'UNET_{h}_s{s}' for h in 'LP' for s in range(3)]
    src = ROOT / 'runs' / 'linear-v5' / 'test_pred'
    for t in tags:
        for f in (f'{t}.pt', f'{t}_norm.npz'):
            shutil.copy2(src / f, job / 'input' / 'models' / f)
    aids = [e['aoi_id'] for e in load(COHORT)['aois']]
    arrs = {}
    for aid in aids:
        z = np.load(CACHE / f'{aid}.npz')
        arrs[f'x__{aid}'] = np.stack([z[f'L_{k}'] for k in LAYERS]).astype('float32')
        arrs[f'valid__{aid}'] = z['valid']
    np.savez(job / 'input' / 'inputs.npz', **arrs)
    (job / 'input' / 'job.json').write_text(json.dumps({'tags': tags, 'aids': aids, 'device': 'mps'}))
    print('staged', aids)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--set', default='v6', choices=('v6', 'v7'))
    sub = ap.add_subparsers(dest='cmd', required=True)
    for c in ('select', 'acquire', 'labels', 'pv4'):
        sub.add_parser(c)
    p = sub.add_parser('prepare')
    p.add_argument('--aid', default=None)
    p = sub.add_parser('replace')
    p.add_argument('--drop', required=True)
    p.add_argument('--reason', required=True)
    p = sub.add_parser('stage-unet')
    p.add_argument('--job', required=True)
    a = ap.parse_args()
    configure(a.set)
    {'select': select, 'replace': replace, 'acquire': acquire, 'prepare': prepare, 'labels': labels, 'pv4': pv4,
     'stage-unet': stage_unet}[a.cmd](a)


if __name__ == '__main__':
    main()
