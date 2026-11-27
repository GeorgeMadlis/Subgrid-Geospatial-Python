"""Acquire OpenStreetMap power towers and poles inside an AOI and record provenance.

Queries Overpass for nodes tagged power=tower or power=pole in the AOI bounding box,
plus the tags of power ways that pass through them, then keeps only nodes inside the
AOI polygon. Pass --raw to convert a response saved earlier, for example an
overpass-turbo export of the query this command writes.

Data: (c) OpenStreetMap contributors, ODbL 1.0. Attribution required.
"""
import argparse, hashlib, json, time
from datetime import datetime, timezone
from pathlib import Path
import requests
from shapely.geometry import shape, Point, mapping

ATTR = '© OpenStreetMap contributors; Open Database License: https://www.openstreetmap.org/copyright'
ENDPOINTS = ['https://overpass-api.de/api/interpreter', 'https://overpass.private.coffee/api/interpreter',
             'https://maps.mail.ru/osm/tools/overpass/api/interpreter']
NODE_TAGS = ['power', 'ref', 'operator', 'design', 'material', 'structure', 'height', 'line_attachment', 'line_management']
LINE_TAGS = ['power', 'voltage', 'name', 'ref', 'operator', 'cables', 'frequency']


def now(): return datetime.now(timezone.utc).isoformat()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_query(aoi):
    w, s, e, n = aoi.bounds
    return (f'[out:json][timeout:90];node["power"~"^(tower|pole)$"]({s},{w},{n},{e})->.p;'
            '.p out meta;way(bn.p)["power"];out body;')


def fetch(query, endpoints, attempts=2):
    failures = []
    for attempt in range(attempts):
        for url in endpoints:
            try:
                r = requests.post(url, data={'data': query}, timeout=150,
                                  headers={'User-Agent': 'Subgrid-Geospatial-Python/1.0 (research)'})
                r.raise_for_status()
                data = r.json()
                if 'elements' not in data or 'osm3s' not in data or data.get('remark'):
                    raise ValueError('Incomplete Overpass response: ' + str(data.get('remark'))[:200])
                return url, r.content, failures
            except (requests.RequestException, ValueError) as e:
                failures.append({'endpoint': url, 'attempt': attempt + 1, 'utc': now(), 'error': str(e)[:300]})
        time.sleep(20 * (attempt + 1))
    raise SystemExit('All Overpass endpoints failed:\n' + json.dumps(failures, indent=2))


def convert(data, aoi):
    """Return AOI-clipped point features and counts; ways only contribute tags."""
    nodes = [e for e in data['elements'] if e['type'] == 'node']
    ways = [e for e in data['elements'] if e['type'] == 'way']
    lines_by_node = {}
    for w in ways:
        for nid in w.get('nodes', []):
            lines_by_node.setdefault(nid, []).append(w)
    features, outside = [], 0
    for n in sorted(nodes, key=lambda x: x['id']):
        if not aoi.covers(Point(n['lon'], n['lat'])):
            outside += 1
            continue
        tags = n.get('tags', {})
        lines = [{'osm_way_id': w['id'], **{k: w['tags'][k] for k in LINE_TAGS if k in w.get('tags', {})}}
                 for w in lines_by_node.get(n['id'], [])]
        props = {'osm_id': n['id'], **{k: tags[k] for k in NODE_TAGS if k in tags},
                 'osm_version': n.get('version'), 'osm_timestamp': n.get('timestamp'), 'lines': lines,
                 'osm_url': f"https://www.openstreetmap.org/node/{n['id']}"}
        features.append({'type': 'Feature', 'geometry': mapping(Point(n['lon'], n['lat'])), 'properties': props})
    counts = {}
    for f in features:
        counts[f['properties']['power']] = counts.get(f['properties']['power'], 0) + 1
    return features, counts, {'nodes_in_bbox': len(nodes), 'nodes_outside_aoi_polygon': outside,
                              'parent_power_ways': len(ways),
                              'unlinked_points': sum(1 for f in features if not f['properties']['lines'])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--aoi', required=True, help='GeoJSON with one AOI polygon (EPSG:4326)')
    ap.add_argument('--out', required=True, help='New output directory, e.g. data/raw/osm-power-<area>-<date>')
    ap.add_argument('--overpass', action='append', help='Overpass endpoint; repeat to try several (default: public mirrors)')
    ap.add_argument('--raw', help='Convert this saved Overpass JSON response instead of querying')
    ap.add_argument('--raw-source', help='Where the --raw response came from (endpoint or tool)')
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists(): raise SystemExit(f'Output exists: {out}; choose a new directory')
    aoi_doc = json.loads(Path(args.aoi).read_text())
    aoi = shape(aoi_doc['features'][0]['geometry'])
    query = build_query(aoi)
    failures = []
    if args.raw:
        endpoint, raw = args.raw_source or 'imported file', Path(args.raw).read_bytes()
    else:
        endpoint, raw, failures = fetch(query, args.overpass or ENDPOINTS)
    data = json.loads(raw)
    features, counts, stats = convert(data, aoi)
    out.mkdir(parents=True)
    (out / 'power.ql').write_text(query + '\n')
    (out / 'overpass_power.json').write_bytes(raw)
    (out / 'power_points.geojson').write_text(json.dumps(
        {'type': 'FeatureCollection', 'attribution': ATTR, 'features': features}, ensure_ascii=False) + '\n')
    manifest = {
        'layer': 'OSM power towers and poles within AOI polygon',
        'aoi_file': str(Path(args.aoi)), 'aoi_sha256': sha(args.aoi),
        'aoi_version': aoi_doc['features'][0].get('properties', {}).get('version'),
        'provider': endpoint, 'retrieved_utc': now(),
        'timestamp_osm_base': data['osm3s'].get('timestamp_osm_base'),
        'query': 'power.ql', 'selection': 'node power=tower|pole in AOI bbox, then AOI polygon covers(point)',
        'counts': counts, **stats, 'failures': failures, 'attribution': ATTR, 'licence': 'ODbL 1.0',
        'crs': 'EPSG:4326',
        'limitations': 'OSM completeness depends on volunteer mapping; low-voltage poles may be missing. '
                       'Positions are as mapped in OSM, not surveyed.',
        'files': {p: {'sha256': sha(out / p), 'bytes': (out / p).stat().st_size}
                  for p in ['power.ql', 'overpass_power.json', 'power_points.geojson']},
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'out': str(out), 'provider': endpoint, 'osm_base': manifest['timestamp_osm_base'],
                      'counts': counts, **stats}, indent=2))


if __name__ == '__main__': main()
