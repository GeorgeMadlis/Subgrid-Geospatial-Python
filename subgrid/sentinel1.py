"""Sentinel-1 GRD backscatter on a run's Sentinel-2 grid, harmonised for corridor contrast.

acquire   Search Planetary Computer for Sentinel-1 IW GRD scenes covering the run AOI, keep one
          product per satellite pass, and store a calibrated radar-geometry window per scene:
          gamma0 (ellipsoid) VV and VH with thermal noise removed, plus the annotation
          geolocation grid. Annotation XMLs are hashed, not stored.
composite Geocode every window onto the run's Sentinel-2 grid by thin-plate spline through
          height-corrected GCPs, harmonise scene levels, average over time to suppress speckle,
          and derive contrast products. The effective scattering height is estimated from the
          agreement between orbit tracks (ascending and descending passes look in opposite
          directions, so a height error shifts them apart). Corridor contrast is scored against
          OSM power-line segments and the provisional axis.

Data: Contains modified Copernicus Sentinel data, processed by ESA; GRD access via Microsoft
Planetary Computer (anonymous SAS token, as for the run's Sentinel-2 assets).
"""
import argparse, hashlib, json, math, subprocess, sys, time, warnings
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
import requests
import shapely
from pyproj import Geod, Transformer
from rasterio.control import GroundControlPoint
from rasterio.transform import GCPTransformer
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window
from shapely.geometry import LineString, MultiLineString, Point, shape
from shapely.ops import transform as shp_transform

# Radar-geometry windows are stored without a geotransform on purpose (GCPs are kept in JSON).
warnings.filterwarnings('ignore', category=rasterio.errors.NotGeoreferencedWarning)

STAC = 'https://planetarycomputer.microsoft.com/api/stac/v1'
COLLECTION = 'sentinel-1-grd'
TOKEN = 'https://planetarycomputer.microsoft.com/api/sas/v1/token/' + COLLECTION
ATTR = 'Contains modified Copernicus Sentinel data 2025, processed by ESA'
TERMS = 'https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice'
POLS = ['vv', 'vh']
MARGIN_PX = 60          # radar-window padding for the polynomial window lookup and height shifts
FLOOR = 1e-5            # gamma0 floor after noise subtraction (-50 dB)
ROOT = Path(__file__).resolve().parent.parent
GEOD = Geod(ellps='WGS84')
S = requests.Session()
S.headers.update({'User-Agent': 'Subgrid-Geospatial-Python/1.0 (research)'})


def now(): return datetime.now(timezone.utc).isoformat()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p, v): Path(p).write_text(json.dumps(v, indent=2, allow_nan=False, ensure_ascii=False) + '\n')
def load(p): return json.loads(Path(p).read_text())
def db(x): return 10 * np.log10(x)
def commit(): return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def get(url, **kw):
    for i in range(4):
        try:
            r = S.get(url, timeout=60, **kw); r.raise_for_status(); return r
        except requests.RequestException:
            if i == 3: raise
            time.sleep(2 ** i)


class Signer:
    """Collection SAS token, refreshed before expiry."""
    def __init__(self): self.token, self.t = None, 0
    def __call__(self, href):
        if time.time() - self.t > 1800: self.token, self.t = get(TOKEN).json()['token'], time.time()
        return href + '?' + self.token


# ---------- catalogue ----------

def search(bbox, date_range):
    body = {'collections': [COLLECTION], 'bbox': list(bbox), 'datetime': date_range, 'limit': 100}
    pages, url = [], STAC + '/search'
    while url:
        r = S.post(url, json=body, timeout=60); r.raise_for_status(); page = r.json(); pages.append(page)
        nxt = [l for l in page.get('links', []) if l.get('rel') == 'next']
        url, body = (nxt[0]['href'], nxt[0].get('body', body)) if nxt else (None, None)
    return pages


def select(features, aoi):
    """One product per satellite pass: IW VV+VH whose footprint covers the AOI.

    Planetary Computer lists some products twice (with and without the datatake suffix), and a
    pass can be split into adjacent slices that both touch the AOI. Prefer the record whose
    footprint covers the AOI with the widest margin, then the longer (fully qualified) ID."""
    groups, skipped = {}, []
    for f in features:
        p = f['properties']
        if p.get('sar:instrument_mode') != 'IW' or not {'VV', 'VH'} <= set(p.get('sar:polarizations', [])):
            skipped.append({'id': f['id'], 'reason': 'not IW VV+VH'}); continue
        foot = shape(f['geometry'])
        if not foot.covers(aoi):
            skipped.append({'id': f['id'], 'reason': 'footprint does not cover AOI'}); continue
        margin = foot.exterior.distance(aoi)
        groups.setdefault((p['platform'], p['sat:absolute_orbit']), []).append((margin, len(f['id']), f['id'], f))
    chosen = []
    for key in sorted(groups):
        ranked = sorted(groups[key], key=lambda x: (-x[0], -x[1], x[2]))
        chosen.append(ranked[0][3])
        keep = ranked[0][3]['properties'].get('s1:product_identifier')
        for _, _, fid, f in ranked[1:]:
            same = f['properties'].get('s1:product_identifier') == keep
            skipped.append({'id': fid, 'reason': 'duplicate catalogue record of ' + ranked[0][2] if same
                            else 'adjacent slice of same pass; kept ' + ranked[0][2]})
    return sorted(chosen, key=lambda f: f['properties']['datetime']), skipped


# ---------- radiometry ----------

def vectors(root, tag, lut_names):
    lines, pixels, values = [], [], []
    for v in root.iter(tag):
        lut = next(v.findtext(n) for n in lut_names if v.find(n) is not None)
        lines.append(int(v.findtext('line'))); pixels.append(np.array(v.findtext('pixel').split(), float))
        values.append(np.array(lut.split(), float))
    return np.array(lines, float), pixels, values


def interp_grid(lines, pixels, values, rows, cols):
    """Bilinear interpolation of annotation vectors (irregular pixel lists per line) to a window."""
    per_line = np.array([np.interp(cols, p, v) for p, v in zip(pixels, values)])
    out = np.empty((len(rows), len(cols)))
    for j in range(len(cols)): out[:, j] = np.interp(rows, lines, per_line[:, j])
    return out


def noise_field(root, rows, cols):
    rng = interp_grid(*vectors(root, 'noiseRangeVector', ['noiseRangeLut', 'noiseLut']), rows, cols)
    az = np.ones_like(rng)
    for b in root.iter('noiseAzimuthVector'):
        r = (rows >= int(b.findtext('firstAzimuthLine'))) & (rows <= int(b.findtext('lastAzimuthLine')))
        c = (cols >= int(b.findtext('firstRangeSample'))) & (cols <= int(b.findtext('lastRangeSample')))
        if r.any() and c.any():
            lut = np.array(b.findtext('noiseAzimuthLut').split(), float)
            az[np.ix_(r, c)] = np.interp(rows[r], np.array(b.findtext('line').split(), float), lut)[:, None]
    return rng * az


def gamma0(dn, cal_root, noise_root, r0, c0):
    """Ellipsoid gamma0 = (DN^2 - noise) / A_gamma^2, floored; NaN where DN is nodata."""
    rows = np.arange(r0, r0 + dn.shape[0], dtype=float); cols = np.arange(c0, c0 + dn.shape[1], dtype=float)
    a = interp_grid(*vectors(cal_root, 'calibrationVector', ['gamma']), rows, cols)
    dn = dn.astype('float64')
    g = np.maximum(dn ** 2 - noise_field(noise_root, rows, cols), 0) / a ** 2
    return np.where(dn > 0, np.maximum(g, FLOOR), np.nan).astype('float32')


# ---------- geometry ----------

def geolocation(root):
    pts = [{k: float(p.findtext(k)) for k in ['line', 'pixel', 'latitude', 'longitude', 'height', 'incidenceAngle']}
           for p in root.iter('geolocationGridPoint')]
    return pts


def local_gcps(pts, r0, c0, h, w):
    """Annotation grid points within two grid steps of the window, with local ground-range direction.

    look_azimuth is the forward azimuth of increasing range sample (away from the sensor)."""
    lines = sorted({p['line'] for p in pts}); pixels = sorted({p['pixel'] for p in pts})
    dl = np.median(np.diff(lines)); dp = np.median(np.diff(pixels))
    by = {(p['line'], p['pixel']): p for p in pts}
    out = []
    for p in pts:
        if not (r0 - 2 * dl <= p['line'] <= r0 + h + 2 * dl and c0 - 2 * dp <= p['pixel'] <= c0 + w + 2 * dp): continue
        i = pixels.index(p['pixel']); q = by.get((p['line'], pixels[i + 1] if i + 1 < len(pixels) else pixels[i - 1]))
        az = GEOD.inv(p['longitude'], p['latitude'], q['longitude'], q['latitude'])[0]
        if q['pixel'] < p['pixel']: az = (az + 180) % 360
        out.append({**p, 'look_azimuth': az})
    return out


def shifted_gcps(gcps, r0, c0, height):
    """GCPs in window pixel coordinates, moved for scatterers at `height` (m, ellipsoidal).

    GRD ground range assumes the annotation height; a scatterer higher by dh is imaged nearer the
    sensor by dh / tan(incidence), so its true position is that far along the look azimuth.
    Annotation line/pixel are zero-based sample centres, hence +0.5 in GDAL's corner convention."""
    out = []
    for g in gcps:
        lon, lat = g['longitude'], g['latitude']
        if height is not None:
            d = (height - g['height']) / math.tan(math.radians(g['incidenceAngle']))
            lon, lat, _ = GEOD.fwd(lon, lat, g['look_azimuth'], d)
        out.append(GroundControlPoint(row=g['line'] - r0 + 0.5, col=g['pixel'] - c0 + 0.5, x=lon, y=lat))
    return out


def geocode(arr, gcps, grid):
    dest = np.full(grid['shape'], np.nan, dtype='float32')
    reproject(arr, dest, gcps=gcps, src_crs='EPSG:4326', src_nodata=np.nan, dst_transform=grid['transform'],
              dst_crs=grid['crs'], dst_nodata=np.nan, resampling=Resampling.bilinear, SRC_METHOD='GCP_TPS')
    return dest


# ---------- image statistics ----------

def gaussian(img, sigma):
    """NaN-aware separable Gaussian smoothing (sigma in pixels)."""
    r = max(1, int(3 * sigma + 0.5)); x = np.arange(-r, r + 1); k = np.exp(-0.5 * (x / sigma) ** 2); k /= k.sum()
    valid = np.isfinite(img); a = np.where(valid, img, 0.0); w = valid.astype(float)
    for axis in (0, 1):
        a = np.apply_along_axis(np.convolve, axis, a, k, 'same'); w = np.apply_along_axis(np.convolve, axis, w, k, 'same')
    return np.where(w > 1e-3, a / np.maximum(w, 1e-12), np.nan)


def local_contrast(img, sigma):
    """(x - local mean) / local standard deviation, both Gaussian-weighted with `sigma` pixels."""
    hp = img - gaussian(img, sigma)
    return hp / np.sqrt(gaussian(hp ** 2, sigma))


def auc_darker(corridor, background):
    """P(background pixel > corridor pixel): 1 = corridor always darker, 0.5 = no separation."""
    c = corridor[np.isfinite(corridor)]; b = background[np.isfinite(background)]
    x = np.concatenate([c, b]); order = np.argsort(x, kind='mergesort'); ranks = np.empty(len(x)); ranks[order] = np.arange(1, len(x) + 1)
    # average ranks over ties
    xs = x[order]; start = 0
    for i in range(1, len(xs) + 1):
        if i == len(xs) or xs[i] != xs[start]:
            if i - start > 1: ranks[order[start:i]] = (start + 1 + i) / 2
            start = i
    u = ranks[len(c):].sum() - len(b) * (len(b) + 1) / 2
    return float(u / (len(b) * len(c)))


def cohen_d(corridor, background):
    c = corridor[np.isfinite(corridor)]; b = background[np.isfinite(background)]
    pooled = math.sqrt(((len(c) - 1) * c.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(c) + len(b) - 2))
    return float((b.mean() - c.mean()) / pooled)


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


# ---------- acquire ----------

def run_grid(run):
    with rasterio.open(Path(run) / 'B08.tif') as src:
        return {'crs': src.crs, 'transform': src.transform, 'shape': (src.height, src.width)}


def acquire(args):
    run, out = Path(args.run), Path(args.out)
    if out.exists(): raise SystemExit(f'Output exists: {out}; choose a new directory')
    aoi_doc = load(run / 'aoi.geojson'); aoi = shape(aoi_doc['features'][0]['geometry'])
    pages = search(aoi.bounds, args.date_range)
    features = [f for p in pages for f in p['features']]
    chosen, skipped = select(features, aoi)
    if args.limit: chosen = chosen[:args.limit]
    if not chosen: raise SystemExit('No Sentinel-1 GRD products cover the AOI in ' + args.date_range)
    out.mkdir(parents=True); (out / 'scenes').mkdir()
    save(out / 'stac_search.json', {'request': {'url': STAC + '/search', 'collections': [COLLECTION],
                                                'bbox': list(aoi.bounds), 'datetime': args.date_range},
                                    'retrieved_utc': now(), 'pages': pages})
    sign, scenes, failures = Signer(), [], []
    ring = list(aoi.exterior.coords)
    for n, f in enumerate(chosen, 1):
        p, a = f['properties'], f['assets']
        try:
            # The catalogue's schema-product-* assets point to RFI annotations in recent IPF versions,
            # so derive the product annotation (geolocation grid) from the calibration path.
            hrefs = {f'schema-{k}-{pol}': a[f'schema-{k}-{pol}']['href'] for pol in POLS for k in ['calibration', 'noise']}
            hrefs['product-annotation-vh'] = hrefs['schema-calibration-vh'].replace('/annotation/calibration/calibration-', '/annotation/')
            xml, xml_meta = {}, {}
            for key, href in hrefs.items():
                r = get(sign(href)); xml[key] = ET.fromstring(r.content)
                xml_meta[key] = {'href': href, 'sha256': hashlib.sha256(r.content).hexdigest(), 'bytes': len(r.content)}
            ann = xml['product-annotation-vh']
            if ann.tag != 'product' or ann.findtext('adsHeader/polarisation') != 'VH': raise ValueError('unexpected product annotation')
            pts = geolocation(ann)
            with rasterio.open(sign(a['vh']['href'])) as src:
                tiff_gcps, _ = src.gcps
                with GCPTransformer(tiff_gcps) as t:
                    rr, cc = t.rowcol([x for x, _ in ring], [y for _, y in ring], op=float)
                r0 = max(0, int(min(rr)) - MARGIN_PX); c0 = max(0, int(min(cc)) - MARGIN_PX)
                r1 = min(src.height, int(max(rr)) + MARGIN_PX); c1 = min(src.width, int(max(cc)) + MARGIN_PX)
                shape_full = (src.height, src.width)
            # The TIFF GCPs and the annotation grid must be the same points.
            ref = {(round(g.row), round(g.col)): (g.x, g.y) for g in tiff_gcps}
            gap = max(math.hypot(ref[(round(q['line']), round(q['pixel']))][0] - q['longitude'],
                                 ref[(round(q['line']), round(q['pixel']))][1] - q['latitude']) for q in pts)
            if gap > 1e-6: raise ValueError(f'TIFF GCPs differ from annotation grid by {gap} deg')
            win = Window(c0, r0, c1 - c0, r1 - r0); bands = []
            for pol in POLS:
                with rasterio.open(sign(a[pol]['href'])) as src:
                    dn = src.read(1, window=win)
                bands.append(gamma0(dn, xml[f'schema-calibration-{pol}'], xml[f'schema-noise-{pol}'], r0, c0))
            stack = np.stack(bands)
            if not np.isfinite(stack).all(axis=0).mean() > 0.99: raise ValueError('window has more than 1% nodata')
            name = f['id']
            with rasterio.open(out / 'scenes' / f'{name}.tif', 'w', driver='GTiff', width=stack.shape[2], height=stack.shape[1],
                               count=2, dtype='float32', nodata=np.nan, compress='deflate') as dst:
                dst.write(stack); dst.set_band_description(1, 'gamma0_VV_linear'); dst.set_band_description(2, 'gamma0_VH_linear')
            gcps = local_gcps(pts, r0, c0, r1 - r0, c1 - c0)
            centre = min(gcps, key=lambda g: (g['longitude'] - aoi.centroid.x) ** 2 + (g['latitude'] - aoi.centroid.y) ** 2)
            proc = {e.tag: e.text for e in ann.find('imageAnnotation/processingInformation') if e.text and e.text.strip()}
            meta = {'id': name, 'product_identifier': p.get('s1:product_identifier'), 'datetime': p['datetime'],
                    'platform': p['platform'], 'orbit_state': p['sat:orbit_state'], 'relative_orbit': p['sat:relative_orbit'],
                    'absolute_orbit': p['sat:absolute_orbit'], 'orbit_source': p.get('s1:orbit_source'),
                    'timeliness': p.get('s1:product_timeliness'), 'processing_datetime': p.get('s1:processing_datetime'),
                    'platform_heading_deg': float(ann.findtext('.//platformHeading')),
                    'thermal_noise_correction_in_product': proc.get('thermalNoiseCorrectionPerformed'),
                    'window_row_col_height_width': [r0, c0, r1 - r0, c1 - c0], 'full_shape': list(shape_full),
                    'nearest_gcp_incidence_deg': centre['incidenceAngle'], 'nearest_gcp_height_m': centre['height'],
                    'nearest_gcp_look_azimuth_deg': centre['look_azimuth'], 'gcps': gcps,
                    'assets': {pol: a[pol]['href'] for pol in POLS}, 'annotation_xml': xml_meta,
                    'item_url': f"{STAC}/collections/{COLLECTION}/items/{name}"}
            save(out / 'scenes' / f'{name}.json', meta); scenes.append(name)
            print(f'[{n}/{len(chosen)}] {name} {p["sat:orbit_state"]} R{p["sat:relative_orbit"]} window {r1 - r0}x{c1 - c0}', flush=True)
        except Exception as e:
            failures.append({'id': f['id'], 'utc': now(), 'error': str(e)[:300]}); print('FAILED', f['id'], e, flush=True)
    manifest = {
        'layer': 'Sentinel-1 IW GRD gamma0 radar-geometry windows over AOI',
        'command': 'python3 -m subgrid.sentinel1 ' + ' '.join(sys.argv[1:]), 'python_source_commit': commit(),
        'run': str(run), 'aoi_file': str(run / 'aoi.geojson'), 'aoi_sha256': sha(run / 'aoi.geojson'),
        'aoi_version': aoi_doc['features'][0].get('properties', {}).get('version'),
        'catalogue': STAC, 'collection': COLLECTION, 'date_range': args.date_range, 'retrieved_utc': now(),
        'records_returned': len(features), 'products_selected': len(chosen), 'scenes_written': len(scenes),
        'skipped': skipped, 'failures': failures, 'scenes': scenes,
        'radiometry': 'gamma0 on the ellipsoid from the annotation calibration LUT (gamma), thermal noise '
                      '(range x azimuth vectors) subtracted from DN^2, floored at %g; linear power' % FLOOR,
        'attribution': ATTR, 'licence': 'Copernicus Sentinel data terms (free, full and open): ' + TERMS,
        'access': 'Microsoft Planetary Computer, anonymous collection SAS token',
        'files': {str(q.relative_to(out)): {'sha256': sha(q), 'bytes': q.stat().st_size}
                  for q in sorted(out.rglob('*')) if q.is_file()},
    }
    save(out / 'manifest.json', manifest)
    print(json.dumps({k: manifest[k] for k in ['records_returned', 'products_selected', 'scenes_written']} | {'failures': len(failures)}))


# ---------- composite ----------

def osm_lines(power_dir, to_m):
    """Segments between consecutive OSM power-way nodes that both have coordinates (in AOI bbox)."""
    raw = load(Path(power_dir) / 'overpass_power.json')
    nodes = {e['id']: (e['lon'], e['lat']) for e in raw['elements'] if e['type'] == 'node'}
    segs, ways = [], []
    for w in (e for e in raw['elements'] if e['type'] == 'way'):
        run_ = []
        for nid in w['nodes'] + [None]:
            if nid in nodes: run_.append(to_m(*nodes[nid])); continue
            if len(run_) > 1: segs.append(LineString(run_))
            run_ = []
        ways.append({'osm_way_id': w['id'], **{k: w['tags'][k] for k in ['name', 'voltage'] if k in w['tags']}})
    return MultiLineString(segs), ways, [to_m(*xy) for xy in nodes.values()]


def track_score(scenes, data, grid, height, sigma_hp):
    """Mean pairwise correlation of per-track high-passed dB composites at a trial scatterer height."""
    tracks = {}
    for s in scenes:
        g = shifted_gcps(s['gcps'], s['r0'], s['c0'], height)
        tracks.setdefault((s['orbit_state'], s['relative_orbit']), []).append(sum(geocode(data[s['id']][i], g, grid) for i in range(2)))
    comps = [db(np.mean(v, axis=0)) for v in tracks.values()]
    comps = [c - gaussian(c, sigma_hp) for c in comps]
    pairs = [corr(comps[i], comps[j]) for i in range(len(comps)) for j in range(i + 1, len(comps))]
    return float(np.mean(pairs)), {f'{k[0]} R{k[1]}': len(v) for k, v in tracks.items()}


def best_shift(a, b, max_px):
    """Integer shift (dy, dx) maximising corr(a[y, x], b[y+dy, x+dx]), refined by parabola per axis."""
    h, w = a.shape; m = max_px; core = a[m:h - m, m:w - m]
    grid = np.array([[corr(core, b[m + dy:h - m + dy, m + dx:w - m + dx]) for dx in range(-m, m + 1)] for dy in range(-m, m + 1)])
    iy, ix = np.unravel_index(np.argmax(grid), grid.shape)
    def refine(y0, y1, y2):
        den = y0 - 2 * y1 + y2
        return 0.5 * (y0 - y2) / den if den < 0 else 0.0
    dy = iy - m + (refine(*grid[iy - 1:iy + 2, ix]) if 0 < iy < 2 * m else 0)
    dx = ix - m + (refine(*grid[iy, ix - 1:ix + 2]) if 0 < ix < 2 * m else 0)
    return float(dy), float(dx), float(grid.max())


def composite(args):
    src_dir, run = Path(args.dir), Path(args.run); out = src_dir / args.name
    if out.exists(): raise SystemExit(f'Output exists: {out}; choose a new --name')
    m = load(src_dir / 'manifest.json')
    for name, meta in m['files'].items():
        if sha(src_dir / name) != meta['sha256']: raise ValueError(f'Checksum mismatch: {name}')
    if m['aoi_sha256'] != sha(run / 'aoi.geojson'): raise SystemExit('Sentinel-1 windows were cut for a different AOI file.')
    grid = run_grid(run); h, w = grid['shape']
    scenes, data = [], {}
    for name in m['scenes']:
        meta = load(src_dir / 'scenes' / f'{name}.json'); r0, c0, _, _ = meta['window_row_col_height_width']
        with rasterio.open(src_dir / 'scenes' / f'{name}.tif') as s: data[name] = s.read()
        scenes.append({**meta, 'r0': r0, 'c0': c0})

    # 1. Effective scattering height from cross-track agreement (VV+VH power).
    heights = np.arange(args.height_min, args.height_max + 1e-9, args.height_step)
    curve = []
    for hh in heights:
        score, tracks = track_score(scenes, data, grid, float(hh), args.highpass_px); curve.append(score)
        print(f'height {hh:5.1f} m  track agreement {score:.4f}', flush=True)
    i = int(np.argmax(curve)); best = float(heights[i])
    if 0 < i < len(curve) - 1:   # parabolic refinement
        y0, y1, y2 = curve[i - 1], curve[i], curve[i + 1]; den = y0 - 2 * y1 + y2
        if den < 0: best += 0.5 * (y0 - y2) / den * args.height_step
    edge = i in (0, len(curve) - 1)
    peaks = [float(heights[k]) for k in range(1, len(curve) - 1) if curve[k] >= curve[k - 1] and curve[k] >= curve[k + 1]]
    unc_height = float(np.mean([s['nearest_gcp_height_m'] for s in scenes]))
    uncorrected_score, _ = track_score(scenes, data, grid, None, args.highpass_px)
    # Independent check: raw ascending-descending offset without height correction, and the
    # scatterer height it implies along the mean look direction.
    raw_dir = {}
    for d in ('ascending', 'descending'):
        sel = [s for s in scenes if s['orbit_state'] == d]
        if not sel: raw_dir[d] = (None, []); continue
        c = db(np.mean([sum(geocode(data[s['id']][k], shifted_gcps(s['gcps'], s['r0'], s['c0'], None), grid) for k in range(2)) for s in sel], axis=0))
        raw_dir[d] = (c - gaussian(c, args.highpass_px), sel)
    offset = None
    if len(raw_dir['ascending'][1]) and len(raw_dir['descending'][1]):
        dy, dx, rmax = best_shift(raw_dir['ascending'][0], raw_dir['descending'][0], 15)
        px = abs(grid['transform'].a)
        # Displacement toward the sensor is dh / tan(inc) per geometry; project on the asc look azimuth.
        la = np.mean([s['nearest_gcp_look_azimuth_deg'] for s in raw_dir['ascending'][1]])
        ux, uy = math.sin(math.radians(la)), math.cos(math.radians(la))
        sep = (dx * ux - dy * uy) * px     # descending minus ascending position along the asc look azimuth (raster rows increase southwards)
        cot = np.mean([1 / math.tan(math.radians(s['nearest_gcp_incidence_deg'])) for s in raw_dir['ascending'][1]]) + \
              np.mean([1 / math.tan(math.radians(s['nearest_gcp_incidence_deg'])) for s in raw_dir['descending'][1]])
        offset = {'descending_minus_ascending_px_row_col': [round(dy, 2), round(dx, 2)], 'peak_correlation': round(rmax, 4),
                  'separation_along_ascending_look_m': round(sep, 1), 'implied_height_m': round(unc_height + sep / cot, 1)}

    # 2. Geocode at that height; harmonise each scene to the stack median level per polarisation.
    geo = {}
    for s in scenes:
        g = shifted_gcps(s['gcps'], s['r0'], s['c0'], best)
        geo[s['id']] = np.stack([geocode(data[s['id']][k], g, grid) for k in range(2)])
    valid = np.all([np.isfinite(v).all(axis=0) for v in geo.values()], axis=0)
    if valid.mean() < 0.999: raise SystemExit(f'Only {valid.mean():.3%} of grid pixels valid in every scene')
    level = {s['id']: [float(np.median(db(geo[s['id']][k][valid]))) for k in range(2)] for s in scenes}
    target = [float(np.median([level[n][k] for n in level])) for k in range(2)]
    harm = {n: np.stack([geo[n][k] * 10 ** ((target[k] - level[n][k]) / 10) for k in range(2)]) for n in geo}
    stack = np.stack(list(harm.values()))                       # scene, pol, y, x (linear)
    mean_lin = stack.mean(axis=0)
    vv, vh = db(mean_lin[0]), db(mean_lin[1]); ratio = vh - vv
    by_dir = {d: db(np.stack([harm[s['id']] for s in scenes if s['orbit_state'] == d]).mean(axis=0)[1])
              for d in sorted({s['orbit_state'] for s in scenes})}
    lc_vh, lc_vv = local_contrast(vh, args.contrast_px), local_contrast(vv, args.contrast_px)
    products = {'vh_db': vh, 'vv_db': vv, 'vh_local_contrast': lc_vh, 'vv_vh_local_contrast': (lc_vh + lc_vv) / 2}
    s2_date = load(run / 'manifest.json')['layers']['sentinel2']['acquisition_datetime'][:10]
    nearest = min(scenes, key=lambda s: abs((datetime.fromisoformat(s['datetime'][:10]) - datetime.fromisoformat(s2_date)).days))
    diagnostics = {'cross_ratio_db': ratio, 'cross_ratio_local_contrast': local_contrast(ratio, args.contrast_px),
                   'single_scene_vh_db (' + nearest['id'] + ')': db(harm[nearest['id']][1]),
                   **{f'vh_db_{d}_only': v for d, v in by_dir.items()},
                   'vh_db_without_height_correction': db(np.mean([geocode(data[s['id']][1], shifted_gcps(s['gcps'], s['r0'], s['c0'], None), grid) for s in scenes], axis=0))}

    # 3. Contrast against references: OSM power-line segments (external) and the provisional axis.
    to_m = Transformer.from_crs(4326, grid['crs'], always_xy=True).transform
    rows, cols = np.mgrid[0:h, 0:w]; xs, ys = rasterio.transform.xy(grid['transform'], rows.ravel(), cols.ravel())
    pix = shapely.points(np.array(xs), np.array(ys))
    lines, ways, nodes = osm_lines(args.power, to_m)
    axis = shp_transform(to_m, shape(load(run / 'axis.geojson')['features'][0]['geometry']))
    d_nodes = shapely.distance(pix, shapely.multipoints(nodes)).reshape(h, w)
    # Two backgrounds per reference: the rest of the image (what a map reader compares against)
    # and a local ring beside the corridor (mostly the adjacent forest).
    refs = {}
    for label, geom in [('osm_power_lines', lines), ('provisional_axis', axis)]:
        d = shapely.distance(pix, geom).reshape(h, w)
        core = (d <= args.corridor_half_width) & valid
        away = (d >= args.background_min) & (d_nodes >= args.background_min) & valid
        refs[label + ' vs rest_of_image'] = (core, away)
        refs[label + ' vs local_ring'] = (core, away & (d <= args.background_max))
    scores = {}
    for name, img in {**products, **diagnostics}.items():
        scores[name] = {ref: {'auc_corridor_darker': round(auc_darker(img[c], img[b]), 4),
                              'cohen_d': round(cohen_d(img[c], img[b]), 3)} for ref, (c, b) in refs.items()}
    primary = 'osm_power_lines vs rest_of_image'
    display = max(products, key=lambda k: scores[k][primary]['auc_corridor_darker'])
    c, b = refs[primary]
    sigma_scan = {str(sg): round(auc_darker(*(lambda x: (x[c], x[b]))(local_contrast(vh, sg))), 4) for sg in (5, 10, 15, 20, 30)}
    img = products[display]; lo, hi = (float(x) for x in np.nanpercentile(img[valid], [2, 98]))

    out.mkdir()
    bands = list(products.items())
    with rasterio.open(out / 'products.tif', 'w', driver='GTiff', width=w, height=h, count=len(bands), dtype='float32',
                       crs=grid['crs'], transform=grid['transform'], nodata=np.nan, compress='deflate') as dst:
        for k, (name, arr) in enumerate(bands, 1):
            dst.write(np.where(valid, arr, np.nan).astype('float32'), k); dst.set_band_description(k, name)
    save(out / 'contrast.json', {'references': {
        'osm_power_lines': {'source': str(Path(args.power) / 'overpass_power.json'), 'ways': ways, 'segments': len(lines.geoms),
                            'note': 'segments join consecutive way nodes inside the AOI bbox; unlinked towers/poles are excluded from the corridor class but kept out of the background'},
        'provisional_axis': {'source': str(run / 'axis.geojson'), 'note': 'manually interpreted, provisional'}},
        'corridor_class': f'pixel centre within {args.corridor_half_width} m of the reference line',
        'background_classes': {'rest_of_image': f'>= {args.background_min} m from the reference line and from any OSM tower/pole',
                               'local_ring': f'as rest_of_image, but <= {args.background_max} m from the reference line'},
        'metrics': {'auc_corridor_darker': 'P(background pixel > corridor pixel); 0.5 = no separation, 1 = complete; invariant to monotonic display stretches',
                    'cohen_d': '(mean background - mean corridor) / pooled SD, in product units'},
        'pixels': {r: {'corridor': int(c.sum()), 'background': int(b.sum())} for r, (c, b) in refs.items()},
        'scores': scores, 'display_product': display, 'primary_score': primary,
        'vh_local_contrast_sigma_scan_px': {'reference': primary, 'auc_corridor_darker': sigma_scan, 'used': args.contrast_px,
                                            'note': 'the default sigma was chosen from this scan, so the display score is optimistic'},
        'selection_note': 'display product = highest primary AUC among composite products, so its score is optimistic for that reference; '
                          'the axis scores are a secondary check on largely the same corridor, not independent validation'})
    manifest = {
        'layer': 'Sentinel-1 GRD temporal composite harmonised to the Sentinel-2 run grid',
        'command': 'python3 -m subgrid.sentinel1 ' + ' '.join(sys.argv[1:]), 'python_source_commit': commit(), 'created_utc': now(),
        'source_dir': str(src_dir), 'source_manifest_sha256': sha(src_dir / 'manifest.json'), 'run': str(run),
        'aoi_sha256': m['aoi_sha256'], 'grid': {'crs': str(grid['crs']), 'transform': list(grid['transform'])[:6], 'shape': [h, w],
                                                'source': str(run / 'B08.tif')},
        'scenes': [{'id': s['id'], 'datetime': s['datetime'], 'platform': s['platform'], 'orbit_state': s['orbit_state'],
                    'relative_orbit': s['relative_orbit'], 'orbit_source': s['orbit_source'],
                    'incidence_deg': round(s['nearest_gcp_incidence_deg'], 2), 'look_azimuth_deg': round(s['nearest_gcp_look_azimuth_deg'], 1),
                    'annotation_height_m': round(s['nearest_gcp_height_m'], 2),
                    'harmonisation_db': [round(target[k] - level[s['id']][k], 3) for k in range(2)]} for s in scenes],
        'date_first': min(s['datetime'] for s in scenes), 'date_last': max(s['datetime'] for s in scenes),
        'tracks': tracks,
        'geocoding': {'method': 'GDAL thin-plate spline through annotation geolocation grid points within two grid steps of the window, moved along the local look azimuth by (h - annotation height) / tan(incidence)',
                      'effective_height_m': round(best, 2), 'height_search_m': [float(heights[0]), float(heights[-1]), args.height_step],
                      'height_at_search_edge': edge, 'track_agreement_curve': [round(c, 5) for c in curve],
                      'track_agreement_local_maxima_m': peaks,
                      'track_agreement_uncorrected': round(uncorrected_score, 5), 'mean_annotation_height_m': round(unc_height, 2),
                      'uncorrected_asc_desc_offset': offset,
                      'interpretation': 'effective scattering height above the ellipsoid, combining terrain, geoid and the height of '
                                        'C-band scattering in the canopy; not a terrain height',
                      'resampling': 'bilinear on linear gamma0', 'highpass_sigma_px': args.highpass_px},
        'harmonisation': {'method': 'per scene and polarisation, scale linear gamma0 so its AOI median dB equals the stack median; then mean of linear power over all scenes',
                          'target_median_db': {'vv': round(target[0], 3), 'vh': round(target[1], 3)}},
        'products': {name: {'band': k} for k, (name, _) in enumerate(bands, 1)},
        'local_contrast_sigma_px': args.contrast_px,
        'display': {'product': display, 'stretch': [round(lo, 4), round(hi, 4)], 'stretch_basis': '2nd-98th percentile over valid AOI grid pixels',
                    'scores': {r: scores[display][r]['auc_corridor_darker'] for r in refs},
                    'baselines': {r: {k: scores[k][r]['auc_corridor_darker'] for k in scores if k.startswith(('single_scene', 'vh_db_without', 'vh_db'))} for r in refs}},
        'attribution': m['attribution'], 'licence': m['licence'],
        'limitations': 'Effective height is one value for the AOI, estimated from track agreement; it is not a DEM. Ellipsoid gamma0 without terrain flattening (flat AOI). '
                       'Steel towers and conductors can be bright point or line scatterers, so a corridor is not uniformly dark. '
                       'Local contrast normalisation also darkens any narrow low-backscatter feature (roads, ditches, field edges). '
                       'Contrast scores are diagnostics against OSM and the provisional axis, not edge-position accuracy.',
    }
    manifest['files'] = {p: {'sha256': sha(out / p), 'bytes': (out / p).stat().st_size} for p in ['products.tif', 'contrast.json']}
    save(out / 'manifest.json', manifest)
    print(json.dumps({'effective_height_m': manifest['geocoding']['effective_height_m'], 'local_maxima': peaks, 'offset_check': offset,
                      'display': display, 'stretch': manifest['display']['stretch'],
                      'auc': {k: {r: v[r]['auc_corridor_darker'] for r in refs} for k, v in scores.items()}}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    a = sub.add_parser('acquire', help='search, select and store calibrated radar windows')
    a.add_argument('--run', required=True, help='Run directory with aoi.geojson')
    a.add_argument('--out', required=True, help='New directory, e.g. data/raw/s1-grd-<area>-<dates>')
    a.add_argument('--date-range', default='2025-08-01T00:00:00Z/2025-09-30T23:59:59Z')
    a.add_argument('--limit', type=int, help='Keep only the first N passes (testing)')
    a.set_defaults(func=acquire)
    c = sub.add_parser('composite', help='geocode, harmonise and build contrast products')
    c.add_argument('--dir', required=True, help='Directory written by acquire')
    c.add_argument('--run', required=True, help='Run whose B08.tif grid and AOI to use')
    c.add_argument('--power', required=True, help='subgrid.osm_power directory (corridor reference for scoring)')
    c.add_argument('--name', default='composite', help='Output subdirectory inside --dir')
    c.add_argument('--height-min', type=float, default=-20); c.add_argument('--height-max', type=float, default=80)
    c.add_argument('--height-step', type=float, default=2)
    c.add_argument('--highpass-px', type=float, default=5, help='Gaussian sigma removed before track correlation')
    c.add_argument('--contrast-px', type=float, default=20, help='Gaussian sigma (pixels) of local contrast normalisation')
    c.add_argument('--corridor-half-width', type=float, default=15)
    c.add_argument('--background-min', type=float, default=60); c.add_argument('--background-max', type=float, default=200)
    c.set_defaults(func=composite)
    args = ap.parse_args(); args.func(args)


if __name__ == '__main__': main()
