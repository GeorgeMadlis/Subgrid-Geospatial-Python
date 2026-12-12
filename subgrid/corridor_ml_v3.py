"""Track B (v3) corridor detection: multi-year Sentinel-2 persistence, local
ring-median contrast, multi-scale bilateral line filters, and gap-bridged
line-segment post-processing across Estonian regional AOIs.

Commands:
  develop   5-fold regional-cluster CV on dev AOIs, ablation ladder, freeze v3 protocol
  test      Single assessment on held-out South-East Estonia AOIs with frozen v3 protocol
"""
import argparse
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import rasterio
import rasterio.features
import shapely
from scipy import fft as sp_fft, ndimage
from shapely.geometry import box, mapping, shape
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, log_loss, precision_recall_curve, roc_auc_score

from subgrid.corridor_data import CLEAR_SCL, TO_LL, TO_M
from subgrid.corridor_ml import (
    MINOR_LINE_IGNORE,
    POS_HALF_WIDTH,
    UNLINKED_TOWER_IGNORE,
    block_bootstrap,
    boot_fn,
    line_filter,
    line_kernels,
    line_metrics,
    load,
    local_contrast,
    nan_gaussian,
    now,
    osm_reference,
    pixel_metrics,
    pixel_points,
    remove_small,
    save,
    sha,
    transport,
)

ROOT = Path(__file__).resolve().parent.parent
IGNORE_V3 = 100.0
MIN_PX_V3 = 10


# ---------- fast spatial & bilateral line operators ----------

def ring_median_contrast(x, box_m=300.0, px_m=10.0):
    """Local median/MAD anomaly computed at 2x coarse scale (immune to narrow strips & towers)."""
    h, w = x.shape
    h2, w2 = (h + 1) // 2, (w + 1) // 2
    pad_h, pad_w = h2 * 2 - h, w2 * 2 - w
    xp = np.pad(x.astype('float32'), ((0, pad_h), (0, pad_w)), mode='edge')
    coarse = np.nanmean(xp.reshape(h2, 2, w2, 2), axis=(1, 3))
    med_fill = float(np.nanmedian(coarse)) if np.isfinite(coarse).any() else 0.0
    cf = np.where(np.isfinite(coarse), coarse, med_fill)
    k = max(5, int(round(box_m / (px_m * 2.0))) | 1)
    med_c = ndimage.median_filter(cf, size=k, mode='reflect')
    mad_c = ndimage.median_filter(np.abs(cf - med_c), size=k, mode='reflect') * 1.4826
    med = np.repeat(np.repeat(med_c, 2, axis=0), 2, axis=1)[:h, :w]
    mad = np.repeat(np.repeat(mad_c, 2, axis=0), 2, axis=1)[:h, :w]
    return ((x - med) / np.maximum(mad, 1e-3)).astype('float32')


def annulus_contrast(x, sigma_in=3.0, sigma_out=15.0):
    """Gaussian annulus background anomaly excluding inner pixels."""
    w = np.isfinite(x)
    x0 = np.where(w, x, 0.0)
    wf = w.astype('float64')
    num_out = ndimage.gaussian_filter(x0, sigma_out, mode='reflect')
    den_out = ndimage.gaussian_filter(wf, sigma_out, mode='reflect')
    num_in = ndimage.gaussian_filter(x0, sigma_in, mode='reflect')
    den_in = ndimage.gaussian_filter(wf, sigma_in, mode='reflect')
    # Subtract inner core weight proportional to area ratio (sigma_in / sigma_out)^2
    alpha = (sigma_in / sigma_out) ** 2
    den = np.maximum(den_out - alpha * den_in, 1e-6)
    mu = (num_out - alpha * num_in) / den
    var_num = ndimage.gaussian_filter(np.where(w, (x - mu) ** 2, 0.0), sigma_out, mode='reflect')
    sd = np.sqrt(np.maximum(var_num / np.maximum(den_out, 1e-6), 1e-8))
    return np.where(w, (x - mu) / sd, np.nan).astype('float32')


def build_bilateral_kernels(half_length, centre, flank, angles=range(0, 180, 15)):
    """Return list of (K_centre, K_left, K_right) oriented strip kernels."""
    r = int(np.ceil(max(half_length, flank[1]) + 1))
    dy, dx = np.mgrid[-r : r + 1, -r : r + 1]
    out = []
    for a in angles:
        t = np.radians(a)
        u = dx * np.cos(t) - dy * np.sin(t)
        v = dx * np.sin(t) + dy * np.cos(t)
        inside = np.abs(u) <= half_length
        c = inside & (np.abs(v) <= centre)
        fl = inside & (v >= flank[0]) & (v <= flank[1])
        fr = inside & (v <= -flank[0]) & (v >= -flank[1])
        out.append((c / c.sum(), fl / fl.sum(), fr / fr.sum()))
    return out


def bilateral_line_features(x, kernel_sets):
    """Two-sided corridor detector: requires strip to differ from BOTH left and right flanks."""
    fill = float(np.nanmedian(x)) if np.isfinite(x).any() else 0.0
    filled = np.where(np.isfinite(x), x, fill).astype('float32')
    h, w = filled.shape
    kh, kw = kernel_sets[0][0].shape
    rh, rw = kh // 2, kw // 2
    # Reflect the image at its edge before convolution. Zero padding would
    # introduce artificial line contrast along the AOI boundary.
    padded = np.pad(filled, ((rh, rh), (rw, rw)), mode='reflect')
    fh = sp_fft.next_fast_len(padded.shape[0] + kh - 1)
    fw = sp_fft.next_fast_len(padded.shape[1] + kw - 1)
    # Stack all (3 * n_angles) kernels and cache their rFFT per (shape, kernel_set_id).
    cache_key = (id(kernel_sets), fh, fw)
    k_fft = _KERNEL_FFT_CACHE.get(cache_key)
    if k_fft is None:
        n_ang = len(kernel_sets)
        kc_stack = np.stack([k[0] for k in kernel_sets]).astype('float32')
        kl_stack = np.stack([k[1] for k in kernel_sets]).astype('float32')
        kr_stack = np.stack([k[2] for k in kernel_sets]).astype('float32')
        k_all = np.concatenate([kc_stack, kl_stack, kr_stack], axis=0)
        k_fft = sp_fft.rfft2(k_all, s=(fh, fw), axes=(-2, -1))
        _KERNEL_FFT_CACHE[cache_key] = (n_ang, k_fft)
    n_ang, k_fft = _KERNEL_FFT_CACHE[cache_key]
    img_fft = sp_fft.rfft2(padded, s=(fh, fw))
    conv = sp_fft.irfft2(img_fft[None, :, :] * k_fft, s=(fh, fw), axes=(-2, -1))
    conv = conv[:, 2 * rh : 2 * rh + h, 2 * rw : 2 * rw + w]
    mc, ml, mr = conv[:n_ang], conv[n_ang : 2 * n_ang], conv[2 * n_ang :]
    dl = mc - ml
    dr = mc - mr
    bi_pos = np.minimum(dl, dr)
    bi_neg = np.minimum(-dl, -dr)
    sym = 0.5 * (dl + dr)
    pos_max = bi_pos.max(axis=0).astype('float32')
    neg_max = bi_neg.max(axis=0).astype('float32')
    pos_coh = (pos_max - np.median(bi_pos, axis=0)).astype('float32')
    neg_coh = (neg_max - np.median(bi_neg, axis=0)).astype('float32')
    sym_max = sym.max(axis=0).astype('float32')
    sym_min = sym.min(axis=0).astype('float32')
    return pos_max, neg_max, pos_coh, neg_coh, sym_max, sym_min


_KERNEL_FFT_CACHE = {}
#Prebuild multi-scale bilateral kernel banks once.
KERN_NARROW = build_bilateral_kernels(half_length=10, centre=1.5, flank=(3.5, 7.5))
KERN_WIDE = build_bilateral_kernels(half_length=14, centre=3.5, flank=(7.5, 13.5))
KERN_V2 = line_kernels()


# ---------- data loading & feature construction ----------

def load_aoi_v3(run_dir):
    run = Path(run_dir)
    m = load(run / 'manifest.json')
    with rasterio.open(run / 's2.tif') as src:
        dn25 = src.read().astype('float32')
        names25 = list(src.descriptions)
        transform = src.transform
        crs = src.crs
    off25 = m['layers']['sentinel2']['boa_offset']
    refl25 = {n: np.where(dn25[i] > 0, (dn25[i] + off25) / 10000.0, np.nan) for i, n in enumerate(names25)}
    with rasterio.open(run / 'SCL.tif') as src:
        scl25 = src.read(1)
    with rasterio.open(run / 'worldcover.tif') as src:
        wc = src.read(1)

    my = np.load(run / 's2_multiyear.npz')
    my_bands = [str(b) for b in my['bands']]
    my_dn = my['dn'].astype('float32')
    my_scl = my['scl']
    my_off = my['boa_offsets'].astype('float32')
    my_years = my['years'].astype(int)

    valid_yr = np.isin(my_scl, CLEAR_SCL) & np.all(my_dn > 0, axis=1)
    # Reflectance cube: (Y, B, H, W)
    refl_my = np.where(
        valid_yr[:, None, :, :],
        (my_dn + my_off[:, None, None, None]) / 10000.0,
        np.nan,
    )
    valid25 = np.isin(scl25, CLEAR_SCL) & np.all([np.isfinite(v) for v in refl25.values()], axis=0)
    n_valid_years = valid_yr.sum(axis=0)
    # Common valid mask for fair comparison across 2025-only and multi-year arms.
    valid = valid25 & (n_valid_years >= 2)

    return {
        'run': run,
        'manifest': m,
        'refl25': refl25,
        'scl25': scl25,
        'wc': wc,
        'my_years': my_years,
        'my_bands': my_bands,
        'refl_my': refl_my,
        'valid_yr': valid_yr,
        'n_valid_years': n_valid_years,
        'valid': valid,
        'transform': transform,
        'crs': crs,
        'shape': scl25.shape,
    }


def _add_line_bank(f, g, prefix, arr, group):
    for scale_name, ks in [('narrow', KERN_NARROW), ('wide', KERN_WIDE)]:
        pmax, nmax, pcoh, ncoh, smax, smin = bilateral_line_features(arr, ks)
        for suf, val in [
            ('bi_pos', pmax),
            ('bi_neg', nmax),
            ('bi_pos_coh', pcoh),
            ('bi_neg_coh', ncoh),
            ('sym_max', smax),
            ('sym_min', smin),
        ]:
            k = f'{prefix}_{scale_name}_{suf}'
            f[k] = val
            g[k] = group


def build_features_v3(a):
    """Build matched feature banks for:
      - 'v2_s2': v2's 2025 S2 spectral + S2 spatial context (including raw bands)
      - 'trackA_2025': 2025 S2 contrast-only + multi-scale bilateral lines (no raw bands)
      - 'trackB_multiyear': 2020-2025 temporal persistence + Track A multi-scale contrast
    """
    r25 = a['refl25']
    nd25 = lambda p, q: ((r25[p] - r25[q]) / (r25[p] + r25[q] + 1e-6)).astype('float32')
    idx25 = {
        'NDVI': nd25('B08', 'B04'),
        'NDMI': nd25('B8A', 'B11'),
        'NBR': nd25('B08', 'B12'),
        'NDRE': nd25('B8A', 'B05'),
        'NDWI': nd25('B03', 'B08'),
    }

    f, g = {}, {}
    def add(name, arr, group):
        f[name] = arr.astype('float32')
        g[name] = group

    # 1. v2 S2-only baseline features (for matched comparison on the 30/10 AOI cohort)
    for b in ['B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B11', 'B12']:
        add(f'v2_{b}', r25[b], 'v2_s2')
    for k, v in idx25.items():
        add(f'v2_{k}', v, 'v2_s2')
    for name, base in [('NDVI', idx25['NDVI']), ('B08', r25['B08']), ('B11', r25['B11'])]:
        for s in (3, 10):
            add(f'v2_{name}_lc_s{s}', local_contrast(base, s), 'v2_s2')
    for name, base in [('NDVI', idx25['NDVI']), ('B11', r25['B11'])]:
        hi, lo = line_filter(base, KERN_V2)
        add(f'v2_{name}_line_max', hi, 'v2_s2')
        add(f'v2_{name}_line_min', lo, 'v2_s2')
    m3 = ndimage.uniform_filter(np.nan_to_num(idx25['NDVI'], nan=float(np.nanmedian(idx25['NDVI']))), 3)
    m32 = ndimage.uniform_filter(np.nan_to_num(idx25['NDVI'], nan=float(np.nanmedian(idx25['NDVI']))) ** 2, 3)
    add('v2_NDVI_std3x3', np.sqrt(np.maximum(m32 - m3 * m3, 0)), 'v2_s2')

    # 2. Track A (2025 S2, raw-band-free local anomalies & multi-scale bilateral lines)
    for name, base in [
        ('NDVI', idx25['NDVI']),
        ('NDMI', idx25['NDMI']),
        ('NBR', idx25['NBR']),
        ('NDRE', idx25['NDRE']),
        ('B11', r25['B11']),
        ('B08', r25['B08']),
    ]:
        add(f'ta25_{name}_ring_med', ring_median_contrast(base, box_m=300.0), 'trackA_2025')
        add(f'ta25_{name}_ann_s3_15', annulus_contrast(base, sigma_in=3.0, sigma_out=15.0), 'trackA_2025')
        add(f'ta25_{name}_lc_s3', local_contrast(base, 3), 'trackA_2025')
    for name, base in [('NDVI', idx25['NDVI']), ('NDMI', idx25['NDMI']), ('NBR', idx25['NBR']), ('B11', r25['B11'])]:
        _add_line_bank(f, g, f'ta25_{name}', base, 'trackA_2025')

    # 3. Track B (2020-2025 multi-year temporal persistence + spatial line filters on MY medians)
    bm = {b: i for i, b in enumerate(a['my_bands'])}
    cube = a['refl_my']
    def my_nd(p, q):
        xp, xq = cube[:, bm[p]], cube[:, bm[q]]
        return (xp - xq) / (xp + xq + 1e-6)

    my_series = {
        'NDVI': my_nd('B08', 'B04'),
        'NDMI': my_nd('B8A', 'B11'),
        'NBR': my_nd('B08', 'B12'),
        'NDRE': my_nd('B8A', 'B05'),
        'B11': cube[:, bm['B11']],
        'B08': cube[:, bm['B08']],
    }
    yrs = a['my_years']
    early_mask = yrs <= 2021
    recent_mask = yrs >= 2024
    my_meds = {}

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for name, ser in my_series.items():
            q25, med, q75 = np.nanquantile(ser, [0.25, 0.50, 0.75], axis=0)
            iqr = q75 - q25
            sd = np.nanstd(ser, axis=0)
            early = np.nanmean(ser[early_mask], axis=0) if early_mask.any() else med
            recent = np.nanmean(ser[recent_mask], axis=0) if recent_mask.any() else med
            trend = recent - early
            latest_anom = (r25[name] if name in r25 else idx25[name]) - med

            my_meds[name] = med
            add(f'my_{name}_iqr', iqr, 'trackB_multiyear')
            add(f'my_{name}_std', sd, 'trackB_multiyear')
            add(f'my_{name}_trend', trend, 'trackB_multiyear')
            add(f'my_{name}_2025_minus_med', latest_anom, 'trackB_multiyear')
            if name in ('NDVI', 'NBR', 'NDMI'):
                add(f'my_{name}_min', np.nanmin(ser, axis=0), 'trackB_multiyear')
            if name == 'B11':
                add('my_B11_max', np.nanmax(ser, axis=0), 'trackB_multiyear')
            add(f'my_{name}_med_ring', ring_median_contrast(med, box_m=300.0), 'trackB_multiyear')
            add(f'my_{name}_med_ann', annulus_contrast(med, sigma_in=3.0, sigma_out=15.0), 'trackB_multiyear')
            if name in ('NBR', 'B11', 'NDVI'):
                add(f'my_{name}_iqr_ring', ring_median_contrast(iqr, box_m=300.0), 'trackB_multiyear')

    for name in ('NDVI', 'NDMI', 'NBR', 'B11'):
        _add_line_bank(f, g, f'my_{name}_med', my_meds[name], 'trackB_multiyear')
    add('my_valid_years', a['n_valid_years'].astype('float32'), 'trackB_multiyear')

    names = list(f)
    return names, g, np.stack([f[n] for n in names], axis=-1)


# ---------- weak labels ----------

def labels_for_aoi(a, ignore_to=IGNORE_V3):
    pts = pixel_points(a)
    h, w = a['shape']
    ref, minor, towers = osm_reference(a, min_kv=35.0)
    geoms = [r['geom'] for r in ref]
    if (a['run'] / 'axis.geojson').exists() and a['manifest'].get('aoi_id') == 'parnu':
        axis = shape(load(a['run'] / 'axis.geojson')['features'][0]['geometry'])
        geoms.append(shapely.transform(axis, lambda c: np.column_stack(TO_M(c[:, 0], c[:, 1]))))
    reference = shapely.union_all(geoms)
    d = shapely.distance(pts, reference).reshape(h, w)
    y = np.zeros((h, w), np.int8)
    y[d <= ignore_to] = -1
    y[d <= POS_HALF_WIDTH] = 1
    if minor:
        dm = shapely.distance(pts, shapely.union_all([m['geom'] for m in minor])).reshape(h, w)
        y[(dm <= MINOR_LINE_IGNORE) & (y == 0)] = -1
    if towers:
        dt = shapely.distance(pts, shapely.multipoints(towers)).reshape(h, w)
        y[(dt <= UNLINKED_TOWER_IGNORE) & (y == 0)] = -1
    y[~a['valid']] = -1
    return y, d, reference


def ref_samples(a, reference, step=10.0):
    t = a['transform']
    h, w = a['shape']
    ref = reference.intersection(box(*a['manifest']['aoi_bounds']))
    pts = [
        l.interpolate(s)
        for l in (ref.geoms if hasattr(ref, 'geoms') else [ref])
        if l.length > 0
        for s in np.arange(step / 2, l.length, step)
    ]
    rc = [(int((p.y - t.f) / t.e), int((p.x - t.c) / t.a)) for p in pts]
    return np.array([(r, c) for r, c in rc if 0 <= r < h and 0 <= c < w and a['valid'][r, c]])


# ---------- gap-bridged line-segment post-processing ----------

def _line_se(length_px, angle_deg):
    r = length_px // 2
    se = np.zeros((2 * r + 1, 2 * r + 1), dtype=bool)
    t = np.radians(angle_deg)
    for s in np.linspace(-r, r, max(2 * length_px, 3)):
        x = int(round(r + s * np.cos(t)))
        y = int(round(r + s * np.sin(t)))
        if 0 <= y < 2 * r + 1 and 0 <= x < 2 * r + 1:
            se[y, x] = True
    return se


LINE_SES = {
    L: [_line_se(L, a) for a in range(0, 180, 15)]
    for L in (7, 11, 15)
}


def directional_closing(mask, bridge_px):
    if bridge_px <= 1 or not mask.any():
        return mask
    ses = LINE_SES[bridge_px]
    out = mask.copy()
    for se in ses:
        out |= ndimage.binary_closing(mask, structure=se)
    return out


def bend_safe_segment_filter(mask, min_length_m, max_width_m, res=10.0):
    """Bend-invariant strip filter using perimeter-based length/width and inscribed width."""
    if min_length_m <= 0 and not np.isfinite(max_width_m):
        return mask
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask
    keep = np.zeros(n + 1, bool)
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        comp = lab[sl] == i
        area_px = int(comp.sum())
        if area_px < 3:
            continue
        # 4-connected boundary edges estimate perimeter in pixels cleanly.
        pad = np.pad(comp, 1, constant_values=False)
        perim_px = int(
            (pad[1:, :] != pad[:-1, :]).sum() + (pad[:, 1:] != pad[:, :-1]).sum()
        )
        area_m2 = area_px * res * res
        perim_m = max(perim_px * res, 2.0 * res)
        eff_width_m = 2.0 * area_m2 / perim_m
        eff_len_m = 0.5 * perim_m
        max_inscribed_w = 2.0 * float(ndimage.distance_transform_edt(pad).max()) * res
        keep[i] = (
            eff_len_m >= min_length_m
            and eff_width_m <= max_width_m
            and max_inscribed_w <= max_width_m * 1.5
        )
    return keep[lab]


def postprocess_v3(prob, threshold, bridge_px=0, min_length_m=0, max_width_m=np.inf, mask_to_orig=True):
    base = remove_small(np.nan_to_num(prob) >= threshold, MIN_PX_V3)
    if bridge_px <= 1 and min_length_m <= 0 and not np.isfinite(max_width_m):
        return base
    bridged = directional_closing(base, bridge_px)
    kept = bend_safe_segment_filter(bridged, min_length_m, max_width_m)
    return (base & kept) if mask_to_orig else kept


def fast_objective(det, samples, dist):
    if not det.any():
        return 0.0, 0.0, 0.0
    d = ndimage.distance_transform_edt(~det) * 10.0
    rec = float(np.mean(d[samples[:, 0], samples[:, 1]] <= POS_HALF_WIDTH)) if len(samples) else 0.0
    prec = float(np.mean(dist[det] <= IGNORE_V3))
    return (2 * rec * prec / (rec + prec) if rec + prec else 0.0), rec, prec


# ---------- cohort loading & experiment ----------

FEATURE_ARM_GROUPS = {
    'v2_s2': ['v2_s2'],
    'trackA_2025': ['trackA_2025'],
    'trackB_multiyear': ['trackA_2025', 'trackB_multiyear'],
}


def load_cohort_items(cohort_doc, aois_dir, split):
    items = []
    for entry in cohort_doc['aois']:
        if entry['split'] != split:
            continue
        run_dir = Path(aois_dir) / entry['aoi_id']
        a = load_aoi_v3(run_dir)
        names, groups, X = build_features_v3(a)
        y, d, ref = labels_for_aoi(a)
        items.append({
            'entry': entry,
            'a': a,
            'X': X,
            'y': y,
            'd': d,
            'ref': ref,
            'samples': ref_samples(a, ref),
            'transport': transport(a),
        })
    return items, names, groups


def eval_predictions(items, probs, dets):
    """Pooled pixel metrics + mean per-AOI line metrics."""
    ys = np.concatenate([it['y'][it['y'] >= 0] for it in items])
    ps = np.concatenate([np.nan_to_num(p)[it['y'] >= 0] for it, p in zip(items, probs)])
    ds = np.concatenate([det[it['y'] >= 0] for it, det in zip(items, dets)])
    pm = pixel_metrics(ys, ps, ds)

    per_aoi = []
    for it, p, det in zip(items, probs, dets):
        lm = line_metrics(it['a'], it['ref'], det, it['d'], transport_geom=it['transport'], zones=(45.0, IGNORE_V3))
        for tol in (30.0, 45.0):
            lm[f'line_length_recall_tol{int(tol)}'] = line_metrics(it['a'], it['ref'], det, it['d'], tol=tol)['line_length_recall']
        ap_i = float(average_precision_score(it['y'][it['y'] >= 0] == 1, np.nan_to_num(p)[it['y'] >= 0]))
        per_aoi.append({'aoi_id': it['entry']['aoi_id'], 'max_kv': it['entry'].get('max_kv'), 'ap': ap_i, **lm})

    def mean_key(k):
        vals = [x[k] for x in per_aoi if x.get(k) is not None]
        return float(np.mean(vals)) if vals else None

    agg = pm | {
        'mean_aoi_ap': mean_key('ap'),
        'line_length_recall_15m': mean_key('line_length_recall'),
        'line_length_recall_30m': mean_key('line_length_recall_tol30'),
        'line_length_recall_45m': mean_key('line_length_recall_tol45'),
        'area_precision_within_45m': mean_key('area_precision_within_45m'),
        'area_precision_within_100m': mean_key('area_precision_within_100m'),
        'false_area_fraction_near_roads_rail_20m': mean_key('false_area_fraction_near_roads_rail_20m'),
        'total_detected_area_ha': float(sum(x['detected_area_ha'] for x in per_aoi)),
        'per_aoi': per_aoi,
    }
    return agg


def subsample_xy(items, cols, max_neg_per_aoi=12000, seed=0):
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for it in items:
        y = it['y']
        pos = np.argwhere(y == 1)
        neg = np.argwhere(y == 0)
        if len(neg) > max_neg_per_aoi:
            sel = rng.choice(len(neg), max_neg_per_aoi, replace=False)
            neg = neg[sel]
        pts = np.vstack([pos, neg])
        Xs.append(it['X'][pts[:, 0], pts[:, 1]][:, cols])
        ys.append(y[pts[:, 0], pts[:, 1]])
    return np.vstack(Xs), np.concatenate(ys)


def hgb_v3(lr=0.05, leaves=31, min_leaf=100, l2=1.0, iters=120, seed=0):
    return HistGradientBoostingClassifier(
        learning_rate=lr,
        max_leaf_nodes=leaves,
        min_samples_leaf=min_leaf,
        l2_regularization=l2,
        max_iter=iters,
        early_stopping=False,
        class_weight='balanced',
        random_state=seed,
    )


def develop(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cohort = load(args.cohort)
    dev_items, names, groups = load_cohort_items(cohort, args.aois, 'dev')
    folds = sorted({it['entry']['dev_fold'] for it in dev_items})
    print(f'Loaded {len(dev_items)} dev AOIs across {len(folds)} spatial folds; {len(names)} total features', flush=True)

    # 1. Ablation ladder across feature arms (5-fold spatial cluster CV)
    arm_results = {}
    oof_by_arm = {}
    for arm, grp_list in FEATURE_ARM_GROUPS.items():
        cols = [i for i, n in enumerate(names) if groups[n] in grp_list]
        oof = [None] * len(dev_items)
        fold_aps = []
        # Tune iteration count on fold AP
        iter_grid = (40, 80, 120, 200)
        stage_aps = {it_n: [] for it_n in iter_grid}
        fold_models = []

        for f_id in folds:
            tr = [it for it in dev_items if it['entry']['dev_fold'] != f_id]
            va_idx = [idx for idx, it in enumerate(dev_items) if it['entry']['dev_fold'] == f_id]
            Xt, yt = subsample_xy(tr, cols, max_neg_per_aoi=args.max_neg_per_aoi, seed=f_id)
            mdl = hgb_v3(lr=0.05, leaves=31, min_leaf=100, iters=max(iter_grid), seed=f_id).fit(Xt, yt)
            fold_models.append((va_idx, mdl))

            va_X = np.concatenate([dev_items[idx]['X'][dev_items[idx]['y'] >= 0][:, cols] for idx in va_idx])
            va_y = np.concatenate([dev_items[idx]['y'][dev_items[idx]['y'] >= 0] == 1 for idx in va_idx])
            # Keep only requested stages: retaining every full prediction array
            # makes memory grow with both validation pixels and iterations.
            for it_n, pred in enumerate(mdl.staged_predict_proba(va_X), 1):
                if it_n in stage_aps:
                    stage_aps[it_n].append(float(average_precision_score(va_y, pred[:, 1])))

        best_iter = max(iter_grid, key=lambda n: np.mean(stage_aps[n]))
        for va_idx, mdl in fold_models:
            # Refit with exact best_iter for clean OOF probabilities
            f_id = dev_items[va_idx[0]]['entry']['dev_fold']
            tr = [it for it in dev_items if it['entry']['dev_fold'] != f_id]
            Xt, yt = subsample_xy(tr, cols, max_neg_per_aoi=args.max_neg_per_aoi, seed=f_id)
            m_best = hgb_v3(lr=0.05, leaves=31, min_leaf=100, iters=best_iter, seed=f_id).fit(Xt, yt)
            va_ps = []
            va_ys = []
            for idx in va_idx:
                it = dev_items[idx]
                p = m_best.predict_proba(it['X'].reshape(-1, len(names))[:, cols])[:, 1].reshape(it['a']['shape'])
                p[~it['a']['valid']] = np.nan
                oof[idx] = p
                va_ps.append(np.nan_to_num(p)[it['y'] >= 0])
                va_ys.append(it['y'][it['y'] >= 0] == 1)
            fold_aps.append(float(average_precision_score(np.concatenate(va_ys), np.concatenate(va_ps))))

        # Best pixel F1 threshold (without geometric filter)
        ys_all = np.concatenate([it['y'][it['y'] >= 0] == 1 for it in dev_items])
        ps_all = np.concatenate([np.nan_to_num(p)[it['y'] >= 0] for it, p in zip(dev_items, oof)])
        pr, rc, th = precision_recall_curve(ys_all, ps_all)
        f1s = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
        th_raw = float(th[int(np.nanargmax(f1s[:-1]))])
        dets_raw = [remove_small(np.nan_to_num(p) >= th_raw, MIN_PX_V3) for p in oof]
        ev = eval_predictions(dev_items, oof, dets_raw)
        arm_results[arm] = {
            'n_features': len(cols),
            'best_iter': best_iter,
            'stage_mean_ap': {str(k): round(float(np.mean(v)), 4) for k, v in stage_aps.items()},
            'fold_aps': [round(x, 4) for x in fold_aps],
            'threshold_raw_f1': th_raw,
            'metrics': {k: v for k, v in ev.items() if k != 'per_aoi'},
            'per_aoi': ev['per_aoi'],
        }
        oof_by_arm[arm] = oof
        print(f"ARM {arm}: best_iter={best_iter} pooled_AP={ev['average_precision']:.3f} F1={ev['f1']:.3f} line_rec={ev['line_length_recall_15m']:.3f} area_p100={ev['area_precision_within_100m']:.3f}", flush=True)

    # 2. Tune gap-bridged line-segment post-processing on the primary Track B OOF probabilities
    primary_arm = 'trackB_multiyear'
    oof_b = oof_by_arm[primary_arm]
    grid = []
    for th in np.round(np.arange(0.35, 0.86, 0.05), 2):
        for bridge_px in (0, 7, 11):
            for min_len in (0, 250, 450, 700):
                for max_w in (80.0, 120.0, np.inf):
                    if bridge_px > 0 and min_len == 0 and not np.isfinite(max_w):
                        continue
                    dets = [
                        postprocess_v3(p, float(th), bridge_px=bridge_px, min_length_m=min_len, max_width_m=max_w, mask_to_orig=True)
                        for p in oof_b
                    ]
                    objs = [fast_objective(d, it['samples'], it['d']) for d, it in zip(dets, dev_items)]
                    hm = float(np.mean([o[0] for o in objs]))
                    rec = float(np.mean([o[1] for o in objs]))
                    prec = float(np.mean([o[2] for o in objs]))
                    zero_aois = int(sum(1 for d in dets if not d.any()))
                    grid.append({
                        'threshold': float(th),
                        'bridge_px': bridge_px,
                        'min_length_m': min_len,
                        'max_width_m': None if not np.isfinite(max_w) else max_w,
                        'mean_hm': round(hm, 4),
                        'mean_line_recall': round(rec, 4),
                        'mean_area_prec_100': round(prec, 4),
                        'zero_detection_aois': zero_aois,
                    })

    # Select best post-processing with zero empty-AOI collapse when feasible, else best mean_hm.
    valid_grid = [g_ for g_ in grid if g_['zero_detection_aois'] == 0] or grid
    best_pp = max(valid_grid, key=lambda g_: g_['mean_hm'])
    no_geom = max(
        [g_ for g_ in grid if g_['bridge_px'] == 0 and g_['min_length_m'] == 0 and g_['max_width_m'] is None],
        key=lambda g_: g_['mean_hm'],
    )
    dets_pp = [
        postprocess_v3(
            p,
            best_pp['threshold'],
            bridge_px=best_pp['bridge_px'],
            min_length_m=best_pp['min_length_m'],
            max_width_m=best_pp['max_width_m'] or np.inf,
            mask_to_orig=True,
        )
        for p in oof_b
    ]
    ev_pp = eval_predictions(dev_items, oof_b, dets_pp)
    print(f"POSTPROC best={best_pp} -> F1={ev_pp['f1']:.3f} line_rec={ev_pp['line_length_recall_15m']:.3f} area_p100={ev_pp['area_precision_within_100m']:.3f}", flush=True)

    # 3. Save frozen v3 protocol (without reading test_se!)
    protocol = {
        'version': 'v3',
        'frozen_utc': now(),
        'cohort_file': str(args.cohort),
        'dev_aoi_ids': [it['entry']['aoi_id'] for it in dev_items],
        'arms': {
            arm: {
                'features': [names[i] for i, n in enumerate(names) if groups[n] in grp_list],
                'max_iter': arm_results[arm]['best_iter'],
                'threshold_raw_f1': arm_results[arm]['threshold_raw_f1'],
            }
            for arm, grp_list in FEATURE_ARM_GROUPS.items()
        },
        'primary_arm': primary_arm,
        'hyperparameters': {'lr': 0.05, 'leaves': 31, 'min_leaf': 100, 'l2_regularization': 1.0, 'class_weight': 'balanced'},
        'postprocessing': best_pp,
        'postprocessing_no_geom': no_geom,
        'label_rule': {
            'positive_half_width_m': POS_HALF_WIDTH,
            'ignore_to_m': IGNORE_V3,
            'reference': 'OSM power=line >=35 kV (+ provisional axis in parnu dev AOI only)',
        },
        'max_neg_per_aoi': args.max_neg_per_aoi,
    }
    save(out / 'protocol_v3_frozen.json', protocol)
    save(
        out / 'develop_v3.json',
        {
            'command': 'python -m subgrid.corridor_ml_v3 ' + ' '.join(sys.argv[1:]),
            'runtime_s': round(time.time() - t0, 1),
            'python_source_commit': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
            'arms': arm_results,
            'primary_postprocessed_oof': {k: v for k, v in ev_pp.items() if k != 'per_aoi'},
            'primary_postprocessed_per_aoi': ev_pp['per_aoi'],
            'postprocessing_best': best_pp,
            'postprocessing_no_geom': no_geom,
            'postprocessing_grid_top15': sorted(grid, key=lambda g_: g_['mean_hm'], reverse=True)[:15],
        },
    )
    print(f'Saved frozen v3 protocol in {time.time() - t0:.1f}s -> {out / "protocol_v3_frozen.json"}')


def test(args):
    out = Path(args.out)
    pr = load(out / 'protocol_v3_frozen.json')
    t0 = time.time()
    cohort = load(args.cohort)
    dev_items, names, groups = load_cohort_items(cohort, args.aois, 'dev')
    test_items, names_t, _ = load_cohort_items(cohort, args.aois, 'test_se')
    assert names == names_t

    results = {}
    saved_probs = {}
    saved_dets = {}

    for arm, cfg in pr['arms'].items():
        cols = [names.index(n) for n in cfg['features']]
        Xt, yt = subsample_xy(dev_items, cols, max_neg_per_aoi=pr['max_neg_per_aoi'], seed=42)
        hp = pr['hyperparameters']
        mdl = hgb_v3(lr=hp['lr'], leaves=hp['leaves'], min_leaf=hp['min_leaf'], l2=hp['l2_regularization'], iters=cfg['max_iter'], seed=42).fit(Xt, yt)
        probs = []
        for it in test_items:
            p = mdl.predict_proba(it['X'].reshape(-1, len(names))[:, cols])[:, 1].reshape(it['a']['shape'])
            p[~it['a']['valid']] = np.nan
            probs.append(p)
        dets_raw = [remove_small(np.nan_to_num(p) >= cfg['threshold_raw_f1'], MIN_PX_V3) for p in probs]
        ev = eval_predictions(test_items, probs, dets_raw)
        results[f'{arm} (raw threshold)'] = ev
        saved_probs[arm] = probs
        saved_dets[f'{arm}_raw'] = dets_raw

        if arm == pr['primary_arm']:
            pp = pr['postprocessing']
            dets_pp = [
                postprocess_v3(
                    p,
                    pp['threshold'],
                    bridge_px=pp['bridge_px'],
                    min_length_m=pp['min_length_m'],
                    max_width_m=pp['max_width_m'] or np.inf,
                    mask_to_orig=True,
                )
                for p in probs
            ]
            ev_pp = eval_predictions(test_items, probs, dets_pp)
            # AOI-cluster bootstrap over the 10 held-out test AOIs (1000 resamples)
            rng = np.random.default_rng(0)
            boot_vals = []
            for _ in range(1000):
                sel = rng.integers(0, len(test_items), len(test_items))
                yb = np.concatenate([test_items[i]['y'][test_items[i]['y'] >= 0] == 1 for i in sel])
                pb = np.concatenate([np.nan_to_num(probs[i])[test_items[i]['y'] >= 0] for i in sel])
                db_ = np.concatenate([dets_pp[i][test_items[i]['y'] >= 0] for i in sel])
                pm_b = pixel_metrics(yb.astype(np.int8), pb, db_)
                lr_b = np.mean([ev_pp['per_aoi'][i]['line_length_recall'] for i in sel])
                ap100_b = np.mean([ev_pp['per_aoi'][i]['area_precision_within_100m'] for i in sel if ev_pp['per_aoi'][i]['area_precision_within_100m'] is not None] or [0.0])
                boot_vals.append([pm_b['average_precision'], pm_b['f1'], lr_b, ap100_b])
            bv = np.array(boot_vals)
            ev_pp['aoi_bootstrap_95ci'] = {
                k: [round(float(np.percentile(bv[:, j], 2.5)), 4), round(float(np.percentile(bv[:, j], 97.5)), 4)]
                for j, k in enumerate(['average_precision', 'f1', 'line_length_recall_15m', 'area_precision_within_100m'])
            }
            results['v3 primary (Track B + gap-bridged segments)'] = ev_pp
            saved_dets['primary_pp'] = dets_pp

            # Also report no-geometry threshold matched from dev
            ng = pr['postprocessing_no_geom']
            dets_ng = [remove_small(np.nan_to_num(p) >= ng['threshold'], MIN_PX_V3) for p in probs]
            results['v3 Track B (threshold only, no geometry filter)'] = eval_predictions(test_items, probs, dets_ng)

    # Random baseline
    rng = np.random.default_rng(42)
    rnd_probs = [rng.random(it['a']['shape']) for it in test_items]
    rnd_dets = [remove_small(p >= 0.95, MIN_PX_V3) for p in rnd_probs]
    results['Random (M0)'] = eval_predictions(test_items, rnd_probs, rnd_dets)

    summary = {
        k: {
            m: v[m]
            for m in [
                'average_precision', 'roc_auc', 'f1', 'precision', 'recall', 'iou',
                'mean_aoi_ap', 'line_length_recall_15m', 'line_length_recall_30m',
                'line_length_recall_45m', 'area_precision_within_45m',
                'area_precision_within_100m', 'false_area_fraction_near_roads_rail_20m',
                'total_detected_area_ha',
            ]
        }
        for k, v in results.items()
    }
    save(
        out / 'test_v3.json',
        {
            'command': 'python -m subgrid.corridor_ml_v3 ' + ' '.join(sys.argv[1:]),
            'assessed_utc': now(),
            'runtime_s': round(time.time() - t0, 1),
            'protocol_sha256': sha(out / 'protocol_v3_frozen.json'),
            'test_aoi_ids': [it['entry']['aoi_id'] for it in test_items],
            'summary': summary,
            'results': results,
        },
    )

    # Save per-AOI GeoJSON predictions for the primary arm for inspection
    pred_dir = out / 'test_geojson'
    pred_dir.mkdir(exist_ok=True)
    for it, det in zip(test_items, saved_dets['primary_pp']):
        feats = [
            {
                'type': 'Feature',
                'geometry': mapping(shapely.transform(shape(g), lambda c: np.column_stack(TO_LL(c[:, 0], c[:, 1])))),
                'properties': {'class': 'detected corridor (v3)', 'aoi_id': it['entry']['aoi_id']},
            }
            for g, v in rasterio.features.shapes(det.astype('uint8'), mask=det, transform=it['a']['transform'])
            if v == 1
        ]
        save(pred_dir / f"{it['entry']['aoi_id']}_v3.geojson", {'type': 'FeatureCollection', 'features': feats})

    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('develop', 'test'):
        sp = sub.add_parser(name)
        sp.add_argument('--cohort', default='runs/corridor-v3/cohort.json')
        sp.add_argument('--aois', default='runs/corridor-v3/aois')
        sp.add_argument('--out', default='runs/corridor-v3/ml')
        sp.add_argument('--max-neg-per-aoi', type=int, default=12000)
        sp.set_defaults(func=develop if name == 'develop' else test)
    args = p.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
