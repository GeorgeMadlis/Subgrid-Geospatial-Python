"""v5 U-Net variants for linear-structure detection (grouped 5-fold CV, or a final fit).

Extends ``linear_v4_unet`` with:
  * ``--heads LP``  one network, two output heads (LAS target, power target), summed losses;
  * ``--strip``     the 60 v4 strip features as extra input channels (13 -> 73 channels);
  * ``--edge-weight w``  extra BCE weight on negative pixels lying on mapped land-cover edges
                    (runs/linear-v5/edges/<aid>.npz, written by ``subgrid.linear_v5 edges``);
  * ``--seed``      repeat runs for seed variance;
  * ``--final``     fit on all development AOIs and predict a list of other AOIs (frozen test).

Standalone (numpy + torch), like the v4 script. Writes runs/linear-v5/oof/<tag>_<head>.npz.

  python subgrid/linear_v5_unet.py --heads LP --seed 0
  python subgrid/linear_v5_unet.py --heads LP --strip --seed 0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from linear_v4_unet import LAYERS, UNet, norm_stats, prep, soft_skel  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
V4 = ROOT / 'runs' / 'linear-v4'
OUT = ROOT / 'runs' / 'linear-v5'


def load_item(aid, cache_dir, label_dir, strip, edge_dir=None, fold=-1):
    z = np.load(cache_dir / f'{aid}.npz')
    x = np.stack([z[f'L_{k}'] for k in LAYERS]).astype('float32')
    if strip:
        x = np.concatenate([x, np.moveaxis(z['X4'], -1, 0).astype('float32')], 0)
    valid = z['valid']
    it = {'aid': aid, 'fold': fold, 'x': x, 'valid': valid}
    lab = label_dir / f'{aid}.npz'
    if lab.exists():
        yL = np.load(lab)['y'].astype('int8').copy()
        yL[~valid] = -1
        yP = z['yP'].astype('int8').copy()
        yP[~valid] = -1
        it['y'] = {'L': yL, 'P': yP}
    e = edge_dir / f'{aid}.npz' if edge_dir else None
    it['edge'] = np.load(e)['edge'].astype('float32') if e is not None and e.exists() else np.zeros(valid.shape, 'float32')
    return it


def batch(items, heads, size, bs, rng):
    xs, ys, ms, es = [], [], [], []
    for _ in range(bs):
        it = items[rng.integers(len(items))]
        _, h, w = it['xn'].shape
        r, c = rng.integers(0, h - size + 1), rng.integers(0, w - size + 1)
        x = it['xn'][:, r:r + size, c:c + size]
        y = np.stack([it['y'][hd][r:r + size, c:c + size] for hd in heads])
        e = it['edge'][r:r + size, c:c + size]
        k = rng.integers(4)
        x, y, e = np.rot90(x, k, (1, 2)), np.rot90(y, k, (1, 2)), np.rot90(e, k)
        if rng.random() < 0.5:
            x, y, e = x[:, :, ::-1], y[:, :, ::-1], e[:, ::-1]
        xs.append(x.copy())
        ys.append((y == 1).astype('float32'))
        ms.append((y >= 0).astype('float32'))
        es.append(e.copy()[None])
    return [torch.from_numpy(np.stack(a)) for a in (xs, ys, ms, es)]


def head_loss(logit, y, m, pos_weight, edge, edge_weight, w_cl=0.5):
    """Masked BCE (pos_weight; extra weight on edge negatives) + Dice + w_cl * clDice for one head."""
    wmap = m * (1.0 + (edge_weight - 1.0) * edge * (1.0 - y))
    bce = F.binary_cross_entropy_with_logits(logit, y, weight=wmap, pos_weight=pos_weight, reduction='sum') / m.sum().clamp(min=1)
    p = torch.sigmoid(logit) * m
    yt = y * m
    dice = 1 - (2 * (p * yt).sum() + 1) / (p.sum() + yt.sum() + 1)
    sp, sy = soft_skel(p), soft_skel(yt)
    tprec = ((sp * yt).sum() + 1) / (sp.sum() + 1)
    tsens = ((sy * p).sum() + 1) / (sy.sum() + 1)
    return bce + dice + w_cl * (1 - 2 * tprec * tsens / (tprec + tsens))


def predict(model, xn, dev):
    """Rot90 test-time augmentation; returns (n_heads, h, w)."""
    _, h, w = xn.shape
    outs = []
    with torch.no_grad():
        for k in range(4):
            xr = np.rot90(xn, k, (1, 2)).copy()
            hr, wr = xr.shape[1:]
            Hr, Wr = int(np.ceil(hr / 8) * 8), int(np.ceil(wr / 8) * 8)
            xr = np.pad(xr, ((0, 0), (0, Hr - hr), (0, Wr - wr)), mode='reflect')
            p = torch.sigmoid(model(torch.from_numpy(xr)[None].to(dev)))[0].cpu().numpy()[:, :hr, :wr]
            outs.append(np.rot90(p, -k, (1, 2)))
    return np.mean(outs, 0)[:, :h, :w].astype('float32')


def train(tr, heads, a, dev, seed_offset):
    mu, sd = norm_stats(tr)
    pw = []
    for hd in heads:
        npos = sum((it['y'][hd] == 1).sum() for it in tr)
        nneg = sum((it['y'][hd] == 0).sum() for it in tr)
        pw.append(float(min(nneg / max(npos, 1), 20.0)))
    pos_weight = [torch.tensor(v, dtype=torch.float32, device=dev) for v in pw]
    model = UNet(tr[0]['x'].shape[0]).to(dev)
    model.out = nn.Conv2d(model.out.in_channels, len(heads), 1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=a.iters)
    rng = np.random.default_rng(seed_offset)
    for it in tr:
        it['xn'] = prep(it['x'], mu, sd)
    losses = []
    t0 = time.time()
    model.train()
    for i in range(a.iters):
        x, y, m, e = (t.to(dev) for t in batch(tr, heads, a.size, a.bs, rng))
        logit = model(x)
        loss = sum(head_loss(logit[:, j:j + 1], y[:, j:j + 1], m[:, j:j + 1], pos_weight[j], e, a.edge_weight)
                   for j in range(len(heads)))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss))
        if (i + 1) % 500 == 0:
            print(f'  iter {i + 1} loss {np.mean(losses[-500:]):.4f} ({time.time() - t0:.0f}s)', flush=True)
    model.eval()
    return model, mu, sd, {'loss_last500': float(np.mean(losses[-500:])), 'pos_weight': dict(zip(heads, pw))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort', default=str(ROOT / 'runs' / 'corridor-v3' / 'cohort-dev29.json'))
    ap.add_argument('--heads', default='LP', help='any of L, P (e.g. L, P, LP)')
    ap.add_argument('--strip', action='store_true')
    ap.add_argument('--edge-weight', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--iters', type=int, default=3000)
    ap.add_argument('--bs', type=int, default=12)
    ap.add_argument('--size', type=int, default=128)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--final', action='store_true', help='fit on all dev AOIs; predict --predict-aois')
    ap.add_argument('--predict-cache', default=None, help='cache dir of the AOIs to predict (final mode)')
    ap.add_argument('--predict-aois', nargs='*', default=[])
    ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    a = ap.parse_args()
    heads = list(a.heads)
    tag = a.tag or f"UNET{'' if not a.strip else 'S'}_{a.heads}{'_E%g' % a.edge_weight if a.edge_weight != 1 else ''}_s{a.seed}"
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    edge_dir = OUT / 'edges' if a.edge_weight != 1 else None
    aois = [e for e in json.loads(Path(a.cohort).read_text())['aois'] if e['split'] == 'dev']
    items = [load_item(e['aoi_id'], V4 / 'cache', V4 / 'labels', a.strip, edge_dir, int(e['dev_fold'])) for e in aois]
    log = {'tag': tag, 'heads': heads, 'strip': a.strip, 'edge_weight': a.edge_weight, 'seed': a.seed,
           'iters': a.iters, 'bs': a.bs, 'size': a.size, 'device': a.device, 'channels': int(items[0]['x'].shape[0]),
           'loss': 'sum over heads of masked BCE(pos_weight, edge-negative weight) + Dice + 0.5 clDice', 'folds': {}}
    (OUT / 'oof').mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.final:
        model, mu, sd, info = train(items, heads, a, dev, 1000 * a.seed + 99)
        log['final'] = info
        pdir = OUT / 'test_pred'
        pdir.mkdir(parents=True, exist_ok=True)
        cache = Path(a.predict_cache)
        out = {hd: {} for hd in heads}
        for aid in a.predict_aois:
            it = load_item(aid, cache, cache.parent / 'labels', a.strip)
            p = predict(model, prep(it['x'], mu, sd), dev)
            for j, hd in enumerate(heads):
                q = p[j].copy()
                q[~it['valid']] = np.nan
                out[hd][aid] = q
            print(f'  predicted {aid}', flush=True)
        for hd in heads:
            np.savez_compressed(pdir / f'{tag}_{hd}.npz', **out[hd])
        torch.save(model.state_dict(), pdir / f'{tag}.pt')
        np.savez(pdir / f'{tag}_norm.npz', mu=mu, sd=sd)
    else:
        oof = {hd: {} for hd in heads}
        for k in sorted({it['fold'] for it in items}):
            print(f'fold {k}', flush=True)
            tr = [it for it in items if it['fold'] != k]
            te = [it for it in items if it['fold'] == k]
            model, mu, sd, info = train(tr, heads, a, dev, 1000 * a.seed + k)
            for it in te:
                p = predict(model, prep(it['x'], mu, sd), dev)
                for j, hd in enumerate(heads):
                    q = p[j].copy()
                    q[~it['valid']] = np.nan
                    oof[hd][it['aid']] = q
            log['folds'][k] = info
        for hd in heads:
            np.savez_compressed(OUT / 'oof' / f'{tag}_{hd}.npz', **oof[hd])
    log['runtime_s'] = round(time.time() - t0, 1)
    (OUT / f'{tag}_log.json').write_text(json.dumps(log, indent=1))
    print('done', tag, log['runtime_s'], flush=True)


if __name__ == '__main__':
    main()
