"""Small U-Net with a connectivity-aware loss for v4 LAS detection (grouped 5-fold CV).

Standalone: needs only numpy and torch, so it can run in a separate environment
(torch wheels for Intel macOS require numpy < 2). Reads the per-AOI caches written by
``subgrid.linear_v4`` and the LAS labels from ``subgrid.linear_v4_data``; writes
out-of-fold probabilities to runs/linear-v4/oof/UNET_<target>.npz.

  python subgrid/linear_v4_unet.py --target L --iters 3000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'runs' / 'linear-v4'
LAYERS = ('NDVI', 'NDMI', 'B11', 'B08', 'B04', 'myNDVI_med', 'myNDVI_iqr', 'myB11_med',
          'wc_tree', 'wc_grass', 'wc_crop', 'wc_built', 'wc_water')


def load_data(cohort, target):
    aois = [e for e in json.loads(Path(cohort).read_text())['aois'] if e['split'] == 'dev']
    items = []
    for e in aois:
        z = np.load(OUT / 'cache' / f"{e['aoi_id']}.npz")
        x = np.stack([z[f'L_{k}'] for k in LAYERS]).astype('float32')
        valid = z['valid']
        if target == 'L':
            y = np.load(OUT / 'labels' / f"{e['aoi_id']}.npz")['y'].astype('int8')
        else:
            y = z['yP'].astype('int8')
        y = y.copy()
        y[~valid] = -1
        items.append({'aid': e['aoi_id'], 'fold': int(e['dev_fold']), 'x': x, 'y': y, 'valid': valid})
    return items


def norm_stats(items):
    xs = np.concatenate([it['x'][:, it['valid']] for it in items], axis=1)
    mu = np.nanmean(xs, axis=1)
    sd = np.nanstd(xs, axis=1) + 1e-6
    return mu[:, None, None].astype('float32'), sd[:, None, None].astype('float32')


def prep(x, mu, sd):
    return np.nan_to_num((x - mu) / sd, nan=0.0).astype('float32')


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, cin, c=24):
        super().__init__()
        self.e1, self.e2, self.e3, self.b = block(cin, c), block(c, 2 * c), block(2 * c, 4 * c), block(4 * c, 8 * c)
        self.u3, self.d3 = nn.ConvTranspose2d(8 * c, 4 * c, 2, 2), block(8 * c, 4 * c)
        self.u2, self.d2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2), block(4 * c, 2 * c)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * c, c, 2, 2), block(2 * c, c)
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        b = self.b(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(b), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)


def soft_skel(x, iters=8):
    """Soft morphological skeleton (Shit et al. 2021, clDice)."""
    def erode(z):
        return -F.max_pool2d(-z, 3, 1, 1)

    def dilate(z):
        return F.max_pool2d(z, 3, 1, 1)

    skel = F.relu(x - dilate(erode(x)))
    for _ in range(iters):
        x = erode(x)
        delta = F.relu(x - dilate(erode(x)))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def loss_fn(logit, y, m, pos_weight, w_cl=0.5):
    bce = F.binary_cross_entropy_with_logits(logit, y, weight=m, pos_weight=pos_weight, reduction='sum') / m.sum().clamp(min=1)
    p = torch.sigmoid(logit) * m
    yt = y * m
    dice = 1 - (2 * (p * yt).sum() + 1) / (p.sum() + yt.sum() + 1)
    sp, sy = soft_skel(p), soft_skel(yt)
    tprec = ((sp * yt).sum() + 1) / (sp.sum() + 1)
    tsens = ((sy * p).sum() + 1) / (sy.sum() + 1)
    cldice = 1 - 2 * tprec * tsens / (tprec + tsens)
    return bce + dice + w_cl * cldice


def batch(items, size, bs, rng):
    xs, ys, ms = [], [], []
    for _ in range(bs):
        it = items[rng.integers(len(items))]
        _, h, w = it['xn'].shape
        r, c = rng.integers(0, h - size + 1), rng.integers(0, w - size + 1)
        x = it['xn'][:, r:r + size, c:c + size]
        y = it['y'][r:r + size, c:c + size]
        k = rng.integers(4)
        x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k)
        if rng.random() < 0.5:
            x, y = x[:, :, ::-1], y[:, ::-1]
        xs.append(x.copy())
        ys.append((y == 1).astype('float32')[None])
        ms.append((y >= 0).astype('float32')[None])
    return [torch.from_numpy(np.stack(a)) for a in (xs, ys, ms)]


def predict(model, xn, dev):
    _, h, w = xn.shape
    H, W = int(np.ceil(h / 8) * 8), int(np.ceil(w / 8) * 8)
    pad = np.pad(xn, ((0, 0), (0, H - h), (0, W - w)), mode='reflect')
    outs = []
    with torch.no_grad():
        for k in range(4):            # rot90 test-time augmentation
            xr = np.rot90(pad, k, (1, 2)).copy()
            hr, wr = xr.shape[1:]
            Hr, Wr = int(np.ceil(hr / 8) * 8), int(np.ceil(wr / 8) * 8)
            xr = np.pad(xr, ((0, 0), (0, Hr - hr), (0, Wr - wr)), mode='reflect')
            p = torch.sigmoid(model(torch.from_numpy(xr)[None].to(dev)))[0, 0].cpu().numpy()[:hr, :wr]
            outs.append(np.rot90(p, -k))
    return np.mean(outs, 0)[:h, :w].astype('float32')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort', default=str(ROOT / 'runs' / 'corridor-v3' / 'cohort-dev29.json'))
    ap.add_argument('--target', default='L', choices=['L', 'P'])
    ap.add_argument('--iters', type=int, default=3000)
    ap.add_argument('--bs', type=int, default=12)
    ap.add_argument('--size', type=int, default=128)
    ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = torch.device(a.device)
    items = load_data(a.cohort, a.target)
    oof, log = {}, {'target': a.target, 'iters': a.iters, 'bs': a.bs, 'size': a.size, 'device': a.device,
                    'layers': LAYERS, 'loss': 'masked BCE(pos_weight) + Dice + 0.5 clDice', 'folds': {}}
    t0 = time.time()
    for k in sorted({it['fold'] for it in items}):
        tr = [it for it in items if it['fold'] != k]
        te = [it for it in items if it['fold'] == k]
        mu, sd = norm_stats(tr)
        for it in items:
            it['xn'] = prep(it['x'], mu, sd)
        npos = sum((it['y'] == 1).sum() for it in tr)
        nneg = sum((it['y'] == 0).sum() for it in tr)
        pos_weight = torch.tensor(float(min(nneg / max(npos, 1), 20.0)), dtype=torch.float32, device=dev)
        model = UNet(len(LAYERS)).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=a.iters)
        rng = np.random.default_rng(k)
        losses = []
        model.train()
        for i in range(a.iters):
            x, y, m = (t.to(dev) for t in batch(tr, a.size, a.bs, rng))
            loss = loss_fn(model(x), y, m, pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss))
            if (i + 1) % 500 == 0:
                print(f'fold {k} iter {i + 1} loss {np.mean(losses[-500:]):.4f} ({time.time() - t0:.0f}s)', flush=True)
        model.eval()
        for it in te:
            p = predict(model, it['xn'], dev)
            p[~it['valid']] = np.nan
            oof[it['aid']] = p
        log['folds'][k] = {'loss_last500': float(np.mean(losses[-500:])), 'pos_weight': float(pos_weight)}
    (OUT / 'oof').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / 'oof' / f'UNET_{a.target}.npz', **oof)
    log['runtime_s'] = round(time.time() - t0, 1)
    (OUT / f'unet_{a.target}_log.json').write_text(json.dumps(log, indent=1))
    print('done', log['runtime_s'], flush=True)


if __name__ == '__main__':
    main()
