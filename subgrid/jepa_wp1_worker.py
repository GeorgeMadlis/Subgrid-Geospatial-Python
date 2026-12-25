"""WP1 pilot worker: masked pixels, masked JEPA and dense JEPA on 2025 Sentinel-2 crops.

Standalone: NumPy and PyTorch only, so the file can be copied to another machine with a staged bundle.
Local staging and scoring live in subgrid/jepa_wp1.py; see tasks/JEPA-WP1.md.

  python -B jepa_wp1_worker.py run   --data data.npz --protocol protocol.json --out DIR [--seed N]
  python -B jepa_wp1_worker.py smoke --data data.npz --protocol protocol.json --out DIR   (3 updates per arm)

The bundle holds standardised reflectance and validity for training and inner-validation areas, and weak labels
for training areas only. Inner-validation labels and every outer-partition input stay on the staging machine.
Every number below is fixed before fitting.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

CFG = {
    'seed': 17, 'crop_cells': 64, 'token_cells': 2, 'grid_tokens': 32, 'bands': ['B02', 'B03', 'B04', 'B08'],
    'width': 128, 'heads': 4, 'enc_blocks': 4, 'pred_blocks': 2, 'pred_width': 128, 'mlp_ratio': 4,
    'momentum': 0.996, 'batch': 8, 'lr': 3e-4, 'weight_decay': 0.04, 'updates': 500,
    'schedule': 'constant learning rate, no warm-up, no clipping; fixed final checkpoint',
    'strip_tokens': [4, 12], 'square_tokens': [8, 8], 'p_strip': 0.5, 'halo_tokens': 1, 'dense_lambda': 0.5,
    'arms': ['pixel', 'jepa', 'dense'],
    'probe_features': 'context encoder, final block after its norm, on intact images; no predictor',
    'time_cap_s': 7200, 'timing_steps': 12, 'timing_skip': 2, 'arm_share_of_cap': 0.5,
    'diag_steps': [0, 250, 500], 'diag_crops_per_component': 4, 'diag_seed': 1017, 'reference_crops': 256,
    'reference_seed': 2017, 'projection_seed': 3017, 'projections': 8,
    'tolerances': {'leak_max_abs': 1e-5, 'min_median_channel_std': 1e-3, 'min_effective_rank': 4.0},
    'probe': {'l2': 1e-3, 'lbfgs_iters': 200, 'weights': 'class-balanced over positive and negative cells'},
    'contrast': {'orientations_deg': [0, 45, 90, 135], 'line_half_steps': 2,
                 'flank_offset_cells': {'axis': 3, 'diagonal': [2, 2]}},
}


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    return sha_bytes(Path(p).read_bytes())


# ---------- NumPy: grids, crops, masks, features ----------

def even(a):
    """Trim the last row or column so the grid divides into 2 x 2 cell tokens."""
    h, w = a.shape[-2:]
    return a[..., :h - h % 2, :w - w % 2]


def tokenise(x, t=2):
    """(C, H, W) -> (H/t * W/t, C*t*t), channel order (band, dy, dx)."""
    c, h, w = x.shape
    return x.reshape(c, h // t, t, w // t, t).transpose(1, 3, 0, 2, 4).reshape((h // t) * (w // t), c * t * t)


def untokenise(z, h, w, c, t=2):
    return z.reshape(h // t, w // t, c, t, t).transpose(2, 0, 3, 1, 4).reshape(c, h, w)


def crop_origins(valid, size=64):
    """Even, fully valid crop origins on the trimmed grid."""
    v = even(valid)
    h, w = v.shape
    out = [(r, c) for r in range(0, h - size + 1, 2) for c in range(0, w - size + 1, 2)
           if v[r:r + size, c:c + size].all()]
    return np.array(out, dtype=np.int64)


def dilate(m):
    p = np.pad(m, 1)
    out = np.zeros_like(m)
    for dr in (0, 1, 2):
        for dc in (0, 1, 2):
            out |= p[dr:dr + m.shape[0], dc:dc + m.shape[1]]
    return out


def make_mask(rng, g=32, strip=(4, 12), square=(8, 8), p_strip=0.5):
    """One target mask and its one-token halo on the token grid; location and orientation ignore labels."""
    yy, xx = np.mgrid[0:g, 0:g] + 0.5
    if rng.random() < p_strip:
        wid, length = strip
        th = rng.uniform(0, np.pi)
        c, s = np.cos(th), np.sin(th)
        ex = abs(c) * length / 2 + abs(s) * wid / 2
        ey = abs(s) * length / 2 + abs(c) * wid / 2
        cx, cy = rng.uniform(ex, g - ex), rng.uniform(ey, g - ey)
        u = (xx - cx) * c + (yy - cy) * s
        v = -(xx - cx) * s + (yy - cy) * c
        m = (np.abs(u) < length / 2) & (np.abs(v) < wid / 2)
        meta = {'kind': 'strip', 'theta_deg': float(np.degrees(th))}
    else:
        h, w = square
        r0, c0 = rng.integers(0, g - h + 1), rng.integers(0, g - w + 1)
        m = np.zeros((g, g), bool)
        m[r0:r0 + h, c0:c0 + w] = True
        meta = {'kind': 'square'}
    halo = dilate(m) & ~m
    return m.ravel(), halo.ravel(), meta


def crop_stream(rng_crop, rng_mask, area_ids, origins, n, cfg):
    """n (area, row, col, target, halo) samples: areas uniformly, then a valid crop, then a mask."""
    out = []
    for _ in range(n):
        aid = area_ids[rng_crop.integers(len(area_ids))]
        r, c = origins[aid][rng_crop.integers(len(origins[aid]))]
        t, h, meta = make_mask(rng_mask, cfg['grid_tokens'], cfg['strip_tokens'], cfg['square_tokens'], cfg['p_strip'])
        out.append((aid, int(r), int(c), t, h, meta))
    return out


def stream_digest(stream):
    h = hashlib.sha256()
    for aid, r, c, t, halo, _ in stream:
        h.update(f'{aid},{r},{c};'.encode())
        h.update(np.packbits(t).tobytes())
        h.update(np.packbits(halo).tobytes())
    return h.hexdigest()


def pad_index(sets):
    n = max(len(s) for s in sets)
    idx = np.zeros((len(sets), n), np.int64)
    keep = np.zeros((len(sets), n), bool)
    for i, s in enumerate(sets):
        idx[i, :len(s)] = s
        keep[i, :len(s)] = True
    return idx, keep


def split_tokens(samples):
    """Context = tokens outside target and halo; target = masked tokens."""
    ctx = [np.flatnonzero(~(t | h)) for _, _, _, t, h, _ in samples]
    tgt = [np.flatnonzero(t) for _, _, _, t, _, _ in samples]
    return pad_index(ctx), pad_index(tgt)


def tiles(h, w, size=64, stride=32):
    """Crop origins covering a trimmed grid, and for each token the tile whose centre is nearest."""
    rows = sorted(set(list(range(0, h - size + 1, stride)) + [h - size]))
    cols = sorted(set(list(range(0, w - size + 1, stride)) + [w - size]))
    t = size // 2

    def nearest(n, origins):
        centres = np.array([o // 2 + t // 2 for o in origins])
        return np.argmin(np.abs(np.arange(n)[:, None] - centres[None]), axis=1)

    return rows, cols, nearest(h // 2, rows), nearest(w // 2, cols)


def shift(x, dr, dc):
    """x[r + dr, c + dc] with edge replication."""
    p = max(abs(dr), abs(dc))
    xp = np.pad(x, ((0, 0), (p, p), (p, p)), mode='edge')
    return xp[:, p + dr:p + dr + x.shape[1], p + dc:p + dc + x.shape[2]]


def contrast_features(x, cfg=CFG):
    """Bands plus fixed oriented line contrasts: mean along a 5-cell line minus the mean of its two flanks."""
    k = cfg['contrast']['line_half_steps']
    a = cfg['contrast']['flank_offset_cells']['axis']
    d0, d1 = cfg['contrast']['flank_offset_cells']['diagonal']
    dirs = {0: ((0, 1), (a, 0)), 90: ((1, 0), (0, a)), 45: ((-1, 1), (d0, d1)), 135: ((1, 1), (d0, -d1))}
    out = [x]
    for deg in cfg['contrast']['orientations_deg']:
        (sr, sc), (pr, pc) = dirs[deg]

        def line(off_r, off_c):
            return np.mean([shift(x, off_r + j * sr, off_c + j * sc) for j in range(-k, k + 1)], axis=0)

        out.append(line(0, 0) - 0.5 * (line(pr, pc) + line(-pr, -pc)))
    return np.concatenate(out, 0).astype(np.float32)


# ---------- PyTorch ----------

def torch_parts():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def sincos(g, d):
        q = d // 4
        omega = 1.0 / 10000 ** (np.arange(q) / q)
        yy, xx = np.mgrid[0:g, 0:g]
        out = [f(p.ravel()[:, None] * omega[None]) for p in (yy, xx) for f in (np.sin, np.cos)]
        return torch.tensor(np.concatenate(out, 1), dtype=torch.float32)

    class Block(nn.Module):
        def __init__(self, d, h, r):
            super().__init__()
            self.h = h
            self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.mlp = nn.Sequential(nn.Linear(d, r * d), nn.GELU(), nn.Linear(r * d, d))

        def forward(self, x, keep):
            b, n, d = x.shape
            q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None, :])
            x = x + self.proj(a.transpose(1, 2).reshape(b, n, d))
            return x + self.mlp(self.n2(x))

    class Encoder(nn.Module):
        def __init__(self, cfg, n_in):
            super().__init__()
            d = cfg['width']
            self.embed = nn.Linear(n_in, d)
            self.blocks = nn.ModuleList(Block(d, cfg['heads'], cfg['mlp_ratio']) for _ in range(cfg['enc_blocks']))
            self.norm = nn.LayerNorm(d)
            self.register_buffer('pos', sincos(cfg['grid_tokens'], d))

        def forward(self, tok, idx, keep):
            x = self.embed(tok) + self.pos[idx]
            for blk in self.blocks:
                x = blk(x, keep)
            return self.norm(x)

    class Predictor(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            d = cfg['pred_width']
            self.inp = nn.Linear(cfg['width'], d)
            self.mask_token = nn.Parameter(torch.zeros(d))
            self.blocks = nn.ModuleList(Block(d, cfg['heads'], cfg['mlp_ratio']) for _ in range(cfg['pred_blocks']))
            self.norm = nn.LayerNorm(d)
            self.register_buffer('pos', sincos(cfg['grid_tokens'], d))

        def forward(self, ctx, ctx_idx, ctx_keep, tgt_idx, tgt_keep):
            z = torch.cat([self.inp(ctx) + self.pos[ctx_idx],
                           self.mask_token.expand(*tgt_idx.shape, -1) + self.pos[tgt_idx]], 1)
            keep = torch.cat([ctx_keep, tgt_keep], 1)
            for blk in self.blocks:
                z = blk(z, keep)
            z = self.norm(z)
            n = ctx.shape[1]
            return z[:, n:], z[:, :n]

    return torch, nn, F, Encoder, Predictor


class Pilot:
    def __init__(self, data, meta, cfg, out, updates=None):
        self.torch, self.nn, self.F, self.Encoder, self.Predictor = torch_parts()
        torch = self.torch
        self.cfg, self.meta, self.out = cfg, meta, out
        self.updates = cfg['updates'] if updates is None else updates
        self.dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        self.x = {a: even(data[f'x_{a}']) for a in meta['areas']}
        self.v = {a: even(data[f'v_{a}']) for a in meta['areas']}
        self.y = {a: even(data[f'y_{a}']) for a in meta['train']}
        self.origins = {a: crop_origins(data[f'v_{a}'], cfg['crop_cells']) for a in meta['areas']}
        self.n_in = len(cfg['bands']) * cfg['token_cells'] ** 2
        g = cfg['grid_tokens']
        self.all_idx = torch.arange(g * g, device=self.dev)[None]
        self.t0 = time.time()
        self.log = open(out / 'worker.log', 'a')

        # Training stream: shared by every arm.
        self.stream = crop_stream(np.random.default_rng(cfg['seed']), np.random.default_rng(cfg['seed'] + 1),
                                  meta['train'], self.origins, self.updates * cfg['batch'], cfg)
        # Diagnostic batch: inner-validation crops, a fixed number per component, fixed masks.
        rng = np.random.default_rng(cfg['diag_seed'])
        diag = []
        for comp in meta['inner_components']:
            diag += crop_stream(rng, rng, comp, self.origins, cfg['diag_crops_per_component'], cfg)
        self.diag = diag
        k = cfg['diag_crops_per_component']
        self.shuffle = [(i + k) % len(diag) for i in range(len(diag))]   # always a different component
        rng = np.random.default_rng(cfg['reference_seed'])
        self.reference = crop_stream(rng, rng, meta['train'], self.origins, cfg['reference_crops'], cfg)
        self.proj = np.random.default_rng(cfg['projection_seed']).standard_normal((cfg['width'], cfg['projections']))
        self.proj /= np.linalg.norm(self.proj, axis=0, keepdims=True)

    def say(self, *a):
        line = f'[{time.time() - self.t0:8.1f}s] ' + ' '.join(str(x) for x in a)
        print(line, flush=True)
        self.log.write(line + '\n')
        self.log.flush()

    def elapsed(self):
        return time.time() - self.t0

    def sync(self):
        if self.dev.type == 'mps':
            self.torch.mps.synchronize()

    # ----- tensors -----

    def tokens(self, samples, perturb=None):
        s = self.cfg['crop_cells']
        out = []
        for aid, r, c, t, h, _ in samples:
            z = tokenise(self.x[aid][:, r:r + s, c:c + s])
            if perturb is not None:
                hide = t | h
                z = z.copy()
                z[hide] = perturb.standard_normal((hide.sum(), z.shape[1]))
            out.append(z)
        return self.torch.tensor(np.stack(out), dtype=self.torch.float32, device=self.dev)

    def gather(self, tok, idx):
        b = self.torch.arange(tok.shape[0], device=self.dev)[:, None]
        return tok[b, idx]

    def index(self, samples):
        (ci, ck), (ti, tk) = split_tokens(samples)
        T = lambda a, dt: self.torch.tensor(a, dtype=dt, device=self.dev)
        return T(ci, self.torch.long), T(ck, self.torch.bool), T(ti, self.torch.long), T(tk, self.torch.bool)

    # ----- models -----

    def build(self, arm):
        torch = self.torch
        torch.manual_seed(self.cfg['seed'])
        enc = self.Encoder(self.cfg, self.n_in).to(self.dev)
        pred = self.Predictor(self.cfg).to(self.dev)
        out_dim = self.n_in if arm == 'pixel' else self.cfg['width']
        head = self.nn.Linear(self.cfg['pred_width'], out_dim).to(self.dev)
        teacher = None
        if arm != 'pixel':
            teacher = copy.deepcopy(enc)
            for p in teacher.parameters():
                p.requires_grad_(False)
        return enc, pred, head, teacher

    def full(self, model, tok):
        keep = self.torch.ones(tok.shape[:2], dtype=self.torch.bool, device=self.dev)
        return model(tok, self.all_idx.expand(tok.shape[0], -1), keep)

    def targets(self, arm, teacher, tok):
        if arm == 'pixel':
            return tok
        with self.torch.no_grad():
            t = self.full(teacher, tok)
            return self.F.layer_norm(t, (t.shape[-1],))

    @staticmethod
    def l1(pred, target, keep):
        w = keep[..., None].to(pred.dtype)
        return ((pred - target).abs() * w).sum() / (w.sum() * pred.shape[-1])

    def forward(self, arm, enc, pred, head, teacher, samples, tok=None, ctx_tok_source=None):
        ci, ck, ti, tk = self.index(samples)
        tok = self.tokens(samples) if tok is None else tok
        src = tok if ctx_tok_source is None else ctx_tok_source
        z = enc(self.gather(src, ci), ci, ck)
        pt, pc = pred(z, ci, ck, ti, tk)
        pt, pc = head(pt), head(pc)
        target = self.targets(arm, teacher, tok)
        loss_t = self.l1(pt, self.gather(target, ti), tk)
        loss = loss_t
        loss_c = None
        if arm == 'dense':
            loss_c = self.l1(pc, self.gather(target, ci), ck)
            loss = loss_t + self.cfg['dense_lambda'] * loss_c
        return loss, loss_t, loss_c, pt, z, target, (ci, ck, ti, tk)

    # ----- diagnostics -----

    def diagnostics(self, arm, enc, pred, head, teacher, step):
        torch = self.torch
        tol = self.cfg['tolerances']
        d = {'step': step}
        with torch.no_grad():
            tok = self.tokens(self.diag)
            feats = self.full(enc, tok).reshape(-1, self.cfg['width']).cpu().double().numpy()
            d['finite'] = bool(np.isfinite(feats).all())
            sd = feats.std(0)
            cov = np.cov(feats.T)
            ev = np.clip(np.linalg.eigvalsh(cov), 0, None)
            p = ev / ev.sum() if ev.sum() > 0 else np.ones_like(ev) / len(ev)
            d['median_channel_std'] = float(np.median(sd))
            d['min_channel_std'] = float(sd.min())
            d['effective_rank'] = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))
            d['projection_std'] = (feats @ self.proj).std(0).round(5).tolist()
            d['collapse'] = (not d['finite'] or d['median_channel_std'] < tol['min_median_channel_std']
                             or d['effective_rank'] < tol['min_effective_rank'])

            loss, loss_t, loss_c, pt, z, target, (ci, ck, ti, tk) = self.forward(arm, enc, pred, head, teacher,
                                                                                 self.diag, tok)
            tgt = self.gather(target, ti)
            d['error_model'] = float(loss_t)
            if loss_c is not None:
                d['error_visible'] = float(loss_c)

            # Controls: training-mean vector and per-position mean, both from fixed training reference crops.
            ref_t = []
            for i in range(0, len(self.reference), 32):
                ref_t.append(self.targets(arm, teacher, self.tokens(self.reference[i:i + 32])))
            ref_t = torch.cat(ref_t)
            mean_vec = ref_t.mean((0, 1))
            pos_mean = ref_t.mean(0)
            d['error_mean'] = float(self.l1(mean_vec.expand_as(tgt), tgt, tk))
            d['error_position'] = float(self.l1(pos_mean[ti], tgt, tk))

            # Context shuffled across components, same target positions and masks.
            other = tok[self.shuffle]
            _, sh_t, _, _, _, _, _ = self.forward(arm, enc, pred, head, teacher, self.diag, tok, ctx_tok_source=other)
            d['error_shuffled'] = float(sh_t)
            d['beats_controls'] = all(d['error_model'] < d[k] for k in ('error_mean', 'error_position',
                                                                        'error_shuffled'))

            # Leakage: replacing hidden pixels (target and halo) must not change context features or predictions.
            tok2 = self.tokens(self.diag, perturb=np.random.default_rng(step + 99))
            z2 = enc(self.gather(tok2, ci), ci, ck)
            pt2, _ = pred(z2, ci, ck, ti, tk)
            pt2 = head(pt2)
            ctx_same = bool(torch.equal(self.gather(tok, ci)[ck], self.gather(tok2, ci)[ck]))
            dz = float((z - z2).abs().masked_fill(~ck[..., None], 0).max())
            dp = float((pt - pt2).abs().masked_fill(~tk[..., None], 0).max())
            hidden_changed = float((tok - tok2).abs().max())
            d['leak'] = {'context_tokens_identical': ctx_same, 'max_abs_context_feature_change': dz,
                         'max_abs_prediction_change': dp, 'max_abs_hidden_pixel_change': hidden_changed,
                         'pass': ctx_same and dz <= tol['leak_max_abs'] and dp <= tol['leak_max_abs']
                         and hidden_changed > 0}
        return d

    # ----- training -----

    def train(self, arm, updates, record=True):
        torch = self.torch
        enc, pred, head, teacher = self.build(arm)
        params = list(enc.parameters()) + list(pred.parameters()) + list(head.parameters())
        opt = torch.optim.AdamW(params, lr=self.cfg['lr'], weight_decay=self.cfg['weight_decay'])
        b = self.cfg['batch']
        losses, diags, status, times = [], [], 'complete', []
        if record:
            diags.append(self.diagnostics(arm, enc, pred, head, teacher, 0))
        for step in range(updates):
            if record and self.elapsed() > self.cfg['time_cap_s']:
                status = f'stopped: time cap at update {step}'
                break
            self.sync()
            t = time.time()
            samples = self.stream[step * b:(step + 1) * b]
            loss, loss_t, loss_c, *_ = self.forward(arm, enc, pred, head, teacher, samples)
            if not torch.isfinite(loss):
                status = f'stopped: non-finite loss at update {step}'
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if teacher is not None:
                with torch.no_grad():
                    m = self.cfg['momentum']
                    for pt_, ps in zip(teacher.parameters(), enc.parameters()):
                        pt_.mul_(m).add_(ps.detach(), alpha=1 - m)
            self.sync()
            times.append(time.time() - t)
            losses.append([loss.item(), loss_t.item(), None if loss_c is None else loss_c.item()])
            if record and (step + 1) in self.cfg['diag_steps']:
                diags.append(self.diagnostics(arm, enc, pred, head, teacher, step + 1))
                self.say(arm, 'update', step + 1, 'loss', round(loss.item(), 4),
                         {k: diags[-1][k] for k in ('error_model', 'error_mean', 'error_position', 'error_shuffled',
                                                    'effective_rank', 'collapse', 'beats_controls')},
                         'leak', diags[-1]['leak']['pass'])
                if diags[-1]['collapse']:
                    status = f'stopped: near-constant or non-finite features at update {step + 1}'
                    break
        return enc, {'status': status, 'updates_done': len(losses), 'losses': losses, 'diagnostics': diags,
                     'step_seconds_median': float(np.median(times)) if times else None,
                     'step_seconds': [round(t, 5) for t in times],
                     'train_seconds': float(np.sum(times))}

    # ----- whole-area features and probes -----

    def area_features(self, enc, aid):
        torch = self.torch
        x = self.x[aid]
        h, w = x.shape[1:]
        s = self.cfg['crop_cells']
        rows, cols, ri, cj = tiles(h, w, s, s // 2)
        g = self.cfg['grid_tokens']
        out = np.zeros((h // 2, w // 2, self.cfg['width']), np.float32)
        with torch.no_grad():
            for a, r in enumerate(rows):
                batch = [tokenise(x[:, r:r + s, c:c + s]) for c in cols]
                tok = torch.tensor(np.stack(batch), dtype=torch.float32, device=self.dev)
                f = self.full(enc, tok).cpu().numpy().reshape(len(cols), g, g, -1)
                for b_, c in enumerate(cols):
                    R = np.flatnonzero(ri == a)
                    C = np.flatnonzero(cj == b_)
                    if len(R) and len(C):
                        out[np.ix_(R, C)] = f[b_][np.ix_(R - r // 2, C - c // 2)]
        return out.reshape(-1, self.cfg['width'])

    def contrast_tokens(self, aid):
        return tokenise(contrast_features(self.x[aid], self.cfg))

    def probe(self, name, feats):
        """Class-balanced logistic head per token, one logit per 10 m cell, fitted on training areas."""
        torch = self.torch
        X = np.concatenate([feats[a] for a in self.meta['train']])
        Y = np.concatenate([tokenise(self.y[a][None].astype(np.float32)) for a in self.meta['train']])
        mu, sd = X.mean(0), X.std(0) + 1e-6
        Xt = torch.tensor((X - mu) / sd, dtype=torch.float64)
        Yt = torch.tensor(Y, dtype=torch.float64)
        lab = (Yt == 0) | (Yt == 1)
        n_pos, n_neg = float((Yt == 1).sum()), float((Yt == 0).sum())
        wt = torch.where(Yt == 1, 0.5 / n_pos, 0.5 / n_neg) * lab
        W = torch.zeros(X.shape[1], Y.shape[1], dtype=torch.float64, requires_grad=True)
        bias = torch.zeros(Y.shape[1], dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([W, bias], max_iter=self.cfg['probe']['lbfgs_iters'], line_search_fn='strong_wolfe')
        target = Yt.clamp(0, 1)

        def closure():
            opt.zero_grad()
            loss = (self.F.binary_cross_entropy_with_logits(Xt @ W + bias, target, reduction='none') * wt).sum()
            loss = loss + self.cfg['probe']['l2'] * (W ** 2).sum()
            loss.backward()
            return loss

        start = opt.step(closure).item()
        with torch.no_grad():
            loss = ((self.F.binary_cross_entropy_with_logits(Xt @ W + bias, target, reduction='none') * wt).sum()
                    + self.cfg['probe']['l2'] * (W ** 2).sum()).item()
        probs = {}
        with torch.no_grad():
            for a in self.meta['inner']:
                z = torch.tensor((feats[a] - mu) / sd, dtype=torch.float64)
                p = torch.sigmoid(z @ W + bias).numpy().astype(np.float32)
                h, w = self.x[a].shape[1:]
                probs[a] = untokenise(p, h, w, 1)[0]
        state = opt.state[W]
        return probs, {'feature': name, 'dims': int(X.shape[1]), 'loss_start': start, 'loss': loss, 'train_positive_cells': int(n_pos),
                       'train_negative_cells': int(n_neg), 'lbfgs_func_evals': int(state.get('func_evals', -1)),
                       'lbfgs_n_iter': int(state.get('n_iter', -1))}


def run(args, smoke=False):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    protocol = json.loads(Path(args.protocol).read_text())
    if protocol['worker_sha256'] != sha_file(__file__):
        raise SystemExit('Worker source differs from the frozen protocol')
    if protocol['data_sha256'] != sha_file(args.data):
        raise SystemExit('Data bundle differs from the frozen protocol')
    if protocol['cfg'] != json.loads(json.dumps(CFG)):
        raise SystemExit('Configuration differs from the frozen protocol')
    cfg = CFG
    if args.seed is not None:
        if args.seed not in protocol.get('seeds', []):
            raise SystemExit('Seed not listed in the frozen protocol')
        cfg = dict(CFG, seed=args.seed)
    data = np.load(args.data)
    meta = protocol['bundle']
    pilot = Pilot(data, meta, cfg, out, updates=3 if smoke else None)
    torch = pilot.torch
    result = {'protocol_sha256': sha_file(args.protocol), 'smoke': smoke, 'seed': cfg['seed'], 'device': str(pilot.dev),
              'versions': {'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__,
                           'machine': platform.machine(), 'platform': platform.platform()},
              'stream_sha256': stream_digest(pilot.stream), 'diag_sha256': stream_digest(pilot.diag),
              'reference_sha256': stream_digest(pilot.reference),
              'mask_kinds': {k: sum(s[5]['kind'] == k for s in pilot.stream) for k in ('strip', 'square')},
              'target_tokens': [int(np.percentile([s[3].sum() for s in pilot.stream], q)) for q in (0, 50, 100)],
              'arms': {}, 'probes': {}}
    pilot.say('device', pilot.dev, result['versions'], 'stream', result['stream_sha256'][:12])

    # Timing first: complete JEPA training steps with the teacher, discarded afterwards.
    _, timing = pilot.train('jepa', cfg['timing_steps'] if not smoke else 3, record=False)
    step_s = float(np.median(timing['step_seconds'][cfg['timing_skip']:] or timing['step_seconds']))
    budget = cfg['arm_share_of_cap'] * cfg['time_cap_s']
    arms = [a for k, a in enumerate(cfg['arms']) if (k + 1) * cfg['updates'] * step_s <= budget]
    if len(arms) < 2:
        arms = []
    result['timing'] = {'jepa_step_seconds_median': step_s, 'projected_arm_seconds': cfg['updates'] * step_s,
                        'arm_budget_seconds': budget, 'arms_run': arms,
                        'deferred': [a for a in cfg['arms'] if a not in arms]}
    pilot.say('timing', result['timing'])

    feats = {}
    rand_enc, *_ = pilot.build('pixel')
    rand_enc.eval()
    feats['random'] = {a: pilot.area_features(rand_enc, a) for a in meta['areas']}
    feats['raw_contrast'] = {a: pilot.contrast_tokens(a) for a in meta['areas']}
    del rand_enc

    for arm in arms:
        enc, rec = pilot.train(arm, pilot.updates)
        result['arms'][arm] = rec
        pilot.say(arm, rec['status'], 'updates', rec['updates_done'], 'seconds', round(rec['train_seconds'], 1))
        torch.save(enc.state_dict(), out / f'encoder_{arm}.pt')
        if rec['status'] == 'complete':
            enc.eval()
            feats[arm] = {a: pilot.area_features(enc, a) for a in meta['areas']}
        del enc

    probs = {}
    for name, f in feats.items():
        p, info = pilot.probe(name, f)
        result['probes'][name] = info
        for a, v in p.items():
            probs[f'{name}/{a}'] = v
        pilot.say('probe', name, {k: info[k] for k in ('dims', 'loss', 'lbfgs_n_iter')})
    np.savez_compressed(out / 'inner_val_probs.npz', **probs)
    result['inner_val_probs_sha256'] = sha_file(out / 'inner_val_probs.npz')
    result['elapsed_seconds'] = pilot.elapsed()
    result['incomplete'] = pilot.elapsed() > cfg['time_cap_s'] or not arms
    (out / 'result.json').write_text(json.dumps(result, indent=1))
    pilot.say('done', round(pilot.elapsed(), 1), 's')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['run', 'smoke'])
    ap.add_argument('--data', required=True)
    ap.add_argument('--protocol', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=None)
    args = ap.parse_args()
    try:
        run(args, smoke=args.cmd == 'smoke')
    except SystemExit:
        raise
    except BaseException as e:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / 'status.txt').write_text(f'failed: {type(e).__name__}: {e}\n')
        raise
    (Path(args.out) / 'status.txt').write_text('complete\n')


if __name__ == '__main__':
    sys.exit(main())
