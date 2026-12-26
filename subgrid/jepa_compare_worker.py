"""Route comparison worker: encoder features for every area, and the supervised control (C2) encoders.

Standalone apart from jepa_wp1_worker.py, which must sit in the same directory. NumPy and PyTorch only.
Local staging, the P_v4-recipe fits and the scores live in subgrid/jepa_compare.py; see tasks/JEPA-Compare.md.

  python -B jepa_compare_worker.py run   --data data.npz --protocol protocol.json --encoders DIR --out DIR
  python -B jepa_compare_worker.py smoke --data data.npz --protocol protocol.json --encoders DIR --out DIR

The bundle holds standardised 2025 reflectance and validity for all 29 areas, and WP0 weak high-voltage labels for
the 16 training areas only. --encoders holds seed_<s>/encoder_{dense,pixel}.pt from the WP1 five-seed rerun.

For each seed, the worker writes token-grid features (rows, cols, 128) for:
  dense    A1: the saved dense JEPA encoder
  pixel    C1: the saved masked-pixel encoder
  random   D1: the random encoder, rebuilt exactly as in WP1
  sup      C2: training areas from the encoder trained without their grouped fold; inner and outer areas from the
           encoder trained on all training areas
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jepa_wp1_worker as wp1  # noqa: E402

SUP = {
    'loss': 'class-balanced logistic loss on WP0 weak high-voltage labels; label 1 positive, 0 negative, -1 and -2 '
            'excluded; cell weights 0.5/P and 0.5/N from the counts over the encoder\'s own training areas; '
            'batch loss = sum(w * bce) / sum(w) over labelled cells',
    'head': 'linear, 128 -> 4 logits per token (one per 10 m cell, order dy, dx), created after the encoder',
    'input': 'intact 64 x 64 cell crops; no masking',
    'stream': 'wp1.crop_stream with rng(seed) and rng(seed + 1) over the encoder\'s own training areas; masks drawn '
              'and ignored',
    'same_as_wp1': ['architecture', 'initialisation (torch.manual_seed(seed), encoder built first)', 'batch',
                    'AdamW lr and weight decay', 'updates', 'constant schedule', 'tiling for features'],
    'record': 'loss trace; final finite check and effective rank on the WP1 diagnostic batch; no stopping rule '
              'other than a non-finite loss',
    'arms': ['dense', 'pixel', 'random', 'sup'],
}


def sha_file(p):
    return wp1.sha_file(p)


class Worker(wp1.Pilot):
    def supervised(self, areas, updates):
        torch, F = self.torch, self.F
        enc, *_ = self.build('pixel')
        head = self.nn.Linear(self.cfg['width'], self.cfg['token_cells'] ** 2).to(self.dev)
        lab = np.concatenate([self.y[a][self.v[a]].ravel() for a in areas])
        n_pos, n_neg = int((lab == 1).sum()), int((lab == 0).sum())
        w_pos, w_neg = 0.5 / n_pos, 0.5 / n_neg
        b = self.cfg['batch']
        stream = wp1.crop_stream(np.random.default_rng(self.cfg['seed']), np.random.default_rng(self.cfg['seed'] + 1),
                                 sorted(areas), self.origins, updates * b, self.cfg)
        opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=self.cfg['lr'],
                                weight_decay=self.cfg['weight_decay'])
        s = self.cfg['crop_cells']
        losses, status, t0 = [], 'complete', time.time()
        for step in range(updates):
            batch = stream[step * b:(step + 1) * b]
            tok = self.tokens(batch)
            y = np.stack([wp1.tokenise(self.y[a][None, r:r + s, c:c + s].astype(np.float32))
                          for a, r, c, *_ in batch])
            y = torch.tensor(y, dtype=torch.float32, device=self.dev)
            w = torch.where(y == 1, w_pos, 0.0) + torch.where(y == 0, w_neg, 0.0)
            logit = head(self.full(enc, tok))
            if float(w.sum()) == 0:
                losses.append(None)
                continue
            loss = (F.binary_cross_entropy_with_logits(logit, y.clamp(0, 1), reduction='none') * w).sum() / w.sum()
            if not torch.isfinite(loss):
                status = f'stopped: non-finite loss at update {step}'
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        self.sync()
        enc.eval()
        with torch.no_grad():
            feats = self.full(enc, self.tokens(self.diag)).reshape(-1, self.cfg['width']).cpu().double().numpy()
        ev = np.clip(np.linalg.eigvalsh(np.cov(feats.T)), 0, None)
        p = ev / ev.sum()
        rec = {'status': status, 'areas': sorted(areas), 'updates_done': len(losses), 'positive_cells': n_pos,
               'negative_cells': n_neg, 'stream_sha256': wp1.stream_digest(stream),
               'loss_first_10': [x for x in losses[:10]], 'loss_last_10': [x for x in losses[-10:]],
               'empty_batches': sum(x is None for x in losses), 'seconds': time.time() - t0,
               'finite': bool(np.isfinite(feats).all()),
               'effective_rank': float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())),
               'median_channel_std': float(np.median(feats.std(0)))}
        return enc, head, rec

    def grid(self, enc, aid):
        h, w = self.x[aid].shape[1:]
        return self.area_features(enc, aid).reshape(h // 2, w // 2, -1).astype(np.float32)


def run(args, smoke=False):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    protocol = json.loads(Path(args.protocol).read_text())
    here = Path(__file__).resolve()
    if protocol['worker']['compare_sha256'] != sha_file(here):
        raise SystemExit('Worker source differs from the frozen protocol')
    if protocol['worker']['wp1_sha256'] != sha_file(here.parent / 'jepa_wp1_worker.py'):
        raise SystemExit('WP1 worker source differs from the frozen protocol')
    if protocol['data_sha256'] != sha_file(args.data):
        raise SystemExit('Data bundle differs from the frozen protocol')
    if protocol['wp1_cfg'] != json.loads(json.dumps(wp1.CFG)) or protocol['sup'] != json.loads(json.dumps(SUP)):
        raise SystemExit('Configuration differs from the frozen protocol')
    enc_dir = Path(args.encoders)
    for key, h in protocol['encoders_sha256'].items():
        if sha_file(enc_dir / key) != h:
            raise SystemExit(f'Encoder differs from the frozen protocol: {key}')
    data = np.load(args.data)
    meta = protocol['bundle']
    fold = protocol['c2_folds']
    seeds = protocol['seeds'][:1] if smoke else protocol['seeds']
    updates = 3 if smoke else wp1.CFG['updates']
    result = {'protocol_sha256': sha_file(args.protocol), 'smoke': smoke, 'seeds': {}, 'files_sha256': {}}
    t_all = time.time()
    for seed in seeds:
        cfg = dict(wp1.CFG, seed=seed)
        w = Worker(data, meta, cfg, out)
        torch = w.torch
        result['versions'] = {'python': platform.python_version(), 'torch': torch.__version__,
                              'numpy': np.__version__, 'machine': platform.machine(), 'device': str(w.dev)}
        rec = {}
        feats = {}
        rand, *_ = w.build('pixel')
        rand.eval()
        feats['random'] = {a: w.grid(rand, a) for a in meta['areas']}
        for arm in ('dense', 'pixel'):
            enc = w.Encoder(cfg, w.n_in).to(w.dev)
            enc.load_state_dict(torch.load(enc_dir / f'seed_{seed}' / f'encoder_{arm}.pt', map_location=w.dev))
            enc.eval()
            feats[arm] = {a: w.grid(enc, a) for a in meta['areas']}
        feats['sup'] = {}
        rec['sup'] = {}
        for k in sorted(set(fold.values())):
            enc, head, r = w.supervised([a for a in meta['train'] if fold[a] != k], updates)
            rec['sup'][f'without_fold_{k}'] = r
            w.say('seed', seed, 'sup without fold', k, r['status'], 'rank', round(r['effective_rank'], 2),
                  'loss', r['loss_last_10'][-1:], round(r['seconds'], 1), 's')
            for a in meta['train']:
                if fold[a] == k:
                    feats['sup'][a] = w.grid(enc, a)
            torch.save(enc.state_dict(), out / f'encoder_sup_s{seed}_without_fold_{k}.pt')
        enc, head, r = w.supervised(meta['train'], updates)
        rec['sup']['all_training'] = r
        w.say('seed', seed, 'sup all training', r['status'], 'rank', round(r['effective_rank'], 2),
              'loss', r['loss_last_10'][-1:], round(r['seconds'], 1), 's')
        for a in meta['areas']:
            if a not in meta['train']:
                feats['sup'][a] = w.grid(enc, a)
        torch.save(enc.state_dict(), out / f'encoder_sup_s{seed}_all_training.pt')
        for arm, f in feats.items():
            name = f'features_{arm}_s{seed}.npz'
            np.savez(out / name, **f)
            result['files_sha256'][name] = sha_file(out / name)
        result['seeds'][str(seed)] = rec
        w.say('seed', seed, 'done', round(time.time() - t_all, 1), 's')
        w.log.close()
        del w, feats
    result['elapsed_seconds'] = time.time() - t_all
    (out / 'result.json').write_text(json.dumps(result, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['run', 'smoke'])
    for k in ('data', 'protocol', 'encoders', 'out'):
        ap.add_argument(f'--{k}', required=True)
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
