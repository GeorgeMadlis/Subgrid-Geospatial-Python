"""Standalone inference worker for the frozen v5 U-Nets (torch + numpy only; no project files needed).

Runs in a temporary directory on the Mac mini or locally:

    python power_unet_worker.py <job_dir>

<job_dir> holds ``inputs.npz`` (``x__<aid>`` float32 (13, H, W) raw layers in linear_v4_unet.LAYERS order,
``valid__<aid>`` bool), ``models/<tag>.pt`` + ``models/<tag>_norm.npz`` and ``job.json``
(``{"tags": [...], "aids": [...], "device": "mps"}``). Writes ``out/<tag>.npz`` with one map per AOI and
``out/status.json``. The architecture, normalisation and rot90 averaging copy linear_v4_unet / linear_v5_unet.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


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


def prep(x, mu, sd):
    return np.nan_to_num((x - mu) / sd, nan=0.0).astype('float32')


def predict(model, xn, dev):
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


def main(job):
    job = Path(job)
    spec = json.loads((job / 'job.json').read_text())
    dev = torch.device(spec.get('device', 'cpu'))
    data = np.load(job / 'inputs.npz')
    out = job / 'out'
    out.mkdir(exist_ok=True)
    status = {'device': str(dev), 'torch': torch.__version__, 'numpy': np.__version__, 'tags': {}}
    t0 = time.time()
    for tag in spec['tags']:
        state = torch.load(job / 'models' / f'{tag}.pt', map_location='cpu')
        nh = state['out.weight'].shape[0]
        model = UNet(state['e1.0.weight'].shape[1])
        model.out = nn.Conv2d(model.out.in_channels, nh, 1)
        model.load_state_dict(state)
        model.to(dev).eval()
        nz = np.load(job / 'models' / f'{tag}_norm.npz')
        res = {}
        for aid in spec['aids']:
            p = predict(model, prep(data[f'x__{aid}'], nz['mu'], nz['sd']), dev)[0]
            p[~data[f'valid__{aid}']] = np.nan
            res[aid] = p
        np.savez_compressed(out / f'{tag}.npz', **res)
        status['tags'][tag] = round(time.time() - t0, 1)
        print(tag, 'done', status['tags'][tag], 's', flush=True)
    status['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'status.json').write_text(json.dumps(status))


if __name__ == '__main__':
    main(sys.argv[1])
