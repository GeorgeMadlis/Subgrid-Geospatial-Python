"""Run the released MOSS RoadDetection checkpoint on a prepared dev patch."""
import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
import torch
from affine import Affine
from super_resolved_prediction.datamodules.geosr import GEOSR_S2_MEAN, GEOSR_S2_STD
from super_resolved_prediction.models.moss.moss_lite import MOSSLiteLitModule


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=('mps', 'cpu'), default='mps')
    args = p.parse_args()
    meta = json.loads((args.input / 'input_manifest.json').read_text())
    path = args.input / 's2_patch.npz'
    if sha(path) != meta['sha256']:
        raise ValueError('Input checksum mismatch')
    with np.load(path, allow_pickle=False) as data:
        frames, dates = data['dn'].astype('float32'), data['dates']
        if frames.shape != (16, 10, 60, 60) or list(data['bands']) != list(meta['bands']):
            raise ValueError('Unexpected input shape or band order')
        days = [datetime.fromisoformat(x.replace('Z', '+00:00')).timetuple().tm_yday for x in dates]
    mean = np.asarray(GEOSR_S2_MEAN['road_detection'], dtype='float32')[None, :, None, None]
    std = np.asarray(GEOSR_S2_STD['road_detection'], dtype='float32')[None, :, None, None]
    x = torch.from_numpy((frames - mean) / std)[None].to(args.device)
    temporal = torch.tensor([days], dtype=torch.float32, device=args.device)
    model = MOSSLiteLitModule.load_from_checkpoint(str(args.checkpoint), map_location='cpu',
                                                  weights_only=False, strict=True,
                                                  compile=False, fid_metric=False)
    model.eval().to(args.device)
    start = time.perf_counter()
    with torch.inference_mode():
        logits = model(x, target_size=(1000, 1000), temporal_embedding=temporal)
        probs = torch.sigmoid(logits).cpu().numpy().squeeze()
    elapsed = time.perf_counter() - start
    if probs.shape != (1000, 1000) or not np.isfinite(probs).all():
        raise ValueError('Invalid prediction')
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / 'road_probability.tif'
    grid = Affine(*meta['transform']) * Affine.scale(0.06, 0.06)
    with rasterio.open(output, 'w', driver='GTiff', height=1000, width=1000, count=1,
                       dtype='float32', crs=meta['crs'], transform=grid, compress='deflate') as dst:
        dst.write(probs.astype('float32'), 1)
        dst.set_band_description(1, 'MOSS-Lite road probability (unvalidated)')
    summary = {'device': args.device, 'torch': torch.__version__, 'elapsed_seconds': elapsed,
               'input_sha256': meta['sha256'], 'checkpoint_sha256': sha(args.checkpoint),
               'output_sha256': sha(output), 'probability_min': float(probs.min()),
               'probability_max': float(probs.max()), 'probability_mean': float(probs.mean()),
               'fraction_at_least_0_5': float((probs >= 0.5).mean()),
               'interpretation': 'Exploratory US-trained road probability; not verified geometry.'}
    (args.out / 'inference.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
