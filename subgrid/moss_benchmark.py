"""Stream to the mini's MOSS checkout. Emit one JSON report on stdout."""
import contextlib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def snapshot():
    return dict(load=os.getloadavg(), swap=command("sysctl", "-n", "vm.swapusage"))


def benchmark(expected):
    version = command("sw_vers", "-productVersion")
    if version != expected or expected not in ("15.8.4", "27.3"):
        raise RuntimeError(f"Expected {expected}, found {version}")
    import numpy as np
    import torch
    from super_resolved_prediction.datamodules.geosr import GEOSR_S2_MEAN, GEOSR_S2_STD
    from super_resolved_prediction.models.moss.moss_lite import MOSSLiteLitModule

    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("Require MPS without CPU fallback")
    patch = Path("../input/s2_patch.npz")
    checkpoint = Path("checkpoints/MOSS-Lite_RoadDetection.ckpt")
    controls = dict(chip=command("sysctl", "-n", "machdep.cpu.brand_string"),
                    python=platform.python_version(), torch=torch.__version__,
                    packages=sorted(f"{d.name}=={d.version}" for d in importlib.metadata.distributions()),
                    commit=command("git", "rev-parse", "HEAD"),
                    patch=hashlib.sha256(patch.read_bytes()).hexdigest(),
                    checkpoint=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    if (controls["patch"] != "a89de31486504365c0bc248eec5e0be7d746581c27b99427a54d6d641bb611a1"
            or controls["checkpoint"] != "9554c8abe4c6fd8078c08218bb97b5feb38f31070052505cc8fce1899d381f34"
            or controls["commit"] != "213d967006c306c2c8a8d898f259c7d4d77e9c1d"
            or command("git", "status", "--porcelain", "--untracked-files=no")):
        raise RuntimeError("Probe provenance mismatch")
    with np.load(patch, allow_pickle=False) as data:
        frames = data["dn"].astype("float32")
        days = [datetime.fromisoformat(t.replace("Z", "+00:00")).timetuple().tm_yday
                for t in data["dates"]]
    mean, std = [np.asarray(v["road_detection"], dtype="float32")[None, :, None, None]
                 for v in (GEOSR_S2_MEAN, GEOSR_S2_STD)]
    x = torch.from_numpy((frames - mean) / std)[None]
    temporal = torch.tensor([days], dtype=torch.float32)
    model = MOSSLiteLitModule.load_from_checkpoint(
        str(checkpoint), map_location="cpu", weights_only=False, strict=True,
        compile=False, fid_metric=False).eval()

    @torch.inference_mode()
    def predict(batch, dates):
        logits = model(batch, target_size=(1000, 1000), temporal_embedding=dates)
        return torch.sigmoid(logits).cpu().numpy().squeeze()

    reference = predict(x, temporal)
    model.to("mps")
    x, temporal = x.to("mps"), temporal.to("mps")
    before = snapshot()
    samples = []
    for _ in range(23):
        torch.mps.synchronize()
        start = time.perf_counter()
        result = predict(x, temporal)
        torch.mps.synchronize()
        elapsed = time.perf_counter() - start
        if result.shape != (1000, 1000) or not np.isfinite(result).all():
            raise ValueError("Invalid prediction")
        error = np.abs(reference - result)
        samples.append(dict(seconds=elapsed, mae=float(error.mean()), maximum=float(error.max()),
                            disagreement=float(((reference >= .5) != (result >= .5)).mean()),
                            sha256=hashlib.sha256(result.tobytes()).hexdigest()))
    times = [s["seconds"] for s in samples[3:]]
    return dict(os=version, build=command("sw_vers", "-buildVersion"), controls=controls,
                utc=datetime.now(timezone.utc).isoformat(), before=before, after=snapshot(),
                first=samples[0], warmup=samples[1:3], measured=samples[3:],
                median=float(np.median(times)), p90=float(np.percentile(times, 90)))


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        report = benchmark(sys.argv[1])
    print(json.dumps(report, indent=2, allow_nan=False))
