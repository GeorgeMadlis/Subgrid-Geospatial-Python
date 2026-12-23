# MOSS on the Mac mini

2026-12-20 · Prepared at Python commit c42688b38aabb68b7cc573236d38c9e1b1683c9e plus the new benchmark script. Verified Sequoia 15.8.4 build 24H326 via SSH. The earlier single 3.62 s observation cannot establish steady-state performance.

Use the fixed 2025 dev_11 patch from [the probe](MOSS-Lite-Probe.md). The NPZ hash fixes the 16 dates, bands and 600 m footprint. No new AOI selection. This measures single-tile inference and return to CPU, excluding model loading, preprocessing, file transfer and stitching.

From the Python repository on the MacBook Pro, after confirming the mini has finished updating and is idle, run in Bash

```bash
set -e
version=15.8.4
ssh macmini 'sw_vers; uptime'
mkdir -p runs/moss-os
out=$(mktemp -d "runs/moss-os/$version.XXXXXX")
cp subgrid/moss_benchmark.py "$out/benchmark.py"
for i in 1 2 3; do
  ssh -4 -o HostName=192.168.1.197 -o HostKeyAlias=macmini.local -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=6 macmini "cd ~/moss-probe-20261219/repo && PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -B - $version" < "$out/benchmark.py" > "$out/$i.tmp" 2> "$out/$i.log"
  python3 -m json.tool "$out/$i.tmp" >/dev/null
  mv "$out/$i.tmp" "$out/$i.json"
done
```

Keep all reports on the MacBook. Check for swap growth and competing workloads. Record each process's first invocation separately, discard two warm-ups and compare 20 synchronised GPU samples per process. Report the median of process medians and the range of p90s. Check CPU disagreement at 0.5, maximum absolute error and mean absolute error across all samples. These assess numerical consistency, not road detection accuracy.

Only after a separate major-version trial is authorised, repeat on the same mini with version=27.3 and identical script and controls. Compare speedup as baseline median divided by trial median. Treat overlapping session ranges as inconclusive. Investigate any increase in numerical errors, tail latency or swap before recommending migration. Retest a representative multi-tile job before extrapolating throughput.

## Sequoia baseline on 20 December 2026

Ran the loop above via IPv4 following the update. The MacBook holds the script snapshot, logs and JSON in `runs/moss-os/15.8.4.Xfjh2T/`. All three environments matched with PyTorch 2.14.0, MPS fallback disabled and no swap at session boundaries. Startup load was still declining.

| Session | First call (ms) | Warm median (ms) | Warm p90 (ms) |
|---|---:|---:|---:|
| 1 | 1909.99 | 125.75 | 125.83 |
| 2 | 228.74 | 125.91 | 126.09 |
| 3 | 231.48 | 125.86 | 125.98 |

Median of medians 125.86 ms. All 60 measured GPU outputs had the same SHA-256. Against CPU the worst session mean absolute probability difference was 0.00006686, maximum 0.30836 and threshold disagreement 46 pixels per million. Check the largest differences spatially before relying on pixel-level equivalence. No macOS 27.3 measurement yet.

## macOS 27.3 comparison on 20 December 2026

Verified build 26C62 over SSH. Repeated the loop with version=27.3 using the saved Sequoia script. Reports are on the MacBook in `runs/moss-os/27.3.WXmS7v/`. All recorded controls matched. No swap was in use at session ends.

| Session | First call (ms) | Warm median (ms) | Warm p90 (ms) |
|---|---:|---:|---:|
| 1 | 2197.22 | 127.57 | 127.83 |
| 2 | 238.91 | 127.27 | 127.42 |
| 3 | 235.53 | 127.35 | 127.55 |

Median of medians rose 1.19% to 127.35 ms. The session ranges were separate, although background loads differed. MPS worked with the existing environment. All 60 measured outputs shared one hash, different from Sequoia. Mean absolute error against CPU was 0.00006685, maximum 0.30836 and threshold disagreement 46 pixels per million. These summaries cannot establish pixel-level equivalence across versions. Retain the OS build with each run and compare saved probability maps on multiple tiles before combining results.
