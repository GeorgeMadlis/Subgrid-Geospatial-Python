# MOSS-Lite on all AOIs, power-span length filter and Sentinel-1 along LAS objects

- Date: 2026-12-19. Requested by the user after the [MOSS-Lite probe](MOSS-Lite-Probe.md): extend the probe to all existing AOIs, filter detected LAS objects by a length derived from mapped power-support spacing, and examine Sentinel-1 along the detected objects.
- Research source: `Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/MOSS_Integration_Assessment.md` (research checkout HEAD `ceddf9f537a379e20632f00bdec320e24296009b`). Results note: `04_Problems_and_Cases/MOSS_LAS_All_AOIs.md` in the same vault.
- Python checkout HEAD `0c4e2273d4f6b4cd28c9a74a7592e0483cd19fce`. The new modules were uncommitted at the run: `subgrid/moss_las_data.py`, `subgrid/moss_las_run.py`, `subgrid/moss_las_eval.py`, `subgrid/moss_las_figures.py`, `tests/test_moss_las.py`.
- Every score is agreement with ETAK/OSM references, not field truth. The MOSS checkpoint is US-trained and unvalidated in Estonia.

## AOIs

`runs/moss-las/aois.json` (43 AOIs, EPSG:3301, 10 m grids from each AOI's `SCL.tif`):

| Split | AOIs | Size | Labels |
|---|---|---|---|
| dev | 29 (v3 development cohort; `dev_14` stays excluded) | 2.8 × 1.86 km | v4 LAS labels (`runs/linear-v4/labels`) |
| test_se | 10 (v3 south-east test) | 2.8 × 1.86 km | **new**: v4 rules, unchanged, on ETAK + OSM fetched 2026-12-19 (`runs/moss-las/labels`) |
| test_v5 | 4 (v5 frozen test; spent) | 10 × 10 km | v5 test labels (`runs/linear-v5/test_labels`) |

## Commands

On the MacBook (Python 3.11 `.venv`):

```sh
python -m subgrid.moss_las_data registry
python -m subgrid.moss_las_data labels-se
GDAL_HTTP_TIMEOUT=60 GDAL_HTTP_MAX_RETRY=5 GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR python -W ignore -m subgrid.moss_las_data s1
python -W ignore -m subgrid.moss_las_eval run --jobs 6
python -W ignore -m subgrid.moss_las_figures
python -m unittest tests.test_moss_las
```

On the Mac mini (MOSS environment of the probe, `~/moss-probe-20261219/repo/.venv`, Python 3.12.12, PyTorch 2.14.0, MPS; MOSS commit `213d967`; checkpoint SHA-256 `9554c8ab…1f34`), from `~/moss-las-20261219` after copying `moss_las_run.py` and `aois.json`:

```sh
moss_las_run.py acquire --registry aois.json --work work --aois <ids> --jobs 8     # four processes on disjoint AOI lists
moss_las_run.py infer --registry aois.json --work work --aois <all ids> --checkpoint .../MOSS-Lite_RoadDetection.ckpt --device mps
```

with the same GDAL timeout variables. Outputs were copied back with `rsync`; all 43 input stacks and 129 output rasters matched their recorded SHA-256. The mini working copy was then deleted; the MOSS environment remains.

## Run notes

- **Sentinel-2 input:** Planetary Computer `sentinel-2-l2a`, 2025, tile cloud < 40%; 37–199 items per AOI, all processing baseline 05.11; 1,000 DN subtracted. AOIs padded by 12 px and cut into 60 × 60 px tiles at a 42 px stride; each tile got its own 16 dates by the probe rule. 3,668 of 3,669 tiles met it; one tile in `test_v5_01` was filled (minimum clear fraction 0.893). Dates 2025-01-18 to 2025-12-26.
- **Inference:** batch 1 on MPS. Total forward time 809 s for 3,669 tiles. Batch 4 stalled because the mini was swapping heavily (about 34 GB of swap in use from other workloads), so that run was stopped. The central 42 × 42 px of each tile was kept. The 0.6 m mosaic is stored as uint8 (×254); 10 m maps are the cell maximum and the cell mean. Re-running dev_11 with the strip-wise writer reproduced the first output to within 0.0022.
- **Probe consistency:** over the probe's 600 m patch in dev_11, the new mosaic agrees with the probe raster at Pearson r = 0.95, with 99.5% of pixels on the same side of 0.5. The tile placement and date sets differ.
- **Sentinel-1:** Planetary Computer `sentinel-1-rtc`, 2025-06-01/2025-08-31, VV and VH, nearest-neighbour to a 5 m EPSG:3301 grid, temporal mean of linear gamma0. 51–89 scenes per AOI (2,704 in all; 23–47 ascending, 23–47 descending); 190 scene windows excluded for coverage < 95% or read errors (listed in each manifest).
- **Incidents:** (1) GDAL reads without a timeout hung; all jobs were restarted with `GDAL_HTTP_TIMEOUT`. (2) A restart briefly used `CPL_VSIL_CURL_ALLOWED_EXTENSIONS=.tif`, which rejects the RTC `.tiff` files. That run wrote nothing for the remaining AOIs, which were redone. (3) One helper acquisition process died on a truncated tile read; its AOIs were rerun. (4) The shared home connection limited throughput; wall time was about 3.5 h.
- **Checks:** with the new evaluation code, the v5 seed-mean LAS map reproduces the published development (C 0.539, K 0.767, F 0.633) and test (0.614 / 0.686 / 0.648) scores exactly.
- **Comb test calibration** (chosen after looking at development road objects; power objects not used). A block-permutation null gave 0–2% rejections at p < 0.05 on road objects, which is conservative. It was replaced by an irregular-comb null (gaps U[0.5P, 1.5P]), which gives 1–2% on roads (still conservative) and 1–6% on synthetic noise.

## Files (ignored `runs/moss-las/`)

`aois.json`; `moss/<aoi>/` (`s2_stack.npz`, `input_manifest.json`, `moss_fine_u8.tif`, `moss_p10_max.tif`, `moss_p10_mean.tif`, `inference.json`); `s1/<aoi>.npz` + manifest; `labels/` (south-east); `objects/<aoi>_objects_epsg3301.geojson`; `objects.json`; `results.json`; `towers.json`; `spans.json`; `figures/`; logs.

Results and interpretation: see the research note.
