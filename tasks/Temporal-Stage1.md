# Stage 1: within-season Sentinel-2 series for the 29 development areas

## Scope, 26 December 2026

[Stage 1 of the temporal design](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/Temporal_JEPA_Cloud_Series_Design.md#stage-1-acquisition-within-the-29-development-areas), research revision `4381adf`. Python branch `temporal-stage1` from `858acaf`. The user asked Claude to follow Codex's recommendations, as revised: scene classification (SCL) first, coverage before imagery, then bands and a registration check. No model was fitted. No span, label, prediction or score was read. Stage 2 fitting needs a frozen protocol approved by the user.

- **Module:** [temporal_stage1.py](../subgrid/temporal_stage1.py), SHA-256 `f3191e6e…` at the bands and registration runs. **Tests:** [test_temporal_stage1.py](../tests/test_temporal_stage1.py), seven synthetic cases.
- **Areas and grid.** The 29 WP0 development areas (manifest `e71acba2…`), each on its own 10 m EPSG:3301 grid of 186 × 281 cells from `runs/moss-las/aois.json`.
- **Provider and access.** Microsoft Planetary Computer STAC, collection `sentinel-2-l2a`, anonymous SAS tokens. Copernicus Sentinel data 2025.
- **Search.** Every item intersecting each area, 1 May–31 August 2025, **no tile cloud filter**. Reprocessed duplicates (same platform, sensing time and tile) keep the latest generation time.

## Rules, fixed in code before each run

| Step | Rule |
|---|---|
| SCL | Nearest-neighbour reprojection of the 20 m SCL onto the area grid, source no-data 0 |
| One observation per day | Per cell, the first of that UTC day's granules in (sensing time, tile) order with SCL 4–7; otherwise the first with data; otherwise no data. Two relative orbits can image an area on the same day |
| Classes kept apart | No data 0, defective 1, dark 2, cloud shadow 3, valid 4–7 (7 also counted separately), cloud or cirrus 8–10, snow 11, failed read |
| Partly cloudy day | No cell without data, some valid ground, more than 10% of cells in SCL 8–10. The day of the archived reference acquisition is excluded |
| Four-day rule | Median valid days per cell ≥ 4 in every training and inner-validation area, for the full series and the partly cloudy subset separately. Outer areas are reported, not gated |
| Bands | B02, B03, B04, B08 of every granule that supplies a valid cell to a primary-window day. On the native 10 m tile grid, DN is set to no-data where the 20 m SCL (repeated 2 × 2) is outside 4–7, then bilinear reprojection. A cell is valid only if SCL is 4–7 and all four DN > 0. Reflectance (DN − 1000)/10000 for baseline ≥ 04.00, recorded per item |
| Registration | Training areas only. Each day's B08 against the per-cell median of the other days. Phase correlation, 0.1-cell precision on days ≥ 90% valid; whole cells with masks on days 20–90% valid. Descriptive: no day rejected |

## Runs

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -B -m unittest discover -s tests -p test_temporal_stage1.py -v
.venv/bin/python -B -u -m subgrid.temporal_stage1 masks --out runs/temporal-stage1-20261226/masks
.venv/bin/python -B -m subgrid.temporal_stage1 report --run runs/temporal-stage1-20261226/masks
.venv/bin/python -B -u -m subgrid.temporal_stage1 bands --run runs/temporal-stage1-20261226/masks --out runs/temporal-stage1-20261226/bands
.venv/bin/python -B -m subgrid.temporal_stage1 register --run runs/temporal-stage1-20261226/masks --bands runs/temporal-stage1-20261226/bands
```

MacBook Pro, Python 3.11.8, NumPy 2.4.6, Rasterio 1.3.10 (GDAL 3.8.4), scikit-image 0.26.0.

**Changes after the masks run.** `report` first failed: `dev_09` has 284 granules, more than the 8-bit source index could hold. The index became 16-bit. The `bands` and `register` commands were then added, and a bounds-order error in `bands` was fixed before its run. Acquisition rules and saved SCL windows were unchanged, so the masks manifest records an earlier source hash.

### Masks

3,115 granule windows after removing 42 reprocessed duplicates (3,157 found). No read failed. One window has no data. All 15 reference acquisitions inside the window reproduce the archived `SCL.tif` exactly.

| Partition | Areas | Days with data | Median valid days per cell | Partly cloudy days | Their median valid days per cell | Days ≥ 99% valid |
|---|---:|---|---|---|---|---|
| Train | 16 | 59–61 | 15–24 | 12–23 | 4–9 | 5–14 |
| Inner validation | 8 | 61–84 | 17–31 | 15–29 | 6–12 | 6–13 |
| Outer (descriptive) | 5 | 59–61 | 14–29 | 9–24 | 3–8 | 5–18 |

Ranges are across areas. Every area had a day with 100% SCL 4–7 in the window. No snow was classified. Averaged over area-days, 62–68% of cells per month were cloud or cirrus and 29–34% valid.

**Four-day rule.**

| Window | Full series | Partly cloudy subset |
|---|---|---|
| Primary, 1 May–31 August | Met (lowest area median 15) | Met (lowest 4, in `dev_21` and `dev_24`) |
| June sensitivity | **Not met**: `dev_27` median 3 | **Not met**: 24 of 24 gated areas below 4 |

Excluding SCL 7 changes the lowest primary medians to 14 and 4. `report.json` lists every area and day.

### Bands

1,455 granules across the 29 areas supply at least one valid cell to a primary-window day. Every band read succeeded. On the two reference acquisitions checked before the run, the reads matched the archived `s2.tif` exactly: all `dev_01` cells and all but those beside four masked cells in `dev_21`.

**Validity with bands.** Requiring DN > 0 in all four bands left every area's median unchanged: training 15–24 valid days per cell, partly cloudy subset 4–9; inner validation 17–31 and 6–12. The four-day rule outcome is the same as with SCL alone.

### Registration

Training areas only. Shifts are in 10 m cells.

| Days | Count | Result |
|---|---:|---|
| ≥ 90% valid, 0.1-cell precision | 188 | Median 0.10, 95th percentile 0.22, maximum 0.41 cells. None above 0.5 in any area |
| 20–90% valid, whole cells with masks | 204 | 142 exactly 0, one of 1 cell, 61 of 40–180 cells |
| < 20% valid | 567 | Not estimated |

**Observation.** On near-clear days the series is registered to about 1 m (0.1 cell) and within 4 m everywhere. **Interpretation.** The masked estimates are bimodal. Shifts of 40–180 cells are implausible for Sentinel-2 and look like the correlation locking onto cloud structure. They are unreliable, and registration on partly cloudy days is **not established** by this check. Days with exactly zero cannot be told apart from estimator failure either. A rule for those days belongs in the stage 2 protocol: for example, a local estimate within clear windows, or acceptance by relative orbit and tile on the evidence of clear days.

## Outputs

`runs/temporal-stage1-20261226/` (local, not in Git):

| File | SHA-256 prefix | Contents |
|---|---|---|
| `masks/manifest.json` | `640182a2` | Rules, every item (ID, time, orbit, tile, baseline, generation time, scene cloud, SCL path, window hash) and per-area file hashes. Source `3c06c521…` at `858acaf` plus the uncommitted module |
| `masks/scl_<area>.npz` | in manifest | Granule SCL windows on the area grid (29 files, 6.7 MB in all) |
| `masks/report.json` | `bbdac43d` | Day composites' class shares, windows, partly cloudy days and the four-day rule |
| `bands/bands.json` | `ea21b7fa` | Granules read and per-area file hashes. Source `f3191e6e…` |
| `bands/bands_<area>.npz` | in `bands.json` | DN (uint16) for B02, B03, B04 and B08, and granule index (29 files, 237 MB in all) |
| `bands/register.json` | `cad439e5` | Validity with bands for every area; per-day shifts for training areas |

## Interpretation and limits

- **Observation.** Cloud left few cells unobserved in summer 2025. Every area had several essentially clear days. **Interpretation.** In these areas, filling cloud gaps (H1) has little room to add detections. Noise reduction (H2) and seasonal change (H3) are the more plausible routes to a gain. The [separate occlusion test](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/Temporal_JEPA_Cloud_Series_Design.md#separate-test-of-occlusion-and-exposure-h1) still works as a stress test, because it withholds the clear scenes.
- **Observation.** June alone fails the rule, and the partly cloudy subset fails in every gated area. Under the design's rule, the June sensitivity is infeasible as specified.
- **Observation.** Near-clear days are registered to within half a cell. Partly cloudy days could not be checked with this estimator.
- SCL accuracy was not checked against imagery. Thin cloud, haze and shadow may remain among valid cells.
- Counts are per cell of the area rectangle, not only cells on eligible spans.
