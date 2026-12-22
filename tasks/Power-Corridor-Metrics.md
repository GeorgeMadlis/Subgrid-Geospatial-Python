# Power corridor comparison on the cached v5 areas

## Scope agreed on 21 December 2026

Follow the [power corridor plan](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/Power_Corridor_Metrics_Plan.md) at research revision `15d8eb216d069f85c02971b6414caf96029643cb`. Python base `da6ad811953819c8cd65a547323144c785569e38` plus the uncommitted analysis files. The [v5 run](Corridor-Detection-ML.md), [MOSS inputs](MOSS-LAS-All-AOIs.md) and [tower placement run](Tower-Placement.md) define the cached inputs. Keep the four examined v5 areas for descriptive comparisons. No tuning, pass criterion, holdout acquisition or independent validation.

- Reproduce the original 29-area Stage B fit and saved outputs at 0.5. Add just the median road probability sampled every 5 m from the MOSS 10 m maximum raster to the 72 original features. Pool both v5 power classes, show completeness by voltage and omit each area in turn. Use unchanged 40 m and 25 m length tolerances. Count each matched reference sample once per method. Count all valid detection samples in correctness.
- Follow missed reference samples through the LAS ridge, P_v4 and power U-Net branches. Keep route coverage separate. Replay the saved LAS fragments, linked paths and top tenth ranked by MOSS. Check each consecutive span at its two ends and midpoint within 40 m of the same path. Preserve the high-voltage cohort and report shorter runs and other voltages separately.
- The additional radar comparison uses only cached June–August 2025 Sentinel-1 RTC VV on the same supplied routes. Compare the pooled mean and temporal 90th percentile. Retain the previous profile, peak, 20 m matching and road-control rules. Choose each threshold on the ten development routes at no more than one unmatched call per km. Save both thresholds before scoring the eight transfer routes and 14 road controls. No reset with transfer labels.
- Follow the [two-machine guide](../../Second-Brain-Subgrid-Geospatial/00_Methodology/MacBook_Pro_and_Mac_mini.md). Keep data, code, matching, plots and results on the MacBook Pro. Benchmark the profile calculation including SSH on synthetic arrays. Use the faster machine for the bounded batch with no labels or coordinates sent. Leave the audit key sealed.

## Run and provenance

The [results and route figure](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/Power_Corridor_Cached_Comparison.md) are in the research vault. Outputs below are relative to the MacBook Pro's ignored `runs/power-corridor-20261221/`. The original v5 test, tower placement files, raw data, labels and audit kit were read-only inputs. No new imagery, PyTorch inference or pixel-model training.

- **AOIs.** `runs/moss-las/aois.json` SHA-256 `20942bc1090b09593088d075d283bde29c884dae454223c5a2ad7296123fd9fd`. The Pärnu rectangle ends at 536642.07 m easting as in the [original decision](Parnu-Corridor.md). The initial quadrilateral and proposed extension to 536763.36 m remain separate. Use the 29 development grids excluding dev_14 and four 10 × 10 km v5 areas. The ten south-east areas have no v5 maps. One supplies a radar route. All projected coordinates use EPSG:3301.
- **Corridors.** Reuse the three-seed U-Net means, P_v4, 10 m cached layers and ETAK/OSM map snapshots from the [v5 run](Corridor-Detection-ML.md). The tracked [frozen protocol](linear-v5-protocol.json) matches the saved copy. Test scene IDs and acquisition times are in `length/losses.json` from `runs/linear-v5/test_aois/<area>/manifest.json`. WorldCover is ESA 2021 v200. Keep the v5 validity mask. For all 33 MOSS maximum rasters, check the inference digest, CRS, transform, shape and coverage. The [MOSS record](MOSS-LAS-All-AOIs.md) identifies 2025 Sentinel-2 L2A inputs, tile selection and checkpoint. The US-trained road model lacks independent Estonian validation.
- **Radar.** Reuse the 12 relevant `runs/moss-las/s1/<area>.npz` archives and verify hashes against both their manifests and the [placement inputs](Tower-Placement.md). The paired `*_manifest.json` files record Microsoft Planetary Computer item IDs, dates and orbits. Both summaries use linear gamma0 pooled over passes from 1 June to 31 August 2025, resampled to 5 m. No claim of finer sensor resolution.
- **Environment.** MacBook Pro, x86_64, Python 3.11.8, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, scikit-image 0.26.0, Shapely 2.2.0 and Rasterio 1.3.10. Unrelated MOSS probe, OS benchmark and task-template changes predated this run and were left alone. Arrow printed sandbox warnings on optional CPU probes.
- **Work division.** The [worker](../subgrid/power_profile_worker.py) computes the 41-point running median. Three paired trials on 64 synthetic profiles of 1,000 values returned identical medians on both machines. Median elapsed time including process start and transfers was 0.306 s locally and 0.694 s over SSH to the arm64 mini (macOS 27.3, Python 3.12.12). The mini's swap-out count stayed at 1,579,159. The MacBook ran all 64 real profiles locally in one batch, 63,626 samples and 0.350 s for the worker. Only the worker and synthetic arrays went to the mini. No remote project files. See `benchmark.json`, `jobs.json` and `radar/worker.json`.

### Commands

From the Python checkout, use a new output directory for each replay. The recorded directory is shown below. The benchmark used the same `benchmark(path)` function via Python before the CLI was added. Its only remote action is a low-priority in-memory synthetic job over the configured SSH alias. The scoring command defaults to local and uses the recorded faster host.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/subgrid-mpl
out=runs/power-corridor-20261221
mkdir "$out"
.venv/bin/python -u -m subgrid.power_metrics --out "$out/comparison" > "$out/comparison.log" 2>&1
.venv/bin/python -m subgrid.power_radar benchmark --root "$out"
.venv/bin/python -u -m subgrid.power_radar score --root "$out" --host local > "$out/radar.log" 2>&1
.venv/bin/python -u -m subgrid.power_spans --out "$out/paths" > "$out/paths.log" 2>&1
.venv/bin/python -u -m subgrid.power_span_trace --root "$out" > "$out/trace.log" 2>&1
.venv/bin/python -u -m subgrid.power_losses --comparison "$out/comparison" --out "$out/length" > "$out/length.log" 2>&1
.venv/bin/python -m subgrid.power_figure --root "$out" > "$out/figure.log" 2>&1
.venv/bin/python -m unittest discover -s tests -v > "$out/tests.log" 2>&1
```

## Fixed-candidate comparison

The [classifier replay](../subgrid/power_metrics.py) keeps class weights, training order, seed 0, candidate union, split and threshold fixed. Add the median of the MOSS maximum cells sampled from 2.5 m every 5 m to the end of each line. Include short segments. Only development labels enter fitting. The four reused areas enter scoring only. `comparison/metrics.json` retains all counts and omissions. Each projected GeoJSON records candidate geometry, map class, road score and both power scores.

| Pooled quantity | v5 | With MOSS |
|---|---:|---:|
| Reference samples reached / 37,416 | 8,207 | 8,143 |
| ≥110 kV reached / 13,473 | 5,577 | 5,633 |
| Other or unknown reached / 23,943 | 2,630 | 2,510 |
| Valid detection samples assigned to power | 3,873 / 19,323 | 3,851 / 19,534 |
| Unmatched km per km² of raster | 0.38625 | 0.392075 |
| F at 0.5 | 0.20946 | 0.20688 |

Reference gains and losses were 388 and 332 at high voltage, 144 and 264 otherwise. Of the 10 m detection samples, 15,748 remained, 3,575 dropped out and 3,786 appeared. Road matches rose from 2,271 to 2,431. Omitting areas 01, 02, 03 or 04 in turn gave ΔF of −0.0079, −0.0015, +0.0040 and −0.0050. No recalibration or further feature trials.

### Losses by context

The [trace](../subgrid/power_losses.py) keeps repeated source linework. Each reference sample is either a hit or a miss with a power-labelled candidate, only other or unlabelled candidates, or none. Among misses prefer the highest-scoring power-labelled candidate if available, then the highest score of any candidate. The same all-touched 10 m raster and 40/25 m class tolerances determine proximity. Road angles compare the local reference tangent with individual mapped road segments modulo 180°. Parallel means within 20°, transverse at least 60°. These descriptive bins do not change scoring. Rows from different groupings can overlap.

| Reference group | Hit | Miss, power nearby | Miss, only other nearby | No candidate |
|---|---:|---:|---:|---:|
| 01 · 10 Sep 2025 | 1,194 | 1,621 | 1,447 | 2,705 |
| 02 · 4 Aug 2025 | 3,152 | 3,426 | 1,668 | 2,283 |
| 03 · 4 Jun 2025 | 2,176 | 4,997 | 1,704 | 3,148 |
| 04 · 14 Jun 2025 | 1,685 | 2,505 | 1,259 | 2,446 |
| ≥110 kV | 5,577 | 4,824 | 605 | 2,467 |
| Other or unknown | 2,630 | 7,725 | 5,473 | 8,115 |
| Tree cover | 1,350 | 2,798 | 1,477 | 2,143 |
| Cropland | 737 | 2,823 | 2,085 | 4,765 |
| Other cover | 6,120 | 6,928 | 2,516 | 3,674 |
| Parallel road ≤25 m | 695 | 1,087 | 2,795 | 387 |
| Parallel road >25 to 100 m | 1,611 | 2,947 | 1,421 | 2,705 |
| No parallel road within 100 m | 5,901 | 8,515 | 1,862 | 7,490 |
| Transverse road within 25 m | 418 | 669 | 1,160 | 207 |

The strongest power-labelled candidate was aligned within 20° at 7,203 of 12,549 relevant misses and transverse at 1,780. The corresponding counts for the 6,078 other misses were 2,663 and 1,652. Reference samples without a candidate were more common on cropland (45.8%) than tree cover (27.6%). Each area has one main scene date, so imagery date and area effects cannot be separated here.

**Trace of the 10,582 final misses without a candidate.** Counts show how many of these samples had nearby coverage after each step. Branches overlap. Gap joining and simplification may gain coverage as well as lose it.

| Stage | LAS | P_v4 | Power U-Net | Any branch |
|---|---:|---:|---:|---:|
| Valid pixel above 0.4 | 3,150 | 5,135 | 947 | 6,154 |
| Hysteresis 0.4 / 0.6 | 2,827 | 4,003 | 863 | 5,285 |
| Centreline | 382 | 1,560 | 254 | 1,987 |
| Traced branch | 234 | 1,407 | 256 | 1,733 |
| Joined | 237 | 1,422 | 256 | 1,749 |
| Length ≥20 m | 168 | 1,106 | 256 | 1,401 |
| Width ≤150 m | 86 | 527 | 164 | 675 |
| Simplified | 15 | 454 | 164 | 563 |
| log₁₀ NFA < 8 | 0 | 345 | 164 | 441 |
| After removing overlaps | 0 | 0 | 0 | 0 |

NFA is the estimated number of false alarms. `length/losses.json` records gains and losses. The four CSVs retain sample positions and branch flags. Among high-voltage misses without a candidate, the width filter lost coverage at 0, 10, 514 and 61 samples in areas 01–04 respectively. In area 03 the P_v4 branch alone lost 530 of these samples. Other branches still covered some. The stricter LAS route search does not use this power branch.

## Span and radar checks

The [span replay](../subgrid/power_spans.py) checked all 17 long v5 and development routes against the earlier results. The [loss trace](../subgrid/power_span_trace.py) also checks whether different pieces could reach the three positions, before requiring a single path. `paths/spans.csv` retains bridge and rank flags. `paths/span_trace.csv` adds per-span outcomes for all 685 eligible v5 spans. The extra voltage group uses the same OSM endpoint and finite VV validity rules, with other and unknown voltages kept apart from the high-voltage controls. No claims about absent or untagged supports.

| Split and group | Runs | Spans | Fragment | Linked / without bridges | Shortlist / without bridges |
|---|---:|---:|---:|---:|---:|
| Development ≥110 kV, ≥10 spans | 10 | 112 | 19 | 22 / 19 | 12 / 9 |
| Development ≥110 kV, 1–9 | 35 | 171 | 31 | 32 / 32 | 19 / 19 |
| v5 ≥110 kV, ≥10 | 7 | 213 | 29 | 32 / 32 | 21 / 21 |
| v5 other or unknown, ≥10 | 17 | 419 | 109 | 112 / 111 | 40 / 39 |
| v5 other or unknown, 1–9 | 11 | 53 | 19 | 19 / 19 | 2 / 2 |

No span covered by an individual fragment was lost at linking. Among the 213 high-voltage spans, 27 of 30 with cropland at the midpoint and 8 of 18 with tree cover lacked an extracted line at a required position. Seven of the 66 spans crossing a mapped road had disconnected pieces, compared with ten of the 147 without such crossings. Small, dependent groups and possible map omissions limit interpretation.

The [radar check](../subgrid/power_radar.py) uses the original 20 m simplification, 100 m end trims, 5 m spacing, cross-track maximum within 10 m and excess above a running median. Clip log weights to ±2, exponentiate, normalise to mean one and separate peaks by at least 75 m. Choose thresholds without splitting ties. `radar/thresholds.json` records the development cutoffs before transfer matching. Both methods made 25 unmatched calls over 25.79 development km. On development, mean VV matched 20 of 102 supports and the percentile matched 17.

| Transfer group | Supports | Mean hits / unmatched | 90th percentile hits / unmatched |
|---|---:|---:|---:|
| South-east 02 | 13 | 1 / 8 | 0 / 8 |
| v5 01 | 24 | 6 / 5 | 4 / 8 |
| v5 02 | 41 | 5 / 27 | 3 / 25 |
| v5 03 | 101 | 26 / 22 | 21 / 26 |
| v5 04 | 38 | 2 / 13 | 4 / 15 |
| Pooled, 67.02 km | 217 | 40 / 75 | 32 / 82 |

At the original thresholds, omitting v5 03 left 14 versus 11 hits and 53 versus 56 unmatched calls. The separate 59.855 km of roads produced 167 versus 145 calls. The roads can cross real lines. These are counts of calls, with no reference supports assigned to the controls.

## Verification

The initial comparison and diagnostic scripts and results are preserved under `initial/`. A repeat using streamed development layers reproduced all four candidate GeoJSONs byte for byte, the same scores, pooled and area-omission counts and loss tables. The second classifier comparison took 161.77 s and the length trace 52.37 s. The mean VV profiles matched the previous run. A separate local check reconstructed the one-to-one ground matches of all 2,857 peaks and reconciled every reference sample. All 69 unit tests passed.

From the Python checkout, verify this retained run with the following commands. The inventory and independent verification scripts are local to the run. The inventory covers 302 cached inputs, checked after the run. The original source manifests supply the earlier acquisition digests.

```bash
out=runs/power-corridor-20261221
.venv/bin/python "$out/verify.py"
shasum -a 256 -c "$out/inputs.sha256"
shasum -a 256 -c "$out/final.sha256"
```

The [route figure](../subgrid/power_figure.py) uses only the ordered high-voltage spans. No blind labels were supplied or inferred. The four examined areas cannot establish regional transfer. No additional feature trials, new region or minimum improvement were selected.
