# Variable spacing and Sentinel-1 support placement

## Plan before scoring, 19 December 2026

Follow [the linked-corridor task](Linked-Corridor-Towers.md) and [the research note](https://github.com/GeorgeMadlis/Second-Brain-Subgrid-Geospatial/blob/318767695710ccdf5355d3df6a3b40cda5c1a798/04_Problems_and_Cases/Linked_Corridor_Tower_Test.md). Research HEAD `318767695710ccdf5355d3df6a3b40cda5c1a798`, Python HEAD `c42688b38aabb68b7cc573236d38c9e1b1683c9e` with new work uncommitted. Same 43 EPSG:3301 areas, same split and cached mean RTC grids. No change to the Pärnu rectangle. The 19 mapped routes and all test areas have been examined before. Results here are exploratory.

- **Population.** Reuse the 19 contiguous ≥110 kV way–area controls of ≥10 valid spans. Reserve south-east and v5 routes for transfer. Exclude from development any sharing a way, circuit reference, named line or support ID with them. Use development gaps only to fit an empirical span distribution on 5 m bins, 100–500 m with 20 m smoothing. Keep short development runs available for spacing estimation. Keep complete routes together.
- **Position test.** Simplify the supplied route at 20 m to remove most support vertices. Ignore the first and last 100 m and never predict from the reference count, individual anchors or the grid phase. Test interior supports against predictions within 20 m on the ground, one to one. Compare a random-phase spacing-only prediction, radar alone and radar with variable spacing, plus a fixed-spacing comparison. Take a development threshold per method at at most one unmatched call per km. Also report descriptive recall at the same false-alarm budget on transfer. Evaluate the linked v5 road controls separately.
- **Radar.** Sample the previous VV excess profile. Treat a 1 dB excess as one unit of log evidence, clipped at ±2 and normalised to mean weight one. Integrate alternative sequences using forward and backward renewal probabilities. Suppress competing peaks within 75 m. Primary comparison uses the pooled VV stack. Compare ascending and descending separately, testing shifts from −30 to +30 m in 5 m steps across each route, positive towards the east-facing side. Use development support-minus-midpoint means to choose one shift per pass, then keep it fixed. These shifts are empirical alignment checks.
- **Corridors.** Use the three-span linker on all available v5 LAS fragments. Compare ranking by length with ranking by length times one minus median MOSS maximum road probability. Use the same top tenth of paths per area for the review budget. Track consecutive mapped spans and bridge lengths. Keep the orthophoto audit blind.
- **Execution.** Keep raw data, labels, code, predictions and logs on the MacBook Pro. Benchmark the same small, single-process sequence computation on each machine including SSH. Send only numerical profiles to the mini if useful and check outputs locally. Use no other remote workload.

## Evaluation, 19–20 December 2026

**Decision for review.** Keep pooled VV alone as the baseline for locating supports on a supplied route. Adding the development span distribution gave one fewer match and eight more unmatched calls. Use the MOSS score to prioritise path inspection. Even the full set of v5 paths covered only 32 of 213 eligible mapped spans in the four large areas. See the [research case and route plot](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/Tower_Placement.md).

### Inputs and execution

The two HEADs above were unchanged. The new modules and task are uncommitted. The [input record](MOSS-LAS-All-AOIs.md) and [linked run](Linked-Corridor-Towers.md) identify the cached products, reference snapshots and link rules. The 43-area registry `runs/moss-las/aois.json` has SHA-256 `20942bc1090b09593088d075d283bde29c884dae454223c5a2ad7296123fd9fd`. It retains the [adopted Pärnu rectangle](Parnu-Corridor.md) ending at easting 536642.07 m. The original quadrilateral and the proposed extension to 536763.36 m are separate alternatives.

No new imagery or training. The Sentinel-1 RTC means use linear gamma0 from June–August 2025 on a 5 m EPSG:3301 grid. The 10 m MOSS maximum maps use 2025 Sentinel-2 L2A. Product IDs, dates and orbits are in `runs/moss-las/s1/<area>_manifest.json` and `runs/moss-las/moss/<area>/input_manifest.json`. The cached OSM power ways provide the routes and support references. ETAK and OSM provide the path classes. The orthophoto audit stayed blind.

These commands reproduce the 19 December workflow. They reuse output names. Preserve a run before repeating it.

```sh
export MPLCONFIGDIR=/private/tmp/subgrid-mpl MPLBACKEND=Agg
out=runs/tower-placement
mkdir -p "$out"
.venv/bin/python -m subgrid.tower_worker benchmark
.venv/bin/python -m subgrid.tower_profiles > "$out/profiles.log" 2>&1
.venv/bin/python -m subgrid.tower_worker mini
.venv/bin/python -m subgrid.tower_placement > "$out/placement.log" 2>&1
.venv/bin/python -m subgrid.corridor_review > "$out/review.log" 2>&1
```

On 19 December the three synthetic CPU trials in `timings.json` had medians of 0.651 s locally and 0.629 s on the mini including SSH. The real job took 1.445 s on the mini and 1.649 s for the first local check. Only the standard-library worker and anonymous weights and gap probabilities went over SSH. Positions and labels stayed on the MacBook. For a local run replace `mini` with `local`. See the [workload guide](../../Second-Brain-Subgrid-Geospatial/00_Methodology/MacBook_Pro_and_Mac_mini.md).

On 20 December the MacBook replayed preparation, placement and ranking in `check-20261220/`. The final commands below used the saved mini scores. Python 3.11.8, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, Shapely 2.2.0 and Matplotlib 3.9.1. No further remote jobs. The checksum command applies to the retained run, including the local replay checks.

```sh
out=runs/tower-placement
export MPLCONFIGDIR=/private/tmp/subgrid-mpl MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m subgrid.tower_placement > "$out/placement.log" 2>&1
.venv/bin/python -m unittest discover -s tests -v > "$out/tests.log" 2>&1
.venv/bin/python -m subgrid.corridor_review > "$out/review.log" 2>&1
.venv/bin/python -m subgrid.tower_report > "$out/report.log" 2>&1
shasum -a 256 -c "$out/final.sha256"
```

### Positions on supplied high-voltage routes

Of the 19 controls, `dev_01` way `34935443` shared identifiers with a transfer route. The overlap filter also removed shorter runs from the gap fit. This left 279 distinct development node pairs of 100–500 m, a rounded median of 270 m, and ten development routes in seven areas (102 eligible supports, 25.79 km). Transfer comprised one south-east route (13 supports, 2.65 km) and seven v5 routes (204 supports, 64.37 km). The 14 separate v5 road controls covered 59.855 km after trimming.

At 5 m steps take the maximum within 10 m across the route in dB above a 200 m running median. Use the clipped, normalised evidence in the plan for both searches. The variable model integrates over counts and first positions with a stationary waiting-time prior. The spacing-only baseline draws stationary sequences and random scores 256 times with NumPy seed `20261219`. Its counts are averages. For the fixed period, weight each possible phase by the product of the radar weights on its grid. Score peaks in descending order against the nearest unused reference within 20 m, breaking ties by index.

Each threshold includes as many development calls as possible within one unmatched call per km without splitting a tie. The first transfer columns keep that threshold. The last column resets it **using transfer labels** to meet the same budget there. This is a descriptive comparison only. H / U denotes matched / unmatched calls.

| Search | Dev H / U | Transfer H / U | Recall | U/km | Road calls/km | Reset H / U |
|---|---:|---:|---:|---:|---:|---:|
| Spacing only | 4.79 / 25.79 | 10.15 / 67.88 | 4.68% | 1.013 | 1.169 | 9.98 / 67.02 |
| VV + fixed 270 m | 7 / 21 | 44 / 234 | 20.28% | 3.491 | 3.108 | 11 / 65 |
| VV alone | 20 / 25 | 40 / 75 | 18.43% | 1.119 | 2.790 | 37 / 67 |
| VV + variable spacing | 19 / 25 | 39 / 83 | 17.97% | 1.238 | 3.158 | 33 / 67 |

Both pooled searches matched 35 of the same supports. Five matched only with VV alone and four only with variable spacing. On removing `test_v5_03` and resetting the budget on the remainder, recall changed from 17.05% to 9.48% for VV alone and from 15.21% to 11.21% with variable spacing. The ordering is sensitive to geography. The score files retain all five omissions. Road calls have no assigned target labels. The controls may cross real power lines.

### Orbit check

Choose each shift by the highest development mean of route means, using the same valid spans across all offsets (111 development and 227 transfer). Positive is along the normal with an eastward component. Compare 10 m disc maxima at mapped endpoints with the midpoint. For placement, shift the sampling strip and keep the predicted coordinates on the route. Counts below use each variant’s own development threshold.

| Pass | Shift | Transfer contrast before → after (dB) | Routes improved | Radar H / U before → after | With variable spacing H / U before → after |
|---|---:|---:|---:|---:|---:|
| Ascending | −20 m | +0.300 → +0.387 | 3/8 | 33 / 69 → 33 / 72 | 31 / 62 → 36 / 87 |
| Descending | +10 m | +0.569 → +0.498 | 4/8 | 32 / 82 → 32 / 74 | 28 / 77 → 24 / 69 |

Neither shift increased radar-only matches. These offsets do not establish a physical correction for tower height.

### Corridor review

Use all v5 linear structure paths after the 866 m gap rule, including short ones. No v5 layer exists for the ten south-east areas. Rank within each area, rounding the top tenth up. Compare length with length × (1 − median MOSS road score sampled every 5 m). The previous 40% class rule supplies weak references. Power includes both voltage groups. Average precision (AP) and ROC AUC use all paths in the split.

| Split and rank | Shortlist / total | Power (of which ≥110 kV) | Road | km (bridges) | AP / AUC | Spans covered |
|---|---:|---:|---:|---:|---:|---:|
| Dev, length | 81 / 676 | 18 (7) | 49 | 117.86 (3.80) | .134 / .613 | 10 / 112 |
| Dev, MOSS | 81 / 676 | 29 (15) | 24 | 79.91 (3.41) | .286 / .770 | 12 / 112 |
| v5, length | 141 / 1,389 | 8 (5) | 104 | 291.25 (11.63) | .060 / .541 | 13 / 213 |
| v5, MOSS | 141 / 1,389 | 17 (10) | 57 | 198.39 (11.17) | .094 / .666 | 21 / 213 |

A mapped span counts once if both ends and the midpoint lie within 40 m of the same path. Individual fragments covered 19 development and 29 v5 spans. All linked paths covered 22 and 32. The longest consecutive runs on one path were five and four spans respectively. **Post hoc bridge check.** Keeping the groups and rankings and measuring distances only to the original pieces left 19 and 32 spans. The two v5 shortlists still covered 13 and 21. All eight extra spans came from `test_v5_04`.

### Verification and retained files

- The MacBook reproduced `inputs.json`, `job.json`, the preliminary metrics and peaks from the saved mini scores, `review.json` and all 33 area exports byte for byte before the changes below. The local worker differed from the mini by at most 1.25 × 10⁻¹⁶ over 152,665 values in 160 profiles. Both sets of scores yielded the same group counts and recall when leaving out each transfer area in turn.
- **Correction after replay.** Round-off in the fixed-period recurrence split mathematically identical scores at the development threshold. Computing each phase once changed fixed-period development hits from nine to seven. Its transfer counts and both primary searches were unchanged. `preliminary-20261219/` retains the initial scoring and review code, plan, logs and outputs. The bridge check adds fields to `review.json` and leaves the original counts and exports unchanged.
- Verified cached OSM, labels, objects and RTC hashes for all 43 areas against the linked run and 33 MOSS maximum rasters against inference records. All 2,453 v5 fragments occurred once across 2,065 paths. Lengths, bridge limits, ranks and quotas reconciled. Rechecked the order, minimum separation and one-to-one ground matches of all 15,822 saved peaks. **56 tests passed.** The sandbox restricted the optional priority change and Arrow CPU probes. Processing completed.
- The ignored `runs/tower-placement/` directory retains `inputs.json`, `job.json`, `scores.json`, `metrics.json`, `ranked_peaks.json`, `review.json`, EPSG:3301 GeoJSON under `review/`, `route_comparison.json` and `route_comparison.png`. Local checks and input digests are in `check-20261220/`. The 56-entry `final.sha256` covers code, tests, results and checks. Its SHA-256 is `6ede933795f1cd27ae8f76230fb7c3ad3396f37ee2ce77ef68d80090af721a16`.

| Final file | SHA-256 |
|---|---|
| `metrics.json` | `be7df2d295a4bb7c51aba75fc3f1671feec3fb3db740b693f6d91ad55bb430bb` |
| `ranked_peaks.json` | `1011bceb0c74ca83187ebc949470573f600912916161dbf7d795f2c422c3c5bf` |
| `review.json` | `55c052276dad038e505f66e022278e3cfaa37baae243baf51b0bb6c7da1a7b18` |
| `route_comparison.json` | `d7df2b2d3e40332ef5a2ba8257b7df7b1dcdbf19eb8f076b0da5b220e40859e4` |
