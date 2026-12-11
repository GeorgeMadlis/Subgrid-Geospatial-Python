# Corridor (Stage A) detection with ML: Pärnu → Estonia

## v5 linear structures and frozen test — 11 December 2026

Requested by the user on 2026-12-11: carry out the v4 "suggested next steps". Research records: [v5 development](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/Linear_Structures_v5_Development.md) · [v5 frozen test](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/Linear_Structures_v5_Frozen_Test.md). Decision rules: `tasks/linear-v5-decision-rules.md` (written before the variant results); frozen protocol: `tasks/linear-v5-protocol.json` (commit 1338d83, before any test output).

```bash
PY=.venv/bin/python; T=<torch env python>
$PY -m subgrid.linear_v5_data edges                 # ETAK land-cover edges -> runs/linear-v5/edges/
$PY -m subgrid.linear_v5_data select-test           # -> runs/linear-v5/cohort-test.json (4 x 10 km AOIs)
$PY -m subgrid.linear_v5_data acquire-test          # S2/WorldCover/OSM (v3) + ETAK/OSM linear + land cover
$PY -m subgrid.linear_v5_data labels-test
$PY -m subgrid.linear_v5_data edges --include-test
$T subgrid/linear_v5_unet.py --heads LP [--strip] [--edge-weight 5] --seed 0   # variants (runs/linear-v5/gpu_queue.txt)
$T subgrid/linear_v5_unet.py --heads L|P --seed 1|2                           # seeds of the chosen config
$T subgrid/linear_v5_unet.py --heads L|P --final --seed 0|1|2 --predict-cache runs/linear-v5/test_cache --predict-aois test_v5_01 ... test_v5_04
$PY -m subgrid.linear_v5 run --jobs 4 --stage-b-nms [--stage-b-las UNET_L_L_seedmean --stage-b-power UNET_P_P_seedmean]
$PY -m subgrid.linear_v5 test                       # once; -> runs/linear-v5/results_test_v5.json
$PY -m subgrid.linear_v5_figures dev|test
$PY -m subgrid.linear_v5_audit build                # blinded orthophoto chips; `score` after human labelling
```

- Test caches were built with `linear_v4.prepare_aoi(aid, aois_dir, cache)` into `runs/linear-v5/test_cache/` (log `prepare_test.log`). Dev seed 0 of UNET_L/UNET_P is the v4 OOF map copied to `runs/linear-v5/oof/UNET_{L,P}_s0_{L,P}.npz`.
- The first `test` invocation computed and printed every metric, then failed writing GeoJSON (log10 NFA = −inf for long lines). Commit 31e136d fixed serialisation only; the rerun printed identical metrics (`test_run1_crashed_on_geojson.log`, `test_run.log`).
- Key results: dev (seed means) LAS C 0.539 / K 0.767, Stage B power (p ≥ 0.5) 0.252 / 0.567. Test: LAS 0.614 / 0.686 (v4 baseline 0.291 / 0.599); Stage B power 0.219 / 0.200 (P_v4 baseline 0.258 / 0.102). Power-line density on test is 0.94 km/km² against 2.61 on dev.
- Not done: the orthophoto audit (`runs/linear-v5/audit/`) is unlabelled.

## v4 linear anthropogenic structures — 10 December 2026

Approved by the user on 2026-12-10: relaxed target (any mapped artificial linear structure), ETAK + OSM labels, overnight run, the 29 v3 development AOIs. Development only (grouped 5-fold CV with the cohort's `dev_fold`); no untouched test set. Research record: [Linear structures v4](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/Linear_Structures_v4_Experiment.md).

Housekeeping before the run: the v1–v3 code was committed on branch `corridor-detection` (`ad77716`). The old AOI run folders `runs/corridor-train-parnu`, `runs/corridor-test-alutaguse` and `runs/corridor-test2-torva` were removed; their rasters, OSM files and axes are byte-identical copies in `runs/corridor-v3/aois/{parnu,alutaguse,torva}`, so pass those directories to re-run v1/v2 commands below. Also removed: superseded Pärnu map versions v1/v2 and zips, `runs/corridor-aoi-selection-recheck` (identical apart from its command string), the empty `runs/corridor-v3/ml`, and the v1/v2 `arrays*.npz` caches. `scikit-image` was added to `.venv`.

```sh
PY=.venv/bin/python
$PY -m subgrid.linear_v4_data acquire     # ETAK WFS + OSM Overpass per AOI -> data/raw/etak-linear-20261210, data/raw/osm-linear-20261210
$PY -m subgrid.linear_v4_data labels      # -> runs/linear-v4/labels/{aoi}.npz, reference GeoJSON, labels_summary.json
MPLCONFIGDIR=/private/tmp/subgrid-mpl OMP_NUM_THREADS=8 $PY -m subgrid.linear_v4 run --jobs 4   # -> runs/linear-v4/results_v4.json, oof/, segments/
# U-Net (needs torch; Intel macOS wheels need numpy<2, so a separate venv was used: torch 2.2.2, numpy 1.26.4, MPS)
python subgrid/linear_v4_unet.py --target P --iters 3000
python subgrid/linear_v4_unet.py --target L --iters 3000
MPLCONFIGDIR=/private/tmp/subgrid-mpl $PY -m subgrid.linear_v4_figures
```

- ETAK WFS `https://gsavalik.envir.ee/geoserver/etak/wfs`; the EPSG:3301 URN bbox is northing-first. GetCapabilities: fees "puudub", access constraints "puudub"; licence terms not otherwise checked. Per-layer URLs, feature counts and SHA-256 are in each `data/raw/etak-linear-20261210/<aoi>/manifest.json`.
- OSM snapshot `timestamp_osm_base` 2026-12-10 ≈ 15:56–17:00 UTC; per-AOI manifests in `data/raw/osm-linear-20261210/`. The first acquisition attempt stopped on an Overpass outage (`runs/linear-v4/acquire_attempt1.log`); the resumed run completed all 29.
- Development history: run 1 used N_tests = (H·W)^2.5, both flanks low and no junction linking (LAS completeness 0.075 at correctness 0.72). The extractor was then changed to junction/gap linking, N_tests = pixels × 16 orientations × 5 thresholds, at least one low flank and an ε sweep; Stage B moved to ε = 8 candidates with the power model's OOF probability as a feature. Logs: `runs/linear-v4/run1.log` … `run4.log`.

Key development results (agreement with ETAK/OSM; AOI-bootstrap 95% intervals in `results_v4.json`): pooled AP power target 0.118 (v3 features) → 0.173 (v4 strip features); LAS target 0.582 → 0.626. Power lines at line level: v3 approach completeness 0.38 / correctness 0.18; power model + v4 features + a-contrario lines 0.34 / 0.28 (ε = 0) and 0.21 / 0.44 (ε = −8); Stage B power 0.12 / 0.54 (p ≥ 0.7). LAS lines at ε = 0: completeness 0.24, correctness 0.63 (0.76 including trails and narrow ditches).

U-Net results (same folds; 13 raw layers, no strip features; masked BCE + Dice + 0.5 clDice; one untuned run per target; logs `runs/linear-v4/unet_{P,L}_log.json`, evaluation `runs/linear-v4/run5.log`): pooled AP LAS 0.653 (UNET_L) and 0.687 (mean with L_v4); power 0.177 (UNET_P). UNET_L lines at ε = 0: completeness 0.48 [0.43–0.54], correctness 0.72 [0.69–0.75], higher F-score than L_v4 in 28 of 29 AOIs. UNET_P lines: power completeness 0.17, correctness 0.51 [0.39–0.64]. Every LAS-target arm has power correctness of about 0.14. Next step: Stage B on UNET_L candidates. `linear_v4_figures.py` now also writes `tradeoff_curves.png` and a U-Net panel on each AOI map.

## v3 Track B continuation — 9 December 2026

The v3 cohort and acquisition were started before this continuation. `runs/corridor-v3/cohort.json` records Python base commit `b5fdeb49325f9c94b5eb6615c924fc18e40125dd`; the v3 modules are uncommitted. It lists 30 development and 10 south-east test AOIs. The recorded minimum development-to-test distance is 39.59 km; an additional check found no shared OSM way IDs between those splits or across development folds. This does not establish that different OSM ways do not represent the same physical line. The selected region is not a verified whole-county holdout, and all windows were selected near mapped lines, so findings would not represent performance over arbitrary landscapes.

The four existing development acquisitions (Pärnu, Alutaguse, Tõrva and dev_01) were present when work resumed. A local feature smoke test on dev_01, using `load_aoi_v3` and `build_features_v3`, produced a 186 × 281 × 184 array in 23.7 seconds, before the edge correction below. The staged prediction loop was changed to avoid retaining predictions for every iteration in memory. The bilateral filter now reflects the image at its edge instead of zero-padding it, preventing artificial boundary contrast on a constant image. After these changes, `.venv/bin/python -m unittest discover -s tests -v` passed 20 tests. Development acquisition was resumed with `.venv/bin/python -m subgrid.corridor_v3_data acquire-cohort --split dev`.

The current v3 feature arms are Sentinel-2-only; their `v2_s2` arm is not the frozen v2 Sentinel-1 + Sentinel-2 model, and the planned Sentinel-1 comparator and independent orthophoto references are not yet available for the full cohort. The temporal inputs are one selected leaf-on scene per year, not annual composites. Any eventual evaluation against OSM is a weak-label assessment, not independently verified corridor accuracy. Freeze and audit the development protocol before evaluating the held-out AOIs.

### Development and held-out run — 10 December 2026

All 30 development and 10 south-east test AOIs were acquired, with individual retries after provider failures. `dev_14` was excluded before the final development run: the selected OSM way 62048110 is absent from its local power snapshot, producing no positive weak labels. The original cohort remains unchanged; `runs/corridor-v3/cohort-dev29.json` records the exclusion. An initial 30-area development run produced console diagnostics but failed before saving its protocol because `now` was not imported; the missing import was fixed before rerunning.

```sh
MPLCONFIGDIR=/private/tmp/subgrid-mpl OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -m subgrid.corridor_ml_v3 develop --cohort runs/corridor-v3/cohort-dev29.json --out runs/corridor-v3/ml-dev29
MPLCONFIGDIR=/private/tmp/subgrid-mpl .venv/bin/python -m subgrid.corridor_v3_data acquire-cohort --cohort runs/corridor-v3/cohort-dev29.json --split test_se
MPLCONFIGDIR=/private/tmp/subgrid-mpl OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -m subgrid.corridor_ml_v3 test --cohort runs/corridor-v3/cohort-dev29.json --out runs/corridor-v3/ml-dev29
```

The saved development protocol SHA-256 recorded by the test is `319b19b0f96f7753507527b960309458065d2d77fda2a5d0411565351f4149de`. Outputs are `runs/corridor-v3/ml-dev29/develop_v3.json`, `protocol_v3_frozen.json`, `test_v3.json` and `test_geojson/`; these are Git-ignored. On ten held-out AOIs the pooled pixel AP was 0.06485 for multi-year features, 0.06483 for the 2025 contrast-only arm and 0.04642 for the S2-only v2-style arm; random ranking AP was 0.02293. Thus the multi-year arm did not materially improve AP over the 2025 contrast-only arm in this test. For the preselected post-processing, pixel F1 was 0.113, mean line-length recall within 15 m 0.323, and mean detected-area fraction within 100 m of an OSM line 0.230. AOI bootstrap 95% intervals were AP 0.0399–0.1100, F1 0.0653–0.1763, line recall 0.2284–0.4153 and area fraction 0.1308–0.3451. These are exploratory weak-label scores and intervals, not accuracy against independent clearing boundaries. Test-area per-AOI AP ranges from 0.017 to 0.232; one area has zero line recall.

The selected windows contain mapped lines and the held-out region is not a verified whole-county holdout. The test does not include the full frozen v2 S1+S2 model or an S1 baseline. Orthophoto reference polygons were not acquired or digitised. Single annual scenes, OSM mapping omissions, and the excluded development AOI limit the inference. Do not tune against these held-out results and continue calling them an independent test.

- Research record and interpretation: [Corridor detection ML experiment](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/Corridor_Detection_ML_Experiment.md) (draft for review). The figures, frozen protocols, AOI selection and detection GeoJSON were copied to `../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/attachments/corridor-ml-20261208/`.
- Research HEAD when run: `f963e016d82bb207f4bb19b1c40fc4fd6c199f60` (with unrelated uncommitted working notes). Python base HEAD: `b5fdeb49325f9c94b5eb6615c924fc18e40125dd`. The new modules were **uncommitted** when run (`python_source_dirty: true` in the results).
- Run date: 2026-12-08. Requested by the user; this goes beyond the initial budget of the [proposal](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/Constrained_Computational_Research_Proposal.md).

## Code

| Module | Purpose |
|---|---|
| `subgrid/corridor_data.py` | `estonia-lines` (OSM `power=line` in Estonia); `select-aoi` (rule-based same-size test windows); `acquire` (Sentinel-2 L2A 10 bands + SCL, WorldCover 2021, OSM power with nodes, and OSM transport, on one EPSG:3301 10 m grid). Writes `B08.tif` so `subgrid.sentinel1` can reuse the grid |
| `subgrid/corridor_ml.py` | Features (42 in 4 groups), weak labels, spatial strip CV, model comparison, HGB tuning, freeze, single test (v1) |
| `subgrid/corridor_ml_v2.py` | v2 revision: `develop` (leave-one-AOI-out, post-processing grid, freeze), `test` (fresh AOI), `figures` |
| `subgrid/corridor_figures.py` | v1 figures |
| `tests/test_corridor_ml.py` | line filter, local contrast, fold buffering, component removal, line metrics, elongation filter |

The environment is a Git-ignored `.venv` created with `--system-site-packages`. It adds scikit-learn 1.9.1, scipy 1.17.1, pandas 3.1.2 and shapely 2.2.0; numpy was upgraded to 2.4.6 inside the venv. The system pandas was binary-incompatible with the venv numpy, and the system shapely failed in `unary_union`. Rasterio 1.3.10 and pyproj 3.6.1 come from the system install.

## Commands as run

```sh
python3 -m venv --system-site-packages .venv && .venv/bin/pip install scikit-learn scipy "pandas>=2.2.2" "shapely>=2.1"
PY=.venv/bin/python
$PY -m subgrid.corridor_data estonia-lines --out data/raw/osm-power-lines-estonia-20261208
$PY -m subgrid.corridor_data select-aoi --lines data/raw/osm-power-lines-estonia-20261208 --out runs/corridor-aoi-selection
$PY -m subgrid.corridor_data acquire --run runs/corridor-train-parnu --name parnu --purpose train \
    --bounds 533841.76 6477730.43 536642.07 6479586.97 --item S2C_MSIL2A_20250910T094051_R036_T35VLE_20250910T131012
$PY -m subgrid.corridor_data acquire --run runs/corridor-test-alutaguse --name alutaguse --purpose test \
    --bounds 711473.15 6549994.9 714273.46 6551851.44 --target-date 2025-09-10
cp runs/parnu-20261126/axis.geojson runs/corridor-train-parnu/axis.geojson
# Alutaguse axis.geojson: OSM way 1328993408 clipped to the AOI (diagnostic axis for subgrid.sentinel1 only; inline script)
$PY -m subgrid.sentinel1 acquire --run runs/corridor-test-alutaguse --out data/raw/s1-grd-alutaguse-20250801-20250930
$PY -m subgrid.sentinel1 composite --dir data/raw/s1-grd-alutaguse-20250801-20250930 --run runs/corridor-test-alutaguse \
    --power runs/corridor-test-alutaguse/osm --height-max 160
$PY -m subgrid.corridor_ml --train-run runs/corridor-train-parnu --train-s1 data/raw/s1-grd-parnu-20250801-20250930/composite/products.tif \
    --test-run runs/corridor-test-alutaguse --test-s1 data/raw/s1-grd-alutaguse-20250801-20250930/composite/products.tif --out runs/corridor-ml-20261208
$PY -m subgrid.corridor_figures --result runs/corridor-ml-20261208 --test-run runs/corridor-test-alutaguse \
    --test-s1 data/raw/s1-grd-alutaguse-20250801-20250930/composite/products.tif
# v2: development only (Pärnu + Alutaguse), freeze
V2="--train-run runs/corridor-train-parnu --train-s1 data/raw/s1-grd-parnu-20250801-20250930/composite/products.tif \
    --dev-run runs/corridor-test-alutaguse --dev-s1 data/raw/s1-grd-alutaguse-20250801-20250930/composite/products.tif --out runs/corridor-ml-v2-20261208"
$PY -m subgrid.corridor_ml_v2 develop $V2
# fresh test AOI (rank 2 of the selection): acquire, then assess once
$PY -m subgrid.corridor_data acquire --run runs/corridor-test2-torva --name torva --purpose test \
    --bounds 599113.82 6431111.49 601914.13 6432968.03 --target-date 2025-09-10
# Tõrva axis.geojson: OSM way 35445349 clipped (diagnostic only)
$PY -m subgrid.sentinel1 acquire --run runs/corridor-test2-torva --out data/raw/s1-grd-torva-20250801-20250930
$PY -m subgrid.sentinel1 composite --dir data/raw/s1-grd-torva-20250801-20250930 --run runs/corridor-test2-torva \
    --power runs/corridor-test2-torva/osm --height-max 160
$PY -m subgrid.corridor_ml_v2 test $V2 --test-run runs/corridor-test2-torva --test-s1 data/raw/s1-grd-torva-20250801-20250930/composite/products.tif
$PY -m subgrid.corridor_ml_v2 figures $V2 --test-run runs/corridor-test2-torva --test-s1 data/raw/s1-grd-torva-20250801-20250930/composite/products.tif
$PY -m unittest discover -s tests -v
```

The Pärnu Sentinel-1 composite is the existing `data/raw/s1-grd-parnu-20250801-20250930/composite/products.tif`. Its transform and shape match the new Pärnu grid exactly; this was checked.

## Provenance

| AOI (EPSG:3301 bounds) | Sentinel-2 L2A | Sentinel-1 composite | WorldCover | OSM base |
|---|---|---|---|---|
| Pärnu (train) `[533841.76, 6477730.43, 536642.07, 6479586.97]` | `S2C_MSIL2A_20250910T094051_R036_T35VLE_20250910T131012` (pinned, as in `parnu-20261126`) | 42 scenes, 2025-08-01 to 09-30, tracks A58/A160/D80/D153; effective height 56.7 m (existing) | `…2021_v200_N57E024` | power 2026-12-08T11:35:15Z |
| Alutaguse (v1 test → v2 dev) `[711473.15, 6549994.9, 714273.46, 6551851.44]` | `S2C_MSIL2A_20250910T094051_R036_T35VNF_20250910T131012` (five scenes with clear fraction 1.0; tie broken by closeness to 2025-09-10) | 36 scenes, tracks A87/A160/D7/D80; height 63.3 m (offset check 64.9 m) | `…N57E027` | power 2026-12-08T11:36:16Z (maps.mail.ru mirror) |
| Tõrva (v2 test) `[599113.82, 6431111.49, 601914.13, 6432968.03]` | `S2B_MSIL2A_20250905T094029_R036_T35VME_20250905T120415` | 42 scenes, tracks A58/A160/D80/D153; height 140.7 m (offset check 141.9 m) | `…N57E024` | 2026-12-08T11:58:36Z |

- **Estonia lines:** `data/raw/osm-power-lines-estonia-20261208/overpass_lines.json`, 1,951 ways, SHA-256 `948fbcd7…511a`, OSM base 2026-12-08T11:32:10Z (maps.mail.ru mirror).
  - A first attempt returned zero ways from a mirror whose area index dated from 2026-07-24. Zero results are now rejected.
- **AOI selection:** `runs/corridor-aoi-selection/aoi_selection.json`, SHA-256 `4fa49fbf…1945`. Re-running it with shapely 2.2 selected identical bounds.
- **Run outputs:**
  - v1 `protocol_frozen.json` SHA-256 `19f9f0a8…ba6f`; `results.json` `614a8ade…88ad`.
  - v2 `protocol_v2_frozen.json` `617ee1e5…6412`; `test.json` `afd760c2…93e`.
- Full manifests with per-file hashes are in each `runs/corridor-*/manifest.json` (ignored by Git).
- **Licences:** Copernicus Sentinel data 2025; ESA WorldCover CC BY 4.0; © OpenStreetMap contributors, ODbL 1.0.

## Results (see research note for interpretation)

- **v1 (Pärnu → Alutaguse).**
  - Selected features `S2+S1+context` (36); HGB with learning rate 0.1, 31 leaves, minimum leaf 100, 30 iterations; threshold 0.35; minimum component 50 px.
  - Pärnu out-of-fold AP 0.138 (mean per fold 0.22).
  - Alutaguse test: AP 0.064 (prevalence 0.020), F1 0.10, line-length recall 0.94, detected area within 45 m 0.14.
  - Post hoc, a Sentinel-1 VH contrast baseline had AP 0.086.
- **v2 (Pärnu + Alutaguse → Tõrva).**
  - Same model, 30 iterations, threshold 0.30, no elongation filter. The worst-case leave-one-AOI-out objective was used; the mean objective was tried first and recorded.
  - Tõrva: AP 0.082 (prevalence 0.032), F1 0.15 (95% block bootstrap 0.07–0.23), line-length recall 0.83, detected area within 100 m 0.24.
  - Comparators on Tõrva: v1 model AP 0.063 and line recall 0.27; S1 baseline AP 0.055 and line recall 0.44.
  - The pre-declared secondary elongation filter gave no detections.
- **Runtime:** v1 experiment 618 s on CPU (scikit-learn, all cores); v2 develop about 40 s; each Sentinel-1 acquisition about 10 min.

## Verification

- **Unit tests:** `.venv/bin/python -m unittest discover -s tests` ran 15 tests, all OK (6 new in `tests/test_corridor_ml.py`). With the system `python3`, the 9 existing tests pass and the new module fails to import because scipy and scikit-learn are absent; use the venv.
- **Protocol isolation by construction.** `protocol_frozen.json` (v1) is written before `load_aoi(test)`. v2 `develop` reads only the two development AOIs. The Tõrva Sentinel-1 composite log contains OSM contrast scores; it was not read before `test` ran.
- **Checks on outputs.**
  - Figures were inspected visually: maps, curves and metric charts.
  - Map contours overlay the S2 true colour on the shared grid.
  - The S2 date in the titles comes from each manifest.
- **Not verified:** the positional accuracy of OSM lines; absolute co-registration of the S1 and S2 grids against independent control; corridor boundaries.
