# WP0: disjoint corridor systems and frozen pilot inputs

## Scope agreed on 25 December 2026

Follow [WP0 of the JEPA plan](../../Second-Brain-Subgrid-Geospatial/03_Disciplines/JEPA_Power_Line_Detection_Plan.md#wp0-data-and-spatial-separation) on research branch `jepa-power-corridor-pilot` at `a3f2ab0`. Python branch `jepa-power-corridor-pilot` at `f6f6d7d`, with the new [WP0 module](../subgrid/jepa_wp0.py) and [tests](../tests/test_jepa_wp0.py) uncommitted. The user asked to start WP0. No model was fitted. No score, prediction, audit key or withheld result was read.

- **Areas in the graph.** All 57 areas with saved OSM power snapshots: the 43 in `runs/moss-las/aois.json` (SHA-256 `20942bc1…6fd9fd`) and the 8 + 6 areas of the v6 and v7 fresh cohorts (`runs/power-hv-2026122{1,2}/fresh/cohort.json`). Only the 29 development areas are partitioned. The others are previously examined tests, included so that development systems linked to them are flagged.
- **Inputs read.** OSM power ways, supports, refs and names (cached v3 and fresh snapshots), area footprints, and the 2025 Sentinel-2 `s2.tif` and `SCL.tif` of each development area. The saved MOSS top-tenth path lengths in `runs/tower-placement/review/` supply the training-only review rate.

## Rules, fixed in code before the run

**Links.** Two areas are joined if any of the following holds:

- their footprints, each buffered by 1 km, intersect (a 640 m crop plus preprocessing and resampling halos);
- they share a power way ID or a support node ID;
- a `power=line` way in each carries the same individual reference token, splitting multi-value refs on `;` and treating `L037` as `037`;
- a `power=line` way in each has the same endpoint pair in its name, ignoring voltage text and order.

Joins by reference or name alone are kept, which is the conservative choice, and flagged for review. Connected components are taken over all links.

**Partitions.** Only whole development components are assigned. In a seeded order (seed 20261225), components with eligible high-voltage spans go first, largest first, each to the partition furthest below its share of eligible spans: train 0.6, inner validation 0.2, outer 0.2. Components without eligible spans are then balanced by area count.

**Weak labels (codes 1 / 0 / −1 / −2).**

| Code | Meaning |
|---|---|
| 1, positive | Cell within 15 m of an OSM `power=line` of known voltage ≥110 kV |
| −1, ignore | The rest of the band to 100 m from such a line, and cells within 100 m of a line or minor line of unknown voltage, or of a cable |
| 0, negative | Any other valid cell, including near lines of known voltage below 110 kV |
| −2, invalid | Not valid: 2025 B02, B03, B04 and B08 must be > 0 and SCL in 4–7. SCL 7 is counted as uncertain |

The Pärnu manual axis is not used.

**Eligible spans.** Unique unordered pairs of consecutive OSM supports on a way of known voltage ≥110 kV. Both supports and the midpoint must lie inside the area and on valid cells. There is no radar condition. Runs of at least ten are long.

**Costs, training partition only.** Mean eligible span length, and the review rate: saved MOSS top-tenth km ÷ valid km².

## Results

`runs/jepa-wp0-20261225/split_manifest.json` (SHA-256 `e71acba27324ae22d7fa6861605224e23051d68ffea7b5124978a420fcb3baea`) and `weak_labels.npz` (`3c19b988d1d6291aff4b93b4827295b576c152e1ca9b5ed97952453259c433fb`). Module SHA-256 `cb045d45…a0de2d109fbe42d9313a72f5505`. Runtime 5 s.

### Links and components

27 links and 41 components over 57 areas. Four multi-area components contain development areas or bear on them.

| Component | Areas | Evidence | Old dev folds |
|---|---|---|---|
| 1 | `dev_01`, `dev_04`, `dev_05`, `dev_19`, `test_v5_03`, `fresh_v7_02` | Shared ways, refs 359, 364, 511, 116, 192, 103, 360, and names such as Aruküla — Balti EJ. `dev_04`–`fresh_v7_02` by ref 300 and Balti — Tartu only (review) | **3 and 4: leak** |
| 5 | `parnu`, `dev_07`, `dev_10`, `dev_13`, `dev_22` | Ref 503 and the name Sindi — Harku only, no shared way (review) | **0 and 1: leak** |
| 0 | `alutaguse`, `test_se_01`, `_04`, `_07`, `_08`, `_10`, `fresh_hv_04` | Ref 353 (Viru — Tsirguliina) links `alutaguse` to the south-east tests (review). Refs 301 and 042 link the tests | 4 |
| 27 | `test_v5_01`, `fresh_hv_09` | Ref 507 only (review) | none |

**Observation.** The existing five development folds, used by the v3–v5 out-of-fold maps, the archived `P_v4` maps and the WP2a selection, split two systems across folds. **Interpretation.** Earlier cross-validated development scores may be optimistic for these systems. Their test-area results are unaffected by this particular leak. The reference and name links rest on OSM tags. They were not checked on imagery and could join different circuits that share a name.

### Partitions

| Partition | Areas | Components (with eligible hv) | hv line systems | Eligible spans long / short | Positive / ignore / negative cells | Valid km² |
|---|---:|---:|---:|---:|---:|---:|
| train | 16 | 13 (4) | 15 | 64 / 121 | 18,489 / 61,820 / 755,919 | 83.6 |
| inner_val | 8 | 4 (4) | 4 | 0 / 62 | 6,838 / 36,524 / 374,766 | 41.8 |
| outer | 5 | 5 (5) | 5 | 47 / 16 | 5,537 / 29,370 / 226,413 | 26.1 |

- **Train:** `dev_01`–`06`, `dev_09`, `dev_11`, `dev_12`, `dev_15`, `dev_18`, `dev_19`, `dev_21`, `dev_24`, `dev_25`, `dev_27`.
- **Inner validation:** `parnu`, `dev_07`, `dev_08`, `dev_10`, `dev_13`, `dev_22`, `dev_23`, `dev_26`.
- **Outer:** `alutaguse`, `torva`, `dev_16`, `dev_17`, `dev_20`.

Spans split 185 / 62 / 63, matching the 0.6 / 0.2 / 0.2 targets. Only 28 + 10 cells were invalid.

**Training-only costs.** Review rate 46.60 km ÷ 83.62 km² = **0.5572 km per valid km²**. Mean eligible span 278.9 m over 185 spans.

### Checks

- No link joins areas in different partitions. Every component lies in one partition. The label rasters reproduce the recorded counts. 99 tests passed, including five new ones.
- One change after the first build: the per-partition count of line systems first counted every ≥110 kV way in the snapshots, giving 54 in training. It now counts only ways with eligible spans. Assignments, labels and spans were unchanged.

## Consequences and limits

1. **Training is dominated by one cluster.** Component 1 supplies 151 of the 185 training spans and is linked to the examined `test_v5_03`. Any retrospective diagnostic on `test_v5_03` is therefore not held out from this training set.
2. **Inner validation has no long runs**, and all its areas contain eligible lines. G1 uses cell average precision. Span results on inner validation describe short runs only.
3. **The outer partition is small**: five systems and 63 spans. This is enough for the feasibility screen. A practical decision on the full development comparison may stay open under G4.
4. **Comparators need refitting.** The archived `P_v4` and v5 out-of-fold maps used the old folds. Refit them inside these partitions before any paired comparison.
5. **Still to do for G0**, in WP1 code: crop and mask sampling inside partitions only, the check that hidden pixels cannot change the context input, and the frozen diagnostic batch and tolerances.

## Command

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -u -m subgrid.jepa_wp0 build --out runs/jepa-wp0-20261225 > runs/jepa-wp0-20261225.log 2>&1
```

MacBook Pro, Python 3.11.8, NumPy 2.4.6, Shapely 2.2.0, Rasterio 1.3.10.
