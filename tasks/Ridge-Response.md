# Track B, priority 1: score scale against rank and contrast on grouped training folds

## Scope, 26 December 2026

The first of the [checks under a separate protocol](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/JEPA_Ridge_Diagnostic_Stage_0.md#next-checks-under-a-separate-protocol), research revision `4381adf`. Python branch `temporal-stage1` from `858acaf`. The user asked Claude to follow Codex's recommendations, as revised: start the calibration investigation alongside Stage 1, on grouped training folds only, comparing A0 and D2 first.

**Question.** When features are added to P_v4, do the scores at mapped spans fall while their within-map rank and local contrast hold? That pattern would point to score calibration rather than lost information, and would motivate a calibration study. Stage 0 found falling peaks at 24 location–seed observations on outer systems, 21 of them in `dev_17`. Their mean percentile fell only from 96.45 to 95.78.

**What this cannot answer.** Dense JEPA (A1) has no grouped training maps. Its encoders would need refitting inside each fold on the Mac mini. This step tests the added-feature mechanism with D2 only, which needs no encoder.

- **Module.** [ridge_response.py](../subgrid/ridge_response.py), as run at `2156395`. [Tests](../tests/test_ridge_response.py) covered four synthetic cases before review.
- **Inputs used.** WP0 manifest `e71acba2…`, grouped training A0 maps `08a7a794…` and the refit's fold assignment. Only the 16 training areas supplied 2025 reflectances, P_v4 features, targets and maps for the fit and measurements. See the loader correction below.

## Protocol, fixed before measurement

**D2 on grouped folds.** For each of the refit's four grouped training folds:

- P_v4's 218 columns plus the 20 WP1 channels: four 2025 bands and 16 directional contrasts.
- Normalise using the mean and standard deviation of the fold's own training areas' valid cells. Fill invalid cells with 0. Compute contrasts on the even-trimmed grid.
- Use the same cells and model as the A0 refit: all positives and up to 12,000 negatives per area, sample seed 0, `hgb(seed 0)`.
- **Check.** Refit A0 on those cells. It must reproduce the saved grouped maps exactly, or the run stops.

**Measures.** Use the 185 eligible training spans and, for each, both supports and the midpoint.

| Measure | Definition |
|---|---|
| Peak | Maximum probability over valid cells with centres within 40 m of the position |
| Percentile | 100 × share of the area-map's valid cells at or below the value |
| Span value | Minimum over the three positions, because the weakest position limits a ridge |
| Contrast | Median of valid cells within 15 m of the support-to-support axis, minus the median of cells 60–100 m from it within the axis extent. Computed on probabilities and on within-map percentiles |
| Background | The axis shifted 300 m along each normal. Keep a copy if all three positions are on valid cells and the whole copy is more than 100 m from any mapped OSM power way |
| Discrimination | AUC of the span minimum, spans against kept backgrounds, using peak and percentile |

Strata: all spans; component 1; all spans without component 1; each other component with spans.

**Reading, declared before measurement.** The study is descriptive. The calibration pattern would be D2 − A0 below zero for peak, with percentile, percentile contrast and percentile AUC stable or higher. It counts only if it also holds without component 1. No threshold, filter or linker is chosen or changed.

**Not computed.** No ridge extraction, path linking or span coverage. The [Stage 2 gate](Temporal-Stage2.md) depends on D2's training-fold coverage. Keep that count unseen until the authorised comparison. Reuse these maps only if the settings and hashes match.

## Runs

```sh
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -B -m unittest discover -s tests -p test_ridge_response.py -v
.venv/bin/python -B -u -m subgrid.ridge_response fit --out runs/ridge-response-20261226/fit
.venv/bin/python -B -u -m subgrid.ridge_response measure --fit runs/ridge-response-20261226/fit --out runs/ridge-response-20261226/measure
```

MacBook Pro, Python 3.11.8, scikit-learn 1.9.1, four BLAS threads. The fit took about 12 minutes. Every fold ran 200 boosting iterations with 238 columns. **A0 check: maximum difference 0.0 in all four folds**, with identical NaN masks. Fold normalisation means varied slightly, for example B08 from 0.287 to 0.314.

| File under `runs/ridge-response-20261226/` (local) | SHA-256 prefix |
|---|---|
| `fit/D2_train_oof.npz` | `dced3ff2` |
| `fit/fit.json` | `fc78c5da` |
| `measure/spans.csv` (370 rows) | `6a7de0c9` |
| `measure/backgrounds.csv` (448 rows) | `12ccf9a1` |
| `measure/summary.json` | `69875084` |

Module `ridge_response.py` SHA-256 `d966e1e4…`. Seven of the 16 training areas have eligible spans, in four components. Of 370 possible shifted copies, 224 qualified as backgrounds.

## Results

Means over spans. Differences are D2 − A0. Percentiles and contrasts on percentiles are in points.

| Stratum | Spans / backgrounds | Peak A0 → D2 | Percentile | Share ≥ 0.4 | Contrast (percentile) | AUC (peak) | AUC (percentile) |
|---|---|---|---|---|---|---|---|
| All | 185 / 224 | 0.351 → 0.353 | 81.3 → 81.5 | 0.373 → 0.373 | 11.1 → 11.5 | 0.770 → 0.777 | 0.801 → 0.810 |
| Component 1 | 151 / 167 | 0.259 → 0.257 | 78.5 → 78.8 | 0.252 → 0.238 | 6.4 → 7.2 | 0.777 → 0.790 | 0.772 → 0.792 |
| Without component 1 | 34 / 57 | 0.760 → 0.779 | 94.1 → 93.5 | 0.912 → 0.971 | 31.7 → 30.8 | 0.919 → 0.922 | 0.939 → 0.926 |
| Component 2 | 9 / 15 | 0.931 → 0.910 | 99.1 → 98.9 | 1 → 1 | 43.1 → 41.5 | 1 → 1 | 1 → 1 |
| Component 8 | 10 / 18 | 0.851 → 0.845 | 94.4 → 92.8 | 1 → 1 | 40.5 → 39.2 | 1 → 0.967 | 1 → 0.967 |
| Component 18 | 15 / 24 | 0.597 → 0.656 | 90.9 → 90.8 | 0.80 → 0.93 | 19.1 → 18.9 | 0.800 → 0.817 | 0.800 → 0.817 |

Span by span, D2's peak fell at 91 of 185 spans and its percentile at 96. Only five spans had a lower peak without a lower percentile.

**Observation.** Adding D2's 20 columns barely changed the responses at mapped spans on grouped training folds. The mean span peak moved by +0.002 overall and by −0.002 in component 1. Without component 1, peaks rose slightly while percentiles and percentile contrast fell slightly.

**Reading under the declared rule.** The calibration pattern, a falling peak with stable or rising rank, did **not** appear, either overall or without component 1. D2 therefore gives no reason to start a calibration study. This does not test dense JEPA. The 24 Stage 0 observations of falling peaks came from A1 on outer systems, mostly `dev_17`.

**Observation, A0 alone.** In component 1, only 25% of spans have a weakest-position peak of at least 0.4, yet the percentile AUC against shifted backgrounds is 0.77. **Hypothesis.** Part of the evidence there lies below the fixed thresholds. A relative threshold might recover some of it. That would be an extractor change, which needs its own protocol and validation outside these folds. Nothing here selects one.

**Limits.** OSM weak references; 185 spans in four components, 151 of them in one. Backgrounds 300 m away can still contain unmapped lines, tracks or field edges. The 40 m maximum takes the largest of about 50 cells, which favours the span positions slightly over a single-cell comparison, equally for both maps. No coverage was computed.

## Review and next step, 26 December 2026

**Correction.** In the original fit, `pv4_refit.items()` loaded feature and label caches for all 29 areas before the fit selected only the training indices. The code also hashed the shared WP0 label archive. The original statement about reading training files only was too strong. No inner or outer rows entered sampling, normalisation or fitting. The [revised loader](../subgrid/ridge_response.py) at `6088cd1` checks the pinned refit and reads only the training caches. The shared metadata still describe all partitions.

Using the revised loader, all 16 cache hashes, four fold memberships, sample counts and normalisation means and standard deviations matched the archived records. A read-only check of the two CSV files confirmed paired keys, counts, means and both AUCs in every stratum. The original fit and maps remain unchanged. No model was refitted for this review.

The [A0 filter check](Ridge-Filter.md) follows this diagnostic. Testing A1 directly still requires 20 fold-specific encoders for five seeds. Time a short run on the Mac mini before committing to that work. Independent breaks and matched continuations remain necessary for testing changes to connections.
