# Does the significance filter discard whole pieces near training spans?

## Plan recorded before the check, 26 December 2026

Follow [the Stage 0 follow-up](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/JEPA_Ridge_Diagnostic_Stage_0.md#next-checks-under-a-separate-protocol) at research revision `4381adf`. This descriptive check uses A0 alone. The released trace already identifies 20 extraction misses on the four training folds. The question is whether any one piece reached all three positions before the significance cut. Separate pieces near the three positions do not establish a continuous route.

- Use the 16 WP0 training areas, original 10 m EPSG:3301 grids, grouped A0 maps and archived Stage 0 candidate flags. Use all 185 eligible support pairs. Keep the 40 m tolerance. Exclude D2, inner and outer predictions.
- Within candidate misses that had nearby raw branches at both supports and the midpoint but lost proximity during extraction, separate losses before the cut from losses at the cut. For the latter, count how often a **single** pre-cut piece reached all three positions. Match all proximity flags to the archived trace.
- Keep the original internal linking, length and width checks. Describe the lengths, sample counts and log₁₀ NFA of the rejected pieces that reached a subsequently lost position. Count a piece once per area even if several positions or spans use it. Compare with pieces passing the existing strict cut below zero. Report all results by component and without component 1.
- Do not tune a threshold, change a path or rerun scoring. The test addresses proximity to weak mapped references. It cannot measure the gain from changing the filter or tell whether extra joins are safe.

## Run and checks

Python `6088cd1`, clean working tree. [Diagnostic](../subgrid/ridge_filter.py) SHA-256 `8175f05e…`, [tests](../tests/test_ridge_filter.py). WP0 `e71acba2…`, A0 `08a7a794…`, Stage 0 manifest `8a5889a8…`, follow-up trace manifest `a7afb330…`. The two shared CSV files include previously released rows from other partitions. Only training A0 rows enter the analysis.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -m unittest discover -s tests -p test_ridge_filter.py
.venv/bin/python -B -u -m subgrid.ridge_filter --out runs/ridge-filter-20261226
```

All five synthetic tests passed. Applying the existing cut to the full piece list reproduced the frozen piece geometries in all 16 areas. Position flags matched the trace at all 185 spans. The local archive contains `summary.json` (`da758c5e…`) and `detail.json` (`6a3cc828…`). All 72 input hashes and the detail hash were checked. An independent join of the saved CSVs confirmed the split below. No new paths or coverage scores were computed.

## Observations

Each row counts spans. The final three columns split the 20 extraction misses according to what remained after internal linking and length and width checks, immediately before the significance cut.

| Component | Eligible | Already missing a position | All positions near separate pieces only | One piece near all three |
|---|---:|---:|---:|---:|
| All | 185 | 2 | 18 | 0 |
| Without 1 | 34 | 2 | 11 | 0 |
| 1 | 151 | 0 | 7 | 0 |
| 2 | 9 | 0 | 1 | 0 |
| 8 | 10 | 2 | 5 | 0 |
| 18 | 15 | 0 | 5 | 0 |

Across all 16 areas the filter kept 285 of 2,303 pieces. Of the 2,018 rejected pieces, 31 reached a position subsequently lost in the 18 cases above. Their median length was 64 m, with a median of three samples and median log₁₀ NFA of 4.92. The 285 retained pieces had medians of 254 m, 12 samples and −3.56. Lengths use the simplified geometry, while the extractor counts samples before simplification. Outside component 1 the corresponding 19 rejected pieces had medians of 82 m, four samples and 4.17.

**Interpretation.** Relaxing the cut alone could restore local fragments, but none of the 20 misses had one qualifying piece available to restore. A later linker might combine fragments or create false joins. Length and the significance statistic are related through sample count. This comparison cannot identify a better filter or establish why dense JEPA lost routes. Retain the original extraction rule for the [temporal screen](Temporal-Stage2.md).
