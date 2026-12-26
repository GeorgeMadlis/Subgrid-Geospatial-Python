# Stage 2 development screen

## Decisions recorded 26 December 2026

These are the analysis choices for the [within-season design](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/Temporal_JEPA_Cloud_Series_Design.md#stage-2-simple-temporal-features-in-p_v4), recorded after [Stage 1](Temporal-Stage1.md) and [the response check](Ridge-Response.md). The grouped D2 coverage is still unknown. No temporal fitting or scoring has started. The observation rule allows the protocol to be frozen. Obtain the user's go-ahead for fitting and freeze the execution code and input hashes before any new fit or coverage calculation.

## Inputs and dates

- Use WP0 `e71acba2…` and the [refit](PV4-Refit.md) `a4763339…`. Use the 16 training areas for the four grouped folds and for the final fit on all training areas. Evaluate the latter on the eight reused inner areas. Omit the five spent outer areas. Retain all original eligible pairs and the fixed valid footprint for every main arm, including cells without temporal observations.
- Use only **1 May–31 August 2025**. Drop the failed June comparisons without choosing another window. Verify the [Stage 1 archive](Temporal-Stage1.md#archive-review-26-december-2026) against masks `640182a2…`, report `bbdac43d…`, bands `ea21b7fa…` and register `cad439e5…`. Use the existing UTC day composites and SCL 4–7 with positive DN in all four bands. Keep class 7 flagged. Check that the median valid-day count per cell is at least four in every training and inner area separately for each series. If a series fails, mark the affected comparison infeasible.
- A partly cloudy day must cover the whole area in SCL, contain some valid ground, have >10% of cells in SCL 8–10 and differ from the area's archived reference day. Use the archived flags. The 20–90% validity interval used by the shift estimator does not define this subset.
- **Registration.** Use the archived 10 m EPSG:3301 grids unchanged. Apply no image-derived shifts and reject no dates on the basis of the masked estimates. They do not distinguish zero displacement reliably from a failed match. Flag days below 90% valid as unverified, retain the under-20% group separately and report their shares of valid cell-days by area. The near-clear check was on training areas only. Interpret the comparison as performance on the supplied grids. A loss cannot distinguish misregistration from weak temporal information.

## Paired fits

Keep the 218 P_v4 columns, broad v3 power target and [grouped sampling](Ridge-Response.md#protocol-fixed-before-measurement) unchanged. Use all positives and up to 12,000 negatives per area, sorted training areas, sample seed 0 and `linear_v4.hgb(0)`. Exclude the held-out components from every fit, including normalisation. Check cached A0 and D2 inputs, settings, masks and hashes before reuse. Grouped maps are `08a7a794…` and `dced3ff2…`, inner maps `482b8a23…` and `8d5a1986…` respectively.

| Arm | Addition to P_v4 |
|---|---|
| A0 | None |
| D2 | The archived single-date input, four bands and 16 contrasts |
| D2-window | The day with the most band-valid cells in each area, earliest UTC date on ties. Use the same 20 channels |
| T1 | The same 20 channels from the per-cell median of each band across valid dates |
| T2 | T1 plus four unscaled bandwise median absolute deviations, median and interquartile range of per-date NDVI and valid-day count |
| T1-cloudy | T1 using the partly cloudy dates only |

Use reflectances for the summaries. Omit zero-denominator NDVI and use linear interpolation for quartiles. Missing summaries are NaN, and an empty count is zero. For the common 20 columns, standardise the four bands per arm using valid cells of the fit areas, fill missing values with zero, trim to even dimensions and use [the D2 contrasts](../subgrid/jepa_compare.py#L94-L100). Preserve the trimmed border as missing in the added features. Keep the original mask for reporting. No fill enters a temporal statistic.

## Search and decision

Retain [amendment 1](JEPA-Compare.md#amendment-1-primary-budget-0557-26-december-2026) and the frozen search (`47dac709…`, `bc29defb…`). Use 0.4/0.6 hysteresis, log₁₀ NFA < 0, both linking steps, path length × (1 − median MOSS road probability) and stop before the first path exceeding 0.5572380834475096 km per valid km². A hit requires both supports and the midpoint within 40 m of **one path**. Count each eligible pair once.

**The same T1 or T2 arm must strictly beat each of A0, D2 and D2-window on both measures in both partitions.** The extra control prevents an improvement over the archived date alone from justifying a temporal encoder. The [decision function](../subgrid/temporal_gate.py) reads no files. The [tests](../tests/test_temporal_gate.py) use synthetic counts.

The [previously released counts](JEPA-Compare.md) set minimum requirements. For each measure the threshold is one more than the highest control count once all three are known.

| Partition | Eligible spans | Minimum candidate hits | Minimum shortlist hits | Controls still unknown |
|---|---:|---:|---:|---|
| Grouped training | 185 | 22 | 20 | D2 and D2-window |
| Reused inner validation | 62 | 16 | 15 | D2-window |

Ties fail. Report every arm and each paired difference, including T1 against D2-window. Keep short and long runs, individual systems and each system omission visible, especially the 34 training spans outside component 1. Report the Stage 0 diagnostics, observation counts, used and allowed km, off-power km, unbridged coverage, cell AP and the 60 m, skip and 0.30485102280199244 budget sensitivities. None can override the gate. Passing supports considering a temporal encoder on development data only. Failing stops that branch under this screen.

**Separate questions.** T1-cloudy still uses P_v4 and MOSS. The occlusion stress test must exclude clear predictors and MOSS ranking. Keep it descriptive until a margin and uncertainty rule are agreed. No new geography has been selected. A transfer claim requires unused systems, independent dated references, verified breaks and matched continuations.

## Verification

On 26 December 2026, `.venv/bin/python -B -m unittest discover -s tests` passed 136 tests on the original Stage 1 and response sources and 151 after review. The added cases cover archive integrity, training-only loading, the A0 filter and the decision rule. No test calculated D2 coverage.

## Implementation, 26 December 2026

Branch `temporal-stage2` from `4e2230e`. Module [temporal_stage2.py](../subgrid/temporal_stage2.py), [tests](../tests/test_temporal_stage2.py). The plan and every open choice were reviewed before the code was written. The user's decisions are below and are recorded in the module's `RULES`. **Frozen 26 December 2026. No features, fits or scores exist.** After the review of `e0470cb` and the changes in `9f52f73`, the user approved `freeze` only. `.venv/bin/python -B -m subgrid.temporal_stage2 freeze --out runs/temporal-stage2-20261226/stage` printed `protocol e71c470fe1af75cd16206e1bd3829b55f5a1ef29deb540201ff50a77c27e1289` and `areas 16 8 spans {'train': 185, 'inner_val': 62} training systems 15 jobs 26 fits 130`. Protocol SHA-256: `e71c470fe1af75cd16206e1bd3829b55f5a1ef29deb540201ff50a77c27e1289`, source commit `9f52f73ff5ce164e17f6b1221400a1c3a76e2306`. No file under `subgrid/` or `tests/` changes after the freeze. `features`, `fit` and `score` have not run and need the user's go-ahead.

```sh
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -B -m subgrid.temporal_stage2 freeze   --out runs/temporal-stage2-<date>/stage
.venv/bin/python -B -m subgrid.temporal_stage2 features --stage runs/temporal-stage2-<date>/stage --out runs/temporal-stage2-<date>/features
.venv/bin/python -B -u -m subgrid.temporal_stage2 fit   --stage … --features … --out runs/temporal-stage2-<date>/fits
.venv/bin/python -B -u -m subgrid.temporal_stage2 score --stage … --features … --fits … --out runs/temporal-stage2-<date>/score
```

- **freeze** refuses uncommitted changes under `subgrid/` or `tests/`. It checks 18 pinned hashes, the WP0, refit, cache, compare, response and budget records, all 29 Stage 1 SCL and band archives (hash only) and 185 and 62 unique eligible spans. It also computes the 15 training systems. The released counts come from the pinned files: training A0 21 / 19 from `train_oof_shortlist_check.txt`, inner A0 15 / 11 and D2 14 / 14 from `score_inner_val.json`. No coverage is computed. `protocol.json` records the hashes of 19 code modules (every `subgrid` module the screen imports) and the library versions.
- **features** reads the 16 training and 8 inner areas only. It builds the D2-window day (band-valid mask, earliest tie, checked against `register.json` band `best_day`), T1 and T1-cloudy medians, T2's seven extras (valid days over the full series) and both valid-day count rasters. It also produces the four-day rule, registration shares and the class-7 share.
- **fit** runs 26 jobs over four grouped folds and the final fit (130 fits; about 3.3 h estimated). Normalisation is per arm and per fit, on the fit areas only. The inner registry entries come from the hash-checked registry. Seed-0 A0 and D2 must be bit-identical to `08a7a794`, `dced3ff2`, `482b8a23` and `8d5a1986`. A resume needs the same protocol, features and jobs. Thread variables are recorded per session in `fits.json`.
- **score** refuses until every expected map exists with its hash. The `SCORED` marker lives in the fits directory, so a second run is refused whatever `--out`. The released maps must reproduce their counts and inner flags and agree with `jepa_stage0.trace` before the output directory and the marker are created. Trace agreement is checked span by span in span order (candidate against `all`, shortlisted against `primary_stop`), not by totals, for released and new maps. After every map is scored and before any new map is traced, the raw `score_map` results are saved to `score_raw.json`, whose hash `score.json` records. No count for a new map is printed until everything is saved. If trace and score disagree on a new map, the outputs are saved, the run is marked a technical failure and the gate is withheld. After a crash only the user may remove the marker, with a dated deviation note here. Each span row carries the valid-day counts (full and partly cloudy) at both supports and the midpoint beside its hit flags for every map. The gate uses seed-0 A0, D2, D2-window, T1 and T2 only.

**User decisions on open choices.**
- Seed-0 A0 and D2 are refitted as checks, and the archived files are scored. Seeds 1–4 use the same value for the sample and model seed. T1-cloudy uses seed 0 only.
- Normalisation uses finite cells of the whole grid. T2's extras are unstandardised.
- Only NDVI denominators that are exactly zero are omitted.
- Infeasible series drop their arms.
- A D2-window mismatch stops the run.
- Training systems come from `jepa_compare.systems`.
- The scoring mask comes from `jepa_stage0.area_inputs`.
- The reproduction check covers totals and inner per-area flags.
- Every seed gets the full `score_map`. All 15 seed-0 pairs are reported. Stage 0 diagnostics cover all six seed-0 maps in both partitions.
- Cell AP takes the same form as jepa-compare.
- Labels are opened lazily, reading training and inner keys only.
- A missing T1-cloudy median becomes 0 after standardisation in the common 20 columns. The trimmed border stays NaN.
- The occlusion test is not built here.

**Verification.** `.venv/bin/python -B -m unittest discover -s tests` passed 181 tests: the 151 earlier ones plus 30 synthetic Stage 2 tests. They cover:
- summaries with gaps, zero valid days and zero NDVI denominators
- day ties
- the trimmed border
- fold exclusion, including the D2 fold normalisation
- `identical`
- the gate's indifference to seeds 1–4 and T1-cloudy
- refusal to score early or twice
- trace disagreement handling, including swapped span flags with equal totals
- a crash after scoring (in cell AP or in the trace of a new map), which leaves `score_raw.json` and the marker and prints no new count
- every imported `subgrid` module, including imports inside functions, being in the code hashes
- resume and protocol refusals
- span day counts

**Correction, 26 December 2026.** The statement first recorded here, that no test read archived series, maps, labels or scores, was inaccurate. `test_refuses_until_every_map_exists_and_matches` checked that the archived A0 maps existed under `runs/`, so it failed without them. It now uses temporary files under a temporary root. The Stage 2 tests read no file under `runs/`. They use synthetic arrays and temporary files, and they read the repository's `subgrid` source to compute and check the code hashes.

**Review changes, 26 December 2026.** The review of `e0470cb` found no leakage or logic errors and accepted deviations 1–5. Four changes followed: `score_raw.json` before any new trace, span-by-span trace agreement, three missing code modules (`linear_v4_data`, `corridor_ml`, `corridor_ml_v3`) and the portable refusal test. `.venv/bin/python -B -m unittest discover -s tests` passed 186 tests (35 for Stage 2). It passed both in this checkout and in a fresh clone in a temporary directory without `runs/`.

## Features run, 26 December 2026

The user approved `features` only, under protocol `e71c470fe1af75cd16206e1bd3829b55f5a1ef29deb540201ff50a77c27e1289`. Before the run the protocol file's SHA-256 matched, `git status` was clean and nothing under `subgrid/` or `tests/` differed from `9f52f73`. Command, at `85898ef`, 16:27:18–16:31:04 UTC (226 s):

```sh
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -B -u -m subgrid.temporal_stage2 features --stage runs/temporal-stage2-20261226/stage --out runs/temporal-stage2-20261226/features
```

Exit 0. `result.json` `22cfe8d4bf26c05a4ed9d10ff776fe639f53dcb34f476a1f82476895fdc3a160`. Its recorded file hashes match the files: `window.npz` `80801e2a…`, `median.npz` `44f45688…`, `cloudy.npz` `742d763a…`, `extras.npz` `47e0d467…`, `counts.npz` `12f78105…`. All six arms are feasible.

**Comparison with [Stage 1](Temporal-Stage1.md).** No discrepancy was found.

| Quantity | Stage 1 | This run |
|---|---|---|
| Median valid days per cell, full series | 15–24 training, 17–31 inner | 15–24, 17–31 |
| Partly cloudy subset | 4–9 training, 6–12 inner; lowest 4 in `dev_21` and `dev_24` | 4–9, 6–12; lowest 4 in `dev_21` and `dev_24` only |
| Training area-days by band-valid share (≥ 90% / 20–90% / < 20%) | 188 / 204 / 567 | 188 / 204 / 567 |
| Four-day rule | Met for both series | Met for both (lowest medians 15 and 4) |

**Observations.**
- The D2-window day was 100% band-valid in every area except Pärnu (0.999981). It was never the archived reference day. In 13 areas the reference is from 8 or 10 September 2025. It is outside the window and not among the archived items, so it could not be selected.
- No cell lacked a valid day. Two cells in `dev_04` lacked a partly cloudy valid day. The lowest per-cell full-series counts were 1 in Pärnu and 2 in `dev_05`.
- No partly cloudy day was ≥ 90% valid. Training partly cloudy area-days were 169 at 20–90% and 115 below 20%.
- Class 7 made up 1.8–16.0% of valid cell-days in the full series (Pärnu highest) and 4.4–30.4% in the partly cloudy subset.
- No NDVI denominator was exactly zero. 709 valid cell-days had |NDVI| > 1, in `dev_04` (4), `dev_09` (56), `dev_21` (45), `dev_08` (37), `dev_10` (524) and Pärnu (43). The rules keep them.

`fit` and `score` have not run and need the user's go-ahead.

## Fit run, 26 December 2026

The user approved `fit` only, under protocol `e71c470f…`. Before the run the protocol file's SHA-256 matched `e71c470fe1af75cd16206e1bd3829b55f5a1ef29deb540201ff50a77c27e1289`, `features/result.json` was `22cfe8d4…`, `git status` was clean and nothing under `subgrid/` or `tests/` differed from `9f52f73`. Command, at `6f51b88`, 16:46:41–20:23:03 UTC (12,982 s, 3 h 36 min; the estimate was about 3.3 h):

```sh
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -B -u -m subgrid.temporal_stage2 fit --stage runs/temporal-stage2-20261226/stage --features runs/temporal-stage2-20261226/features --out runs/temporal-stage2-20261226/fits
```

Exit 0 in one session, with both thread variables recorded as 4. `fits.json` `311cc93bf71d407ed7ac5a0891b4679988e0a4a821686ecd6d40c37c4a8d708f`, `complete: true`. It contains 26 jobs and 130 units. All 130 unit files and the 48 merged maps match their recorded hashes.

- **Reproduction.** All ten seed-0 A0 and D2 refits were bit-identical to the archived maps: four folds each against `08a7a794…` and `dced3ff2…`, and the final fit against `482b8a23…` and `8d5a1986…`. The archived files are the ones scored.
- **Samples per fit.** `fold_0` 154,548, `fold_1` 167,885, `fold_2` 168,202, `fold_3` 166,524 and `final` 219,053. These are identical across arms and seeds within each fit, as `jepa_compare.sample_points` fixes them.
- **Columns.** A0 218; D2, D2-window, T1 and T1-cloudy 238; T2 245.
- **Observation.** Every fit stopped at `n_iter` 200, the `max_iter` of `linear_v4.hgb`. The default early stopping never ended a fit before the cap.

`score` has not run and needs the user's go-ahead.
