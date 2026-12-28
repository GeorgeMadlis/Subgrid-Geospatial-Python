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
  - **Correction, 28 December 2026.** 12 of the 24 training and inner areas have a September reference date, not 13: 7 training (`dev_02`, `dev_06`, `dev_11`, `dev_15`, `dev_18`, `dev_27` on 8 September; `dev_12` on 10 September) and 5 inner (`dev_08`, `dev_23`, `dev_26` on 8 September; `dev_10`, Pärnu on 10 September). Checked against the `layers.sentinel2.acquisition_datetime` in each area's source manifest, whose `s2.tif` matched its hash in the WP0 manifest `e71acba2…`, and against `reference_item` in the Stage 1 masks manifest. The two sources agree. The outer area `alutaguse` (10 September) is not in this screen.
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

## Score run, 28 December 2026

The user approved one `score` run under protocol `e71c470f…`, provided every pre-scoring check passed, and asked for no edit under `subgrid/` or `tests/`. This record reports results without interpretation. No setting was tuned and no arm was added.

**Codex's findings, added 28 December 2026.** Codex reviewed `9f52f73` and concluded "not ready". It did not have access to the real files under `runs/`. Each finding and how it was handled:

| Severity | Finding | Handling |
|---|---|---|
| High | The MOSS files were not pinned. | Handled. All 48 matched the Stage 0 manifest before (A4) and after (C1) scoring. |
| High | Two score runs could start together. | Handled. The `score.lock` directory was created first and only one run was started. |
| High | Unit or merged maps could be replaced. | Handled. The merged maps were compared with their units (A5), and the 182 map hashes were unchanged after scoring (C2). |
| Medium | The D2 inputs could change after the freeze. | Seeds 1–4 used the same D2 inputs as seed 0 in one fit session (A6), and the seed-0 D2 refits were bit-identical to the archived maps (A5). |
| Medium | Predictions outside the finite-MOSS area can affect nearby lines. | No effect here. No valid P_v4 cell lacked a MOSS value (A7). |
| Low | "Unbridged" ignores gaps joined during extraction. | Limitation. It excludes only gaps joined in the second linking step (D6). |
| Low | An area with no partly cloudy dates would crash. | Did not occur. Every area had partly cloudy dates. |
| Low | Some direct paired differences are missing. | They are in the score record (`score.json`). |

The checks in parts A and C below were run as the approval specified. The two check scripts were copied unchanged on 28 December 2026 to `runs/temporal-stage2-20261226/checks/` (`prescore_check.py` `72c921d720217d7c3179092ebd4e5990d0886607017c6d4fbf6c1f3dee986984`, `postscore_check.py` `6fedb840cfe97bae2ca87ff4ffaba14b8bb69bba75bcb831664d5e0ec207fc20`, both matching the prefixes below). `runs/` is not tracked by Git, so the copies are local and these hashes are the record.

### A. Checks before scoring

`.venv/bin/python -B -I prescore_check.py <repo>`, a read-only script outside the repository (SHA-256 `72c921d7…`). Its only write was `runs/temporal-stage2-20261226/prescore_check.json` (`f1566f3a…`), which records each result and the SHA-256 of all 258 files read. It extracts no lines and computes no coverage. Every check passed.

1. `stage/protocol.json` `e71c470f…`, `features/result.json` `22cfe8d4…` and `fits/fits.json` `311cc93b…` matched.
2. `git status` was clean at `9c66d2b`. `subgrid/` and `tests/` were identical to `9f52f73` in HEAD and in the working tree. Python 3.11.8, numpy 2.4.6, scikit-learn 1.9.1, shapely 2.2.0 and rasterio 1.3.10 matched `protocol.json`.
3. `fits/SCORED`, `score/` and `score.lock` did not exist. No `temporal_stage2` process was running.
4. `runs/jepa-stage0-20261226/manifest.json` was `8a5889a8…`. All 48 MOSS files for the 24 training and inner areas (`inference.json` and `moss_p10_max.tif`) were listed in its `inputs_sha256` and matched. Each tif also matched its `inference.json` output entry.
5. All 130 unit files matched `fits.json`, and the units directory held no other file. The 48 merged maps matched their hashes. Each one equalled its units exactly in shape, dtype, NaN mask and values, with no missing, extra or duplicated area. The seed-0 A0 and D2 units equalled the four archived maps (`08a7a794…`, `482b8a23…`, `dced3ff2…`, `8d5a1986…`), whose hashes matched.
6. `fits.json` records one session (started 2026-12-26 16:46:55 UTC at `6f51b88`, both thread variables 4), `complete: true`.
7. Descriptive. No cell that is valid in the linear-v4 cache mask (the P_v4 footprint read by `jepa_stage0.area_inputs`) lacks a finite MOSS value, in any of the 24 areas. Valid cells: 52,266 per area, except `dev_05` (52,242) and `dev_21` (52,262); 836,228 training and 418,128 inner in total. The tifs are float32 with nodata NaN, values 0–1 and no NaN cell in the four checked.

### B. Score

`mkdir runs/temporal-stage2-20261226/score.lock` succeeded. Command, at `9c66d2b`, 12:36:25–12:39:03 UTC (158 s):

```sh
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -B -u -m subgrid.temporal_stage2 score --stage runs/temporal-stage2-20261226/stage --features runs/temporal-stage2-20261226/features --fits runs/temporal-stage2-20261226/fits --out runs/temporal-stage2-20261226/score
```

Exit 0, log `runs/temporal-stage2-20261226-score.log`. It first printed `released counts reproduced and traced {'train': {'A0_s0': (21, 19)}, 'inner_val': {'A0_s0': (15, 11), 'D2_s0': (14, 14)}}`. The marker `fits/SCORED` was written at 12:36:31 UTC and the lock remains, as instructed. Outputs: `score.json` `8f7bb961…`, `score_raw.json` `6426c7ca…`, `spans.csv` `079b3eb8…`, `trace_spans.csv` `babcd65c…`. There was no trace disagreement.

### C. Checks after scoring

`postscore_check.py` (`6fedb840…`, outside the repository, read-only) wrote `postscore_check.json` (`c9da50e4…`). All three checks passed, so the gate is verified.

1. All 48 MOSS hashes in `score.json` `inputs_sha256` match the Stage 0 manifest.
2. All 182 map files (130 units, 48 merged and 4 archived) have the same hashes as in part A.
3. The counts recomputed from `spans.csv` match `score.json` for all 52 maps (26 per partition): the seven count keys and the long, short and outside-component-1 counts, each from 185 or 62 rows. The three output hashes recorded in `score.json` match the files.

### D. Results

Training is 185 eligible spans (64 long, 121 short; 34 outside component 1). Inner validation is 62 spans (all short; none in component 1).

**1. Gate.** Printed exactly:

```
gate complete []
train {'A0': [21, 19], 'D2': [21, 18], 'D2-window': [19, 16], 'T1': [19, 17], 'T2': [18, 18]}
inner_val {'A0': [15, 11], 'D2': [14, 14], 'D2-window': [11, 10], 'T1': [18, 15], 'T2': [10, 9]}
```

Thresholds in `score.json` (candidates / shortlisted): training 22 / 20, inner 16 / 15. Advancing arms: none. Status `complete`.

**2. Seed-0 arms.** Candidates / shortlisted (primary stop, 40 m).

| Arm | Training | Inner |
|---|---|---|
| A0 | 21 / 19 | 15 / 11 |
| D2 | 21 / 18 | 14 / 14 |
| D2-window | 19 / 16 | 11 / 10 |
| T1 | 19 / 17 | 18 / 15 |
| T2 | 18 / 18 | 10 / 9 |
| T1-cloudy (descriptive) | 20 / 17 | 20 / 15 |

**3. Paired differences, seed 0.** Difference (+gains / −losses), candidates then shortlisted.

| Pair | Training candidates | Training shortlisted | Inner candidates | Inner shortlisted |
|---|---|---|---|---|
| T1 − A0 | −2 (+3/−5) | −2 (+4/−6) | +3 (+5/−2) | +4 (+8/−4) |
| T1 − D2 | −2 (+3/−5) | −1 (+3/−4) | +4 (+4/−0) | +1 (+4/−3) |
| T1 − D2-window | 0 (+2/−2) | +1 (+5/−4) | +7 (+7/−0) | +5 (+8/−3) |
| T2 − A0 | −3 (+3/−6) | −1 (+5/−6) | −5 (+0/−5) | −2 (+0/−2) |
| T2 − D2 | −3 (+2/−5) | 0 (+4/−4) | −4 (+0/−4) | −5 (+0/−5) |
| T2 − D2-window | −1 (+2/−3) | +2 (+4/−2) | −1 (+0/−1) | −1 (+0/−1) |

**4. Subsets.** Without component 1 (training, 34 spans) and by run length, candidates / shortlisted. Inner validation has no component-1 or long spans, so its "without component 1" and "short" values equal the totals above.

| Pair | Training without component 1 | Training long (64) | Training short (121) | Inner short (62) |
|---|---|---|---|---|
| T1 − A0 | +2 / +2 | −2 / −2 | 0 / 0 | +3 / +4 |
| T1 − D2 | 0 / +1 | −2 / −2 | 0 / +1 | +4 / +1 |
| T1 − D2-window | +1 / +1 | +1 / +3 | −1 / −2 | +7 / +5 |
| T2 − A0 | +1 / +2 | −2 / −2 | −1 / +1 | −5 / −2 |
| T2 − D2 | −1 / +1 | −2 / −2 | −1 / +2 | −4 / −5 |
| T2 − D2-window | 0 / +1 | +1 / +3 | −2 / −1 | −1 / −1 |

Seed-0 totals without component 1 (training, candidates / shortlisted): A0 13/12, D2 15/13, D2-window 14/13, T1 15/14, T2 14/14, T1-cloudy 14/12. By run length (training long; training short): A0 10/10; 11/9. D2 10/10; 11/8. D2-window 7/5; 12/11. T1 8/8; 11/9. T2 8/8; 10/10. T1-cloudy 8/8; 12/9.

Paired differences with each system omitted, candidates; shortlisted. Training systems S0–S14:

| Pair | Candidates, omitting S0 … S14 | Shortlisted, omitting S0 … S14 |
|---|---|---|
| T1 − A0 | −2 −1 −2 −1 −2 −2 −2 0 −2 −2 −1 −4 −2 −3 −2 | −2 −1 −2 −1 −2 −2 −2 0 −2 −2 −2 −4 −1 −3 −2 |
| T1 − D2 | −2 −1 −2 −1 −2 −2 −2 −2 −2 −2 −4 −2 −1 −1 −2 | −1 0 −1 0 −1 −1 −1 −1 −1 −1 −4 −1 +1 −1 −1 |
| T1 − D2-window | 0 0 0 +1 0 0 0 0 0 0 0 −2 +1 0 0 | +1 +1 +1 +2 +1 +1 +2 −1 +1 +1 0 −1 +3 +1 +1 |
| T2 − A0 | −3 −2 −3 −3 −3 −3 −3 0 −3 −3 −1 −5 −3 −4 −3 | −1 0 −1 −1 −1 −1 −2 +2 −1 −1 0 −3 −1 −2 −1 |
| T2 − D2 | −3 −2 −3 −3 −3 −3 −3 −2 −3 −3 −4 −3 −2 −2 −3 | 0 +1 0 0 0 0 −1 +1 0 0 −2 0 +1 0 0 |
| T2 − D2-window | −1 −1 −1 −1 −1 −1 −1 0 −1 −1 0 −3 0 −1 −1 | +2 +2 +2 +2 +2 +2 +2 +1 +2 +2 +2 0 +3 +2 +2 |

Inner systems S0–S3:

| Pair | Candidates, omitting S0 … S3 | Shortlisted, omitting S0 … S3 |
|---|---|---|
| T1 − A0 | +3 +3 +3 0 | +3 +4 +4 +1 |
| T1 − D2 | +3 +4 +4 +1 | 0 +3 +1 −1 |
| T1 − D2-window | +6 +6 +7 +2 | +4 +5 +5 +1 |
| T2 − A0 | −4 −4 −4 −3 | −2 −2 −1 −1 |
| T2 − D2 | −4 −3 −3 −2 | −5 −3 −4 −3 |
| T2 − D2-window | −1 −1 0 −1 | −1 −1 0 −1 |

Seed-0 shortlisted hits by system. Training, non-zero systems only: A0 S1 1, S3 1, S7 5, S10 7, S11 3, S12 1, S13 1. D2 S1 1, S3 1, S7 3, S10 4, S11 5, S12 2, S13 2. D2-window S3 1, S6 1, S7 1, S10 6, S11 3, S12 2, S13 2. T1 S7 3, S10 7, S11 5, S13 2. T2 S3 1, S6 1, S7 2, S10 6, S11 5, S12 1, S13 2. T1-cloudy S3 1, S6 1, S7 3, S10 5, S11 4, S13 3. Inner S0/S1/S2/S3: A0 0/6/3/2, D2 0/8/3/3, D2-window 0/6/3/1, T1 1/6/3/5, T2 0/6/2/1, T1-cloudy 0/7/3/5.

**5. Seeds 0–4.** Descriptive; seeds 1–4 do not enter the gate. Counts are listed by seed 0, 1, 2, 3, 4.

| Arm | Training candidates | Training shortlisted | Inner candidates | Inner shortlisted |
|---|---|---|---|---|
| A0 | 21 19 16 18 19 | 19 14 14 14 15 | 15 15 12 11 13 | 11 12 10 7 13 |
| D2 | 21 20 22 21 17 | 18 18 20 19 14 | 14 15 16 19 18 | 14 15 16 19 17 |
| D2-window | 19 23 18 17 19 | 16 19 16 15 18 | 11 10 14 13 10 | 10 9 10 13 8 |
| T1 | 19 19 19 21 15 | 17 15 17 19 12 | 18 14 19 17 12 | 15 13 13 12 10 |
| T2 | 18 20 19 21 20 | 18 16 15 17 19 | 10 13 15 16 15 | 9 12 10 11 13 |

| Same-seed difference | Training candidates | Training shortlisted | Inner candidates | Inner shortlisted |
|---|---|---|---|---|
| T1 − A0 | −2 0 +3 +3 −4 | −2 +1 +3 +5 −3 | +3 −1 +7 +6 −1 | +4 +1 +3 +5 −3 |
| T1 − D2 | −2 −1 −3 0 −2 | −1 −3 −3 0 −2 | +4 −1 +3 −2 −6 | +1 −2 −3 −7 −7 |
| T1 − D2-window | 0 −4 +1 +4 −4 | +1 −4 +1 +4 −6 | +7 +4 +5 +4 +2 | +5 +4 +3 −1 +2 |
| T2 − A0 | −3 +1 +3 +3 +1 | −1 +2 +1 +3 +4 | −5 −2 +3 +5 +2 | −2 0 0 +4 0 |
| T2 − D2 | −3 0 −3 0 +3 | 0 −2 −5 −2 +5 | −4 −2 −1 −3 −3 | −5 −3 −6 −8 −4 |
| T2 − D2-window | −1 −3 +1 +4 +1 | +2 −3 −1 +2 +1 | −1 +3 +1 +3 +5 | −1 +3 0 −2 +5 |

**6. Sensitivities, kilometres and cell AP, seed 0.** Shortlisted hits under the primary stop at 60 m, the primary skip rule, the 0.30485102280199244 budget (stop; skip) and the unbridged count. "Unbridged" counts a span as covered only by the observed fragments of the shortlisted paths, so it excludes only gaps joined in the second linking step. Used and allowed km are for the primary stop. False-join proxy as computed by `score_map`. No shortlist was empty.

| Arm | 60 m | Skip | 0.305 stop | 0.305 skip | Unbridged | Used / allowed km | Off-power km | Candidate km | Paths | False-join proxy | Cell AP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Training** | | | | | | | | | | | |
| A0 | 23 | 20 | 8 | 9 | 15 | 42.14 / 46.60 | 22.74 | 89.90 | 259 | 0 | 0.3429 |
| D2 | 20 | 18 | 14 | 16 | 16 | 42.22 / 46.60 | 23.35 | 83.03 | 249 | 0 | 0.3111 |
| D2-window | 19 | 17 | 11 | 11 | 14 | 42.27 / 46.60 | 24.57 | 86.35 | 258 | 0 | 0.3027 |
| T1 | 18 | 17 | 13 | 13 | 17 | 42.62 / 46.60 | 23.74 | 87.21 | 254 | 1 | 0.3366 |
| T2 | 26 | 18 | 12 | 13 | 17 | 42.69 / 46.60 | 22.89 | 72.62 | 227 | 0 | 0.3256 |
| T1-cloudy | 19 | 17 | 11 | 11 | 15 | 41.46 / 46.60 | 24.21 | 93.86 | 264 | 0 | 0.3538 |
| **Inner** | | | | | | | | | | | |
| A0 | 13 | 11 | 6 | 6 | 9 | 21.00 / 23.30 | 13.91 | 55.62 | 162 | 1 | 0.1797 |
| D2 | 18 | 14 | 11 | 11 | 11 | 21.42 / 23.30 | 14.12 | 48.77 | 155 | 1 | 0.1815 |
| D2-window | 12 | 10 | 0 | 0 | 8 | 21.73 / 23.30 | 14.66 | 50.76 | 142 | 1 | 0.1957 |
| T1 | 19 | 15 | 13 | 13 | 12 | 21.91 / 23.30 | 13.47 | 52.02 | 143 | 2 | 0.1964 |
| T2 | 10 | 10 | 4 | 6 | 9 | 20.93 / 23.30 | 12.76 | 47.00 | 130 | 0 | 0.1380 |
| T1-cloudy | 18 | 16 | 9 | 9 | 10 | 20.56 / 23.30 | 13.33 | 56.69 | 152 | 1 | 0.1792 |

The used / allowed km under the 0.305 budget (stop) are as follows. Training (allowed 25.49): A0 19.14, D2 20.21, D2-window 19.57, T1 19.81, T2 19.77, T1-cloudy 19.53. Inner (allowed 12.75): A0 9.97, D2 10.94, D2-window 9.50, T1 11.50, T2 9.53, T1-cloudy 7.44.

Cell AP is the mean over components with positive cells. Training components 1, 2, 8 and 18 have positives. Inner components 5, 6, 16 and 19 have positives. The per-component values are in `score.json`.

**7. Stage 0 diagnostics** (`jepa_stage0.trace`, each map paired with seed-0 A0 of its partition).

| Arm | Raw any / one | Extracted any / one | Candidate | Shortlisted | Unbridged | Shortlisted wide | Lost at extraction | Lost at shortlist | Gained at link | Candidate gains / losses | Shortlisted gains / losses | Mean axis p50 | Mean max gap (m) | Pieces / km | Near fraction | Aligned near / wide only / missing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Training** | | | | | | | | | | | | | | | | |
| A0 | 42 / 8 | 20 / 15 | 21 | 19 | 15 | 23 | 22 | 2 | 6 | 0 / 0 | 0 / 0 | 0.262 | 159.9 | 8.80 | 0.402 | 0.220 / 0.037 / 0.743 |
| D2 | 44 / 8 | 25 / 17 | 21 | 18 | 16 | 20 | 19 | 3 | 4 | 6 / 6 | 5 / 6 | 0.267 | 157.1 | 10.66 | 0.415 | 0.216 / 0.041 / 0.742 |
| D2-window | 37 / 8 | 20 / 15 | 19 | 16 | 14 | 19 | 17 | 3 | 4 | 2 / 4 | 3 / 6 | 0.251 | 169.4 | 8.63 | 0.369 | 0.204 / 0.040 / 0.757 |
| T1 | 47 / 6 | 25 / 18 | 19 | 17 | 17 | 18 | 22 | 2 | 1 | 3 / 5 | 4 / 6 | 0.269 | 153.7 | 9.65 | 0.425 | 0.224 / 0.039 / 0.737 |
| T2 | 47 / 10 | 19 / 15 | 18 | 18 | 17 | 26 | 28 | 0 | 3 | 3 / 6 | 5 / 6 | 0.270 | 150.8 | 11.42 | 0.436 | 0.226 / 0.037 / 0.737 |
| T1-cloudy | 43 / 11 | 23 / 18 | 20 | 17 | 15 | 19 | 20 | 3 | 2 | 4 / 5 | 5 / 7 | 0.260 | 162.2 | 8.67 | 0.389 | 0.215 / 0.036 / 0.748 |
| **Inner** | | | | | | | | | | | | | | | | |
| A0 | 31 / 7 | 14 / 12 | 15 | 11 | 9 | 13 | 17 | 4 | 3 | 0 / 0 | 0 / 0 | 0.445 | 97.6 | 19.33 | 0.679 | 0.428 / 0.098 / 0.475 |
| D2 | 28 / 7 | 17 / 11 | 14 | 14 | 11 | 18 | 11 | 0 | 3 | 2 / 3 | 4 / 1 | 0.415 | 107.8 | 15.95 | 0.634 | 0.379 / 0.044 / 0.578 |
| D2-window | 34 / 5 | 13 / 8 | 11 | 10 | 8 | 12 | 21 | 1 | 3 | 0 / 4 | 0 / 1 | 0.443 | 94.8 | 19.84 | 0.679 | 0.415 / 0.061 / 0.524 |
| T1 | 30 / 8 | 17 / 14 | 18 | 15 | 12 | 19 | 14 | 3 | 4 | 5 / 2 | 8 / 4 | 0.451 | 79.1 | 18.00 | 0.714 | 0.442 / 0.065 / 0.493 |
| T2 | 34 / 8 | 13 / 10 | 10 | 9 | 9 | 10 | 21 | 1 | 0 | 0 / 5 | 0 / 2 | 0.466 | 79.4 | 18.51 | 0.721 | 0.436 / 0.074 / 0.490 |
| T1-cloudy | 31 / 8 | 19 / 15 | 20 | 15 | 10 | 18 | 13 | 5 | 5 | 7 / 2 | 7 / 3 | 0.453 | 94.1 | 18.41 | 0.691 | 0.466 / 0.080 / 0.454 |

The MOSS cell counts from check A7 are zero in all 24 areas (see part A).

**State.** The run is scored once. `fits/SCORED` and `score.lock` remain. The research vault is unchanged. Nothing under `subgrid/` or `tests/` was edited.

## Interpretation, 28 December 2026

This section is separate from the results above. It is descriptive, and every figure in it was calculated after scoring, from `score/spans.csv` (`079b3eb8…`, 4,810 training and 1,612 inner rows: 26 maps × 185 and 62 spans). No model was run and nothing was tuned or rescored. The seeds measure refit noise (sample and model seed) on the same areas, not uncertainty across places.

- **Gate.** Neither T1 nor T2 meets the gate rule with any of seeds 0–4. For each seed, neither strictly beats the same-seed A0, D2 and D2-window on both measures in both partitions, and neither reaches the thresholds (training 22 / 20, inner 16 / 15).
- **Five-seed means**, candidates / shortlisted:

  | Arm | Training | Inner |
  |---|---|---|
  | A0 | 18.6 / 15.2 | 13.2 / 10.6 |
  | D2 | 20.2 / 17.8 | 16.4 / 16.2 |
  | D2-window | 19.2 / 16.8 | 11.6 / 10.0 |
  | T1 | 18.6 / 16.0 | 16.0 / 12.6 |
  | T2 | 19.6 / 17.0 | 13.8 / 11.0 |

- **Spans never found.** 142 of 185 training spans and 31 of 62 inner spans are candidates in none of the 26 maps.

What this supports:
- The Stage 2 gate was not met, so Stage 3 does not start under this design.
- The screen used per-cell summaries that ignore date order. It does not show that a sequence model or a temporal JEPA is useless.
- Within-season medians and variability gave no consistent gain over one archived near-clear image, on reused development areas.
- D2 did better than D2-window on inner validation (five-seed means 16.4 / 16.2 against 11.6 / 10.0). The image date may matter, but this was not a planned test and there is no established cause.
- Single-seed differences of a few spans are within refit noise. Across seeds 0–4, one arm's count varies by 3–7 spans (largest: training T1 shortlisted 12–19, inner T1 candidates 12–19).
- Open question: why most mapped spans are never candidates in any arm.
