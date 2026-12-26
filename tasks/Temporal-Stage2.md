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
