# Does training on shared corridors strengthen the G1 responses?

**Protocol, revision 1, 30 December 2026. Approved by the user the same day, with D1–D7 as proposed.** Nothing had been fitted or scored at approval. Where the text below says *proposed*, read *approved*.

Follows the [never-found study](Never-Found-Spans.md), whose case note supports "adding line systems with shared corridors to training, before trying a new encoder for G1".

## Question

G1 is training component 1 (`dev_01`, `dev_04`, `dev_05`, `dev_19`). In G1, 131 of 151 eligible spans were never candidates. A0 ranks them above background, but weakly: the median weakest peak is 0.15. The fold-0 model that predicted G1 trained on 34 eligible spans, 4 of them in shared corridors. 112 of G1's spans are shared.

If the fold-0 fit also trains on spent test areas that contain shared corridors, do G1 responses rise? Do they rise more than when the fit adds the same number of positive cells from single-line areas? The control separates *seeing the setting* from *having more training data*.

## What is known

- **Never-found answers for G1.** Q1 image: yes, 0.78 / 0.75. Q2 baseline map: yes, 0.73, in 5 of 5 seeds. Q3 off axis: no, but unstable. By setting, G1 shared gives Q1 yes and Q2 yes.
- **Leaky archived maps.** These maps responded more strongly in G1 areas: the strong share was 1.00 against 0.60 in `dev_05`, and 0.36 against 0.11 in `dev_01`. They had trained on parts of the same system and on more areas. This is consistent with missing training examples but does not show it.
- **Fold 0 is small in every respect.** 154,548 samples from 12 areas. It holds about 10,000 positive cells, 34 eligible spans and 4 shared spans. Folds 1–3 trained on 166–185 eligible spans, 112–116 of them shared. A gain from any added data is therefore likely. That is why the control is needed.
- **Refit noise.** Across A0 seeds 1–4, one arm's span counts varied by 3–7.
- **No unused development area.** Every qualifying Estonian window has been used under the current exclusion. Additions can come only from spent test areas, and any result here is on reused evaluation areas.

## The pool of added areas

WP0 links all 57 areas with OSM snapshots (`split_manifest.json` `e71acba2…`). An area may be added only if its component holds no development area:

- **Excluded, component 1.** `test_v5_03` and `fresh_v7_02` belong to G1 itself.
- **Excluded, component 0.** `test_se_01`, `_04`, `_07`, `_08`, `_10` and `fresh_hv_04` are linked to the outer area `alutaguse`.
- **Excluded, no feature cache.** `test_se_02`, `_03`, `_05`, `_06`, `_09` have no 218-feature cache. They are 5 km² each and hold 22 eligible spans between them.
- **Remaining.** 15 areas of 10 × 10 km, cached in the same 218 features with identical names: `fresh_hv_01`–`03` and `_06`–`_09`, `fresh_v7_01` and `_03`–`_06`, and `test_v5_01`, `_02`, `_04`.

**Label-only counts made while drafting.** These were counted on 30 December, before this draft was written, with `jepa_wp0.eligible_spans` and `never_found.corridor`. They read OSM, the 2025 validity mask and the cached `yP` target. They read no map, fit or score. The same rules reproduce the development counts: 112 shared spans in `dev_01`, `dev_04` and `dev_19`, and 4 in `dev_25`. Stage 0 recomputes everything in code and stops on any difference.

| Area | Eligible ≥110 kV spans | Shared | Ways with spans | Positive cells (`yP`) |
|---|---:|---:|---:|---:|
| `fresh_v7_01` | 138 | 67 | 10 | 14,364 |
| `test_v5_02` | 42 | 19 | 1 | 6,691 |
| `fresh_v7_04` | 43 | 18 | 1 | 3,172 |
| `test_v5_04` | 42 | 12 | 2 | 4,052 |
| `fresh_hv_06`, `fresh_v7_06` | 40, 47 | 1, 1 | 2, 3 | 3,466, 3,352 |
| 9 other areas | 23–66 each, 356 in all | 0 | 1–3 | 3,033–8,868 |

The thresholds in D1 and D2 were chosen after these counts were seen. No model output on G1 has been seen under any added-area fit.

## The arms

All arms keep the P_v4 recipe of the [refit](PV4-Refit.md): 218 features, the broad v3 power target, all positives, `linear_v4.hgb(seed)`, and seeds 0–4 for both sample and model as in Stage 2. Only the fit areas change.

| Arm | Fold-0 fit areas | Added positives | Added eligible spans (shared) |
|---|---|---:|---:|
| A0 | The 12 fold-0 areas; archived maps, seeds 0–4 | 0 | 0 |
| S, shared | The 12 + `fresh_v7_01`, `fresh_v7_04`, `test_v5_02`, `test_v5_04` | 28,279 | 265 (116) |
| U, single control | The 12 + `fresh_hv_02`, `_03`, `_07`, `_08`, `fresh_v7_03`, `_05`, `test_v5_01` | 28,341 | 278 (0) |
| S−*k* | S without added area *k*, for each of the 4 | | |

**D1, which areas are shared.**
- *Proposed.* S takes every pool area with at least 10 shared eligible spans. U draws only from areas with none. `fresh_hv_06` and `fresh_v7_06`, with one shared span each, enter neither arm.
- *Alternative.* Put every area with any shared span in S. That adds two areas with almost no shared spans.

**D2, matching the control.**
- *Proposed.* U is the subset of the nine single-line areas whose total positive cells are closest to S's. Ties go to fewer areas, then to the first sorted list. This gives the seven areas above, 62 cells from S, with 13 more eligible spans.
- *Proposed.* Each arm adds the same 48,000 negatives in total, divided equally among its areas: 12,000 per area in S, 6,857 per area in U. The 12 development areas keep 12,000 each. Without this, U would add 84,000 negatives to S's 48,000.
- *Alternative.* Keep 12,000 negatives per added area and report the imbalance.

**D3, whole areas.**
- *Proposed.* Use each added area whole, with the same per-area sampling rule. No crop is chosen around the shared spans.
- *Note.* An added area is 19 times the size of a development area, so its negatives are sampled far more sparsely.

## Measures

**Spans.** The 151 G1 spans, as 112 shared and 39 single by the never-found setting rule. The 131 never-found spans are reported, but never decide, because they were selected for weak results in these maps.

**Peak.** The never-found Q2 quantity is the weakest of three peaks, at both supports and the midpoint. Each peak is `ridge_response.position_peaks` over a 40 m disc, on the fold-0 map of an arm and seed.

**Primary, per seed *s*.** *d*ₛ(X − Y) is the median over the 112 shared spans of the paired difference peak_X − peak_Y. *D* is the mean of the five *d*ₛ.

**Secondary**, each arm and seed:

- the same differences on the 39 single spans and on the 131 never-found spans;
- the share of spans with all three positions ≥ 0.4, and ≥ 0.6;
- the never-found Q2 AUC against the frozen background copies (`freeze.json` `9a52c1b4…`);
- G1 candidates and spans shortlisted at the primary stop, from `jepa_compare.score_map` unchanged. The budget applies per area, so only component 1 changes, and the other areas keep their A0 maps;
- off-power km and bridges in the G1 shortlist.

**Inner validation, harm check.** The final fit on the 16 training areas, plus S or U, predicts the eight inner areas. The check counts inner spans shortlisted and candidates, per seed, against A0 (`482b8a23…` and seeds 1–4 from Stage 2).

## Decision

**D4. The readings are fixed in advance. The first that applies is recorded.**

| Reading | Conditions (*proposed*) |
|---|---|
| **1. Setting effect** | *D*(S − U) ≥ +0.10; *d*ₛ(S − U) > 0 in at least 4 of 5 seeds; *D*(S−*k* − U) ≥ +0.05 for each *k*; and *D*(S − A0) ≥ +0.10 |
| **2. Amount, not setting** | *D*(U − A0) ≥ +0.10 in at least 4 of 5 seeds, and *D*(S − U) < +0.05 |
| **3. Training coverage weakened** | *D*(S − A0) < +0.05 and *D*(U − A0) < +0.05 |
| **4. Unclear** | Anything else |

- Reading 1 is qualified as *specific to the setting* if *D*(S − U) on the 39 single spans is at least 0.05 below the shared value, and *general* otherwise.
- Reading 3 is the case named in the case note's "What would change this conclusion".
- The scale is calibrated against the never-found medians. The weakest peak is 0.15 for never-found G1 spans, 0.63 for found ones, and extraction starts at 0.4. A shift of 0.10 is about a fifth of the gap.

**D5, what would justify changing the training set.** The change is recommended for a test on new areas only if reading 1 or 2 holds and all of these do:

1. G1 spans shortlisted, summed over seeds 0–4, are at least +10 above A0. For reading 1 they are also at least +5 above U.
2. The inner shortlisted sum for the recommended arm is at least A0's.
3. Off-power km in the G1 shortlist rises by no more than 25%.

A recommendation names the arm the data support: S under reading 1, S and U together under reading 2. It is not a result: all evaluation areas here are reused.

## Stages

```mermaid
flowchart TD
  A["0. Build and check<br/>pool, arms, labels; reproduce A0 fold 0 and final fit"] --> B{"User approves<br/>freeze"}
  B --> C["1. Fit and measure, once<br/>S, U, S−k on fold 0; S, U on the final fit; seeds 0-4"]
  C --> D["Reading 1-4, and D5"]
  D -->|D5 not met| E["Stop. Record"]
  D -->|D5 met| F["2. Test on new areas<br/>separate protocol"]
```

### Stage 0: build and check

- **Code and tests.**
  - A new module that loads added areas from their own caches and adds them to a fit's areas, with the D2 negative rule.
  - Unit tests on synthetic items check: the negative split; that no added area can be predicted or scored; the subset rule in D2; the reading rules in D4, each condition failing on its own; and the D5 rule.
- **Pool checks. Stop on any failure.**
  - The WP0 components and exclusions recompute as above.
  - Each added area's span, shared-span and positive counts recompute as in the table.
  - The feature names equal the development caches'. No feature column is entirely missing in an added area.
  - `yP` in each added cache equals the v3 target recomputed from that area's OSM snapshot.
  - No added area intersects, within 1 km, any training, inner or outer area.
- **Reproduction.** With no added areas, the new code must give the seed-0 fold-0 unit (`fca781bc…`) and the inner map (`482b8a23…`) bit-identically.
- **Descriptive, read before the freeze.** Per-feature medians of the added areas against the 12 fold-0 areas. These are reported as a check of distribution shift, with no stop rule. They read no G1 map.
- **Data.** Open no outer map, and fit nothing on the pool beyond the reproduction.

### Stage 1: fit and measure, once

- **Fits.**
  - Fold 0: S and U, seeds 0–4, 10 fits.
  - Fold 0: S−*k*, 4 × 5 = 20 fits.
  - Final fit: S and U, seeds 0–4, 10 fits.
  - 40 fits in all. Fold-0 fits have about 230,000 samples, so the estimate is 1.5–2 hours.
- **Order.** Save every map with its hash. Then save the raw peaks and `score_map` results for every arm and seed. Only then compute any difference or reading.
- **D6, scope.**
  - *Proposed.* Fold 0 and the final fit only. Folds 1–3 already train on G1's shared spans, so adding areas there asks a different question.
  - *Proposed.* S−*k* only for S. U's stability is read from seed agreement.

### Stage 2: new areas

A test of any recommended training set needs areas never used for development or testing. Every qualifying Estonian window has been used under the current exclusion, so this needs a new geography or a changed exclusion rule. That choice, open since the [chain protocol](Chain-Significance.md#stage-3-new-areas), belongs to a separate protocol.

## Running once

- Freeze the code, this file, the input hashes, the pool record and the reproduction before Stage 1.
- Stage 1 creates its marker with an exclusive file operation. A second run is refused.
- **D7.** The user approves the freeze, Stage 1 and any test as separate steps. *Proposed*, as for earlier studies.

## Expectation, recorded in advance

Fold 0 is small, so S − A0 is likely positive on G1. U adds as many positives from single lines and may help almost as much, so *D*(S − U) may fall below +0.10. The likeliest readings are 1 qualified as *general*, or 2. Reading 3 would be a surprise.

## Limits

- **Reused areas.** G1 and inner have been examined many times. The result can direct the next step, but cannot show that a training set improves detection.
- **One cluster.** G1 is one linked cluster, so its 151 spans are not independent.
- **One dominant area.** `fresh_v7_01` supplies 67 of S's 116 shared spans and half its positives. Its 10 ways may converge on a substation rather than run in parallel. S−*k* shows whether the reading depends on it, but cannot say why.
- **Corridor rule.** The setting rule disagreed with the orthophoto at 5 of 20 sampled development spans. The pool's shared spans have not been checked on imagery.
- **Different acquisitions.** The pool caches were built later, for the v6 and v7 tests, from 10 × 10 km acquisitions. Any shift in their feature distributions enters both S and U, but may not do so equally.
- **More than the setting differs.** Matching on positives and negatives does not match line density, land cover or voltage. U has more areas and ways than S.
- **Weak reference.** OSM is the only reference, and the peak measure ranks responses rather than detecting lines.

## Outputs

`runs/shared-corridor-training-<date>/` holds the pool record, the reproduction check, the freeze record, every map with its hash, raw peaks and `score_map` results, and the readings. Record each run here. Add a case note to the research vault only after the user has reviewed the result.

## Stage 0 run, 30 December 2026

The user approved revision 1 (`5250051b…`, merged at `ac4d20a`) and asked for Stage 0.

**Code.** [`subgrid/shared_training.py`](../subgrid/shared_training.py) and its [tests](../tests/test_shared_training.py). The module has four commands. `pool` and `reproduce` are Stage 0. `freeze` and `run` are Stage 1, built but not run. The 16 new tests use synthetic data and check:

- the negative split;
- that development rows are unchanged when added areas follow them, and equal `jepa_compare.sample_points`;
- that split cached features read like the concatenated array;
- that an added area cannot be predicted;
- the D2 subset rule and its ties, and that the protocol's arms follow from the drafting counts;
- the disc peaks with an offset, and the seed medians;
- each condition of reading 1 failing on its own, readings 2–4 and the qualifier;
- each D5 condition failing on its own;
- the 40 jobs, and the summary end to end.

All 270 tests passed.

**Pool.** 16:20:15–16:27:05 UTC, exit 0. `pool.json` `150c552ad66decc9a5adbe597a45b982eaea47a4357f9daacb4a4d97f549412a`.

```sh
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
.venv/bin/python -B -u -m subgrid.shared_training pool --out runs/shared-corridor-training-20261230/pool
```

Every check passed:

- The components recomputed from the 57 areas equal WP0's.
- The exclusions and the 15-area pool are as stated in the protocol.
- Every count in the pool table recomputed exactly.
- The feature names equal `dev_01`'s, and no column is entirely missing in any added area.
- `yP` equals the v3 target recomputed from each area's OSM snapshot (`corridor_ml_v3.labels_for_aoi`) in all 15 areas.
- No added area lies within 1 km of a development area.

S and U are as in the protocol, with 28,279 and 28,341 positives.

**Feature shift, descriptive.** This is the per-feature (area median − pooled fold-0 median) ÷ pooled fold-0 IQR, over valid cells:

- **Median absolute shift.** 0.03–0.23 in the 15 added areas. 0.04–0.11 in the 12 fold-0 areas, and 0.07–0.17 in the four G1 areas.
- **Largest single shift.** `fresh_v7_04`, an S area, with −3.3 in `my_NDRE_2025_minus_med` (4 features beyond 1). In the development areas the largest is 1.4, in `dev_04`. The same feature is the largest shift in six added areas, all negative.

No stop rule applies.

**Reproduction.** 16:27:18–16:31:32 UTC, exit 0. `reproduce.json` `622d8aa71bd01656105b183ca655e4f547a5f0f75d674ead9cc8d469233c15df`.

```sh
.venv/bin/python -B -u -m subgrid.shared_training reproduce --pool runs/shared-corridor-training-20261230/pool --out runs/shared-corridor-training-20261230/reproduce
```

- **Fits.** With no added areas, the new fit path gave the archived seed-0 maps bit-identically. Fold 0 matched `08a7a794…` for G1 (154,548 samples, 10,548 positives), and the final fit matched `482b8a23…` (219,053 samples, 27,053 positives).
- **Development rows.** For all 40 planned fits, the development rows equal `jepa_compare.sample_points` for that seed. S and U each add 48,000 negatives.
- **Peaks.** For seeds 0–4, the disc peaks of the 151 G1 spans and their 508 kept copies equal the never-found `raw.json` (`9b296e86…`).
- **Flags.** Candidate and shortlist flags for G1 and inner equal the Stage 2 flags.

A0 G1 candidates / shortlisted were 8 / 7, 6 / 2, 5 / 4, 5 / 3 and 4 / 1 for seeds 0–4, summed 28 / 17. Inner matched the earlier records. No fit with an added area ran. No outer map was opened.

**How the code reads the protocol's wording.** These are for the user to confirm before the freeze:

1. **U's negatives.** 48,000 ÷ 7 is not whole, so the first sorted area takes 6,858 and the others 6,857. The total is exactly 48,000.
2. **S−*k*.** It keeps 12,000 negatives per remaining area, 36,000 in all, as "S without added area *k*". It does not re-divide 48,000.
3. **Reading 2.** "*D*(U − A0) ≥ +0.10 in at least 4 of 5 seeds" is read like reading 1: *D* ≥ +0.10, and *d*ₛ > 0 in at least 4 seeds.
4. **D5 under reading 2.** S and U together are not fitted, so S and U must each meet conditions 1–3, without the comparison against U.

**Next.** The freeze, which needs the user's approval (D7). This record changes the protocol file, so `freeze` will record it as no longer equal to the approved hash. The text above this section is unchanged.

## Freeze and Stage 1 run, 30 December 2026

The user confirmed the four readings above and approved the freeze and one Stage 1 run.

**Freeze.** 17:21:41–17:22:52 UTC, exit 0, source `c08d6fb`. `freeze.json` `888f8c981f81e600cd4f214546d3224d8aff4123f77088e6f734846e3e43899d`, 124 input hashes. The protocol is recorded as no longer equal to the approved hash, because of the appended Stage 0 record.

```sh
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
.venv/bin/python -B -u -m subgrid.shared_training freeze --pool runs/shared-corridor-training-20261230/pool --reproduce runs/shared-corridor-training-20261230/reproduce --out runs/shared-corridor-training-20261230/freeze
```

**Run, once.** 17:23:02–18:09:58 UTC, exit 0, log `runs/shared-corridor-training-20261230-run.log`. The marker records the start at 17:23:08 from that freeze. All 40 fits ran. `raw.json` `7ea16536…` was saved before the summary. `fits.json` `fe80dec6…`, `summary.json` `5cbd9c34…`, `result.json` `89133ca3…`.

```sh
.venv/bin/python -B -u -m subgrid.shared_training run --freeze runs/shared-corridor-training-20261230/freeze --out runs/shared-corridor-training-20261230/run
```

### Reading (D4): 4, unclear

Medians of paired weakest-peak differences on the 112 shared G1 spans, seeds 0–4:

| Difference | Per seed | *D* | Condition |
|---|---|---:|---|
| S − U | 0.095, 0.086, 0.063, 0.071, 0.085 | **0.080** | Reading 1 needs ≥ 0.10; reading 2 needs < 0.05 |
| S − A0 | 0.221, 0.207, 0.207, 0.213, 0.210 | 0.212 | Reading 1 needs ≥ 0.10: met |
| U − A0 | 0.119, 0.120, 0.137, 0.117, 0.116 | 0.122 | Reading 2 needs ≥ 0.10, positive in ≥ 4 seeds: met |
| S−*k* − U, without `fresh_v7_01` | 0.025, 0.031, 0.000, 0.004, 0.013 | **0.015** | Reading 1 needs ≥ 0.05 for each *k* |
| without `fresh_v7_04` | | 0.070 | |
| without `test_v5_02` | | **0.022** | |
| without `test_v5_04` | | 0.074 | |
| S − U, 39 single spans | 0.137, 0.107, 0.083, 0.061, 0.052 | 0.088 | |

- Reading 1 fails on S − U and on the omission rule.
- Reading 2 fails because S − U is not below 0.05.
- Reading 3 fails because both arms raise G1 responses.

Under D5, no change to the training set is recommended, and Stage 2 does not start.

### Descriptive, from the saved outputs

**Responses.** G1 spans with all three positions ≥ 0.4, per seed, as A0 / S / U:

| Spans | A0 | S | U |
|---|---|---|---|
| 112 shared | 14–19 | 65–67 | 34–45 |
| 39 single | 16–19 | 36–37 | 28–30 |
| 131 never found | 14–21 | 83–85 | 46–53 |

Q2 AUC on the never-found spans was 0.71–0.73 for A0, 0.82–0.83 for S and 0.75 for U.

**Routes.** Summed over seeds 0–4, the frozen extraction and budget gave:

| Arm | G1 candidates | G1 shortlisted | Inner candidates | Inner shortlisted | Off-power km in the G1 shortlist |
|---|---:|---:|---:|---:|---:|
| A0 | 28 | 17 | 66 | 53 | 24.7 |
| S | 41 | **15** | 75 | 50 | 38.9 |
| U | 47 | 21 | 102 | **71** | 33.6 |
| S−*k*, *k* = `fresh_v7_01` / `_04` / `test_v5_02` / `_04` | 49 / 54 / 49 / 57 | 23 / 34 / 32 / 32 | | | 28.5 / 32.7 / 27.5 / 30.1 |

### Interpretation

- **More training positives strengthen the G1 responses.** *Observation.* Both added sets raise the weakest peak in every seed. U, with no shared spans, raises it by 0.12, and the share of never-found spans reaching 0.4 at all three positions rises from about 14% to 39% (means over seeds). The low response of the fold-0 model was due, at least in part, to a small training set.
- **The extra gain from shared corridors is not shown.** *Observation.* S adds 0.08 over U. That is below the threshold, and it falls to 0.015 and 0.022 without `fresh_v7_01` or `test_v5_02`. The gain is as large on single spans (0.088) as on shared ones (0.080), so it is not specific to the setting. *Hypothesis.* Something in those two areas other than parallel lines helps, such as line density, land cover or the large number of positives in `fresh_v7_01`.
- **Stronger responses did not become shortlisted routes.** *Observation.* S raised responses most, yet shortlisted fewer G1 spans than A0 (15 against 17) and added 57% more off-power length. Each S−*k* fit shortlisted more than full S. U shortlisted 4 more in G1 and 18 more in inner. *Interpretation.* Stronger maps also raise responses away from mapped lines, and these compete for the fixed budget. Together with the [chain screen](Chain-Significance.md#freeze-and-stage-1-screen-30-december-2026), this suggests that extraction and ranking, not response strength alone, now limit route recovery.

### Limits

- The areas are reused development areas, and G1 is one linked cluster.
- The inner gain of U is a secondary measure and was not part of any reading. It needs a test on new areas before any use.
- The S−*k* shortlist figures were not planned comparisons.
- The feature shift in `fresh_v7_04` and the other added areas is not controlled.
- OSM is the only reference.
