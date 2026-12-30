# Why are most mapped spans never found?

**Protocol, revision 2, 28 December 2026. Nothing below has been measured.** Revision 2 settles the 16 points in Claude Code's plan. It also turns question 4 into a description, for the reason given [there](#four-questions).

Descriptive study of saved maps and images. No model is fitted, and no threshold, filter, linker or ranking is changed. It follows the [Stage 2 result](Temporal-Stage2.md) (`d660327`).

## Question

In Stage 2, 173 of 247 eligible spans were candidates in none of the 26 maps. What stopped them: the image, the model, or the way lines are extracted? Each answer leads to different work.

| Group | Never found | Eligible | Never-found spans come from |
|---|---:|---:|---|
| **G1.** Component 1 (`dev_01`, `dev_04`, `dev_05`, `dev_19`) | 131 | 151 | 11 line systems in one linked cluster |
| **G2.** All other training and inner spans | 42 | 96 | 8 line systems in 7 components |

A *line system* is the `system` label in `spans.csv`, read together with its partition: training S3 and inner S3 are different lines. The systems in G1 are linked, so they are not independent evidence.

Read G1 and G2 separately. A pooled figure would mostly describe one cluster.

## What was known when this was written

- **Group sizes** by component, area, system and run length, from `score/spans.csv` (`079b3eb8…`). No setting, image or response was compared with them.
- **[Stage 0](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/JEPA_Ridge_Diagnostic_Stage_0.md).** For A0 on training folds, 143 of 164 misses lacked a raw ridge branch at one or more positions.
- **[Ridge response](Ridge-Response.md).** In component 1, only 25% of spans had a weakest-position peak of at least 0.4 in A0. The percentile AUC against shifted backgrounds was still 0.77.
- **[Power-HV v6 diagnosis](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/Power_HV_v6_Fresh_Test.md).** `test_v5_03`, which belongs to component 1, has several lines in one clearing about 150 m wide. Responses lay at its edges. `dev_01`, `dev_04` and `dev_19` were said to look similar.
- **[Refit record](PV4-Refit.md).** Fold 0 holds out all of component 1. Its model never saw that system. The archived old folds split components 1 and 5, so those maps leaked, but unevenly. Only `dev_05` and `dev_22` were predicted by a model that had seen most of their own component. For `dev_01`, `dev_04` and `dev_19` the model had seen only the 11 spans of `dev_05`.

**Expectation, recorded in advance.** G1 is mainly shared corridors, with weak or displaced responses and poor transfer to a held-out system. G2 has no single cause.

## Population and inputs

- **Spans.** The 185 training and 62 inner spans from WP0 `e71acba2…`. Never found means `all = 0` in all 26 maps of `spans.csv`. The 74 other spans are the reference group.
- **Baseline maps.** Grouped A0 `08a7a794…` for training and A0 `482b8a23…` for inner validation. Seeds 1–4 of A0 are a stability check only.
- **Archived maps.** `runs/linear-v4/oof/P_v4.npz`, `206491e9…`. Used only for question 4. The file also holds the five outer areas. Read only the 24 allowed keys and hash the whole file.
- **Images.** The archived 2025 scene (`s2.tif`: B02, B03, B04, B08) and the May–August median (`features/median.npz`, `44f45688…`).
- **Context.** ESA WorldCover 2021 (`worldcover.tif`) and the frozen OSM power snapshots.
- **Excluded.** The five outer areas. Load none of their images, labels or maps.

## Steps

```mermaid
flowchart TD
  A["prepare<br/>settings, backgrounds, photo sample<br/>opens no Sentinel-2 band or model map"] --> B{"User checks<br/>maps and 20 photo locations"}
  B -->|Correct or stop| A
  B -->|Approve| C["freeze<br/>commit code and protocol hashes"]
  C --> D["measure once<br/>questions 1 to 4"]
  D --> E["Stability<br/>omit each system, A0 seeds 1 to 4"]
  E --> F["Report by group<br/>no new method chosen"]
```

## Definitions, fixed before measurement

**Positions.** Both supports and the midpoint, as in the frozen scorer.

**Valid cells.** The `valid` array of each P_v4 cache. `prepare` may read that array and nothing else from the cache. `measure` first checks that it equals the finite cells of every map used.

**Beside the span.** Cells or line parts whose projection on the span axis falls between the two supports.

**Setting: corridor.**
- Draw the normal through the midpoint. A neighbour is another mapped `power=line` or `minor_line` that crosses it 15–100 m away and runs within 20° of the span there, ignoring direction. Any voltage counts, unknown included. Cables do not.
- A way crossing within 15 m belongs to the span's own line. Sort the neighbours by offset on each side. Count a new line only when it lies more than 15 m from the last one counted.
- A span with at least one neighbour is *shared*. Otherwise it is *single*. Report the number of neighbours and the offset of the outermost one.
- The *corridor* is the span axis plus the neighbours. To measure distance to it, clip neighbours to the axis extended by 150 m at each end.

**Setting: land cover.**
- *Flank cells* lie beside the span, 60–150 m from the nearest corridor line. Leave out cells within 40 m of any mapped power way.
- The tree share is WorldCover class 10 among flank cells, leaving out nodata (0). Do not limit it to Sentinel-2 valid cells. Average the two sides. If a side has fewer than half its expected cells, use the other and flag the span.
- *Forest* is at least 0.5, *open* is below 0.2 and *mixed* is between, as in `power_span_profiles.context`. Flag a span as *one-sided* if the two sides differ by more than 0.5.

**Backgrounds.**
- Move the span and its neighbours together by ±300, ±400 and ±500 m along the normal.
- Keep a copy if all three span positions are on valid cells and every moved line, beside the span, stays more than 100 m from every mapped power way, cables included.
- One pool per area serves both groups: the copies of **all** its eligible spans, found or not. An area with fewer than 20 copies gives no AUC or background share, and its spans are *not assessed*.
- Report the copies kept per span and per area in `prepare`. If more than a quarter of the never-found spans in G1 or G2 would be not assessed, stop and ask the user before the freeze.

**Within-area AUC.** The probability that a span scores above a background copy *from the same area*, with ties counted as half. Average the areas, weighted by their number of assessed spans in the group.

## Four questions

| | Measure | Yes | No |
|---|---|---|---|
| **1. Is the corridor visible in the image?** | Within-area AUC of the image score | ≥ 0.70 in either image | ≤ 0.60 in both |
| **2. Does the baseline map rank it above background?** | Within-area AUC of the weakest of the three A0 peaks within 40 m | ≥ 0.70 | ≤ 0.60 |
| **3. Is the response beside the line?** | Off-axis share of spans minus that of backgrounds | ≥ 0.20 | ≤ 0.10 |
| **4. Does seeing the same line system in training help?** | Strong-response share by area, archived and refitted | Description only | Description only |

Anything else is *unclear*.

- **Image score (1).**
  - For each band take the median of valid cells within 15 m of the axis, beside the span, minus the median of valid flank cells. The archived scene uses the WP0 validity mask (`jepa_wp1.reflectance`). The seasonal median uses its finite cells.
  - Subtract the median of the same contrast over the area's background pool and divide by 1.4826 × its MAD. Leave out all copies of the scored span, or of the copy's source span. Sum the four squares.
  - The score has no direction, because a corridor may be brighter or darker than its surroundings.
  - Not assessed: fewer than 10 centre or 20 flank cells, fewer than 10 copies left in the pool, or a MAD of zero.
  - *Check:* repeat the AUC with each span compared only with its own copies. Shared and single corridors have different flanks, and the shared pool mixes them. If this changes the answer, call question 1 unclear.
- **Baseline rank (2).** `ridge_response.position_peaks` with a 40 m disc, taking the weakest of the three positions.
- **Off-axis (3).**
  - The outer peak at a position is the highest value among cells 40–150 m away across the axis, on either side, and within 15 m of the normal through that position.
  - A span is off-axis if every position reaches 0.4 in the disc or the outer zone, but not every position reaches it in the disc.
  - Weight the background share by area in the same way as the AUC.
  - At the positions that fail in the disc, report how often the outer peak lies within 40 m of a mapped power way other than the span's own line.
- **Strong response (4).** All three positions reach 0.4 in the disc.
  - Report the share for each of the 14 areas with eligible spans, for all spans and for never-found spans.
  - Put `dev_05` and `dev_22` first. They are the only strongly leaked areas and hold 24 eligible spans, 10 of them never found.
  - No yes or no is given. The leak is too uneven, those spans are too few, and the archived models also trained on more areas. A real test of transfer needs new fits under its own protocol.

**Training coverage, descriptive.** For each of the four folds and the final fit, count the eligible spans in its training areas by corridor and land-cover setting. This shows whether the fold 0 model had seen any shared corridor.

## Reading the answers

Questions 1–3 are answered for the never-found spans of G1 and G2 separately. Several rows can apply. Question 4 supports no action by itself.

| Answers | What it would support |
|---|---|
| 1 no, 2 no | Sentinel-2 at 10 m may not show these lines. No further optical representation, JEPA included, for this setting. Consider laser scanning or radar |
| 1 yes, 2 no | The signal is there but the features or training examples miss it. This is the case where a learned representation could help, tested on new line systems |
| 2 yes | The map holds evidence below the fixed threshold. Study extraction with relative scores, on new areas |
| 3 yes | Lines share a wide corridor. Reconsider the target and score as a corridor, not a centreline |
| 1 yes, and the training folds held few or no spans of that setting | Missing examples are a plausible cause. Test it by adding line systems, before trying a new encoder |

**Stability.** Repeat each answer with every line system omitted in turn, and in G2 also every component. Drop its spans **and** their background copies, then recompute the MAD, the 20-copy test and the weights. An answer that changes in any way, including to unclear, is *unstable*, and no action follows from it. If fewer than ten assessed spans remain, report that the check was not possible. Repeat questions 2 and 3 with A0 seeds 1–4 and report how many of the five seeds agree.

**By setting.** Report each measure for shared and single, and separately for forest, mixed and open. Give an answer only for a setting with at least ten never-found spans from at least two line systems. For the crossed 2 × 3 table give counts only. Show figures, without answers, for the 74 found spans.

## User check before measurement

`prepare` draws one map per area with spans, showing mapped lines, settings and backgrounds over the WorldCover classes. WorldCover is a map product, not a Sentinel-2 band, so `prepare` may open it.

It also lists 20 never-found spans, ten from each group. Shuffle each group's systems with `random.Random(20261228)`, then take one random span from each system in turn until there are ten. Give the midpoint and both supports in EPSG:3301 and WGS84.

The user looks at all three points of each span on a recent Maa- ja Ruumiamet orthophoto and fills in `tasks/never-found-photo-check.csv`, one row per span:

| Column | Values |
|---|---|
| `line_present` | yes / no / unsure |
| `clearing_visible` | yes / no / unsure |
| `several_lines` | yes / no / unsure |
| `photo_year` | year |
| `note` | free text |

If three or more of the ten in a group are *no*, stop and review the reference. If *no* and *unsure* together reach three, the user decides whether to go on. An orthophoto check is not a field check.

## Running once

- `freeze` refuses uncommitted code, an incomplete photo record or a met stop rule. It hashes the code, this file, the `prepare` outputs, the photo record and every input.
- `measure` creates its marker with an exclusive file operation, so two runs cannot start together. The marker lives in the freeze folder.
- It saves the raw values for every span and copy before it computes any answer. It saves all outputs before printing a result.
- After a crash only the user may remove the marker, with a dated note here.

## Limits

- All areas are reused. The study can suggest a cause. It cannot show that a change improves detection.
- G1 is one linked cluster. Its spans are not independent examples.
- Never-found spans were selected for weak results in these maps, so questions 2–4 partly describe that selection. Compare them with the found spans.
- The 26 maps share features, labels and extraction. They are not 26 independent tests.
- Copies of neighbouring spans overlap in place, so the background pool is smaller than its count suggests.
- WorldCover is from 2021 and the images are from 2025. OSM is a weak reference.
- The cut-offs are choices, not measured limits.

## Outputs

`runs/never-found-<date>/` holds the settings, backgrounds, per-span measures, summary, figures and hashes. Record the run here. Add a case note to the research vault only after the user has reviewed the result.

## Prepare run, 30 December 2026

The user asked for `prepare` only. Code at `ae6831b` (`subgrid/never_found.py`, `tests/test_never_found.py`; 238 tests passed in this checkout and in a fresh clone without `runs/`). Before the run `git status` was clean and this file's SHA-256 was `133cf06d3a49f28f40225f45749db1b358f64f167e01596a7aa7ad9aca95d101`, the approved revision 2. Command, finished 09:15:29 UTC (18 s):

```sh
.venv/bin/python -B -m subgrid.never_found prepare --out runs/never-found-20261230/prepare
```

Exit 0. `prepare.json` `ad3cdda94e562d4f45d725fa7c3418f80ecd0447454276db02a32d96b3a0a6e1`; it holds the hashes of every input and output. Full hashes of the inputs pinned above by prefix: `spans.csv` `079b3eb85a6aeab60890b240ef6f5079755c0a9e6a2938432857af5f155b8ad0`, `score.json` `8f7bb96177c2ad8aead35d31aed8764cd61fab701ab61e51ae1b894930724f26`. It read the WP0 manifest `e71acba2…`, the refit record `a4763339…`, the registry `20942bc1…`, and the 14 caches (`valid` only), OSM files and WorldCover rasters. The guard raised nothing: no Sentinel-2 band, feature file or model map was opened.

- **Counts.** As expected: G1 131 never found of 151 eligible, G2 42 of 96. 14 areas.
- **Backgrounds.** 976 copies kept of 1,482 tried (247 spans × 6 offsets), 25–208 per area. No never-found span in G1 or G2 is not assessed, so the stop rule is not met. *Corrected 30 December 2026: this line first said 2,076. `prepare.json` `copies_kept.total`, the sum of `areas.csv` and the `kept` rows of `backgrounds.csv` all give 976. The range and the stop-rule result were right.*

| Never-found spans | G1 (131) | G2 (42) |
|---|---:|---:|
| Shared corridor / single | 100 / 31 | 1 / 41 |
| Forest / mixed / open / not assessed | 72 / 37 / 21 / 1 | 16 / 11 / 15 / 0 |
| Land cover from one side only | 28 | 0 |
| Short / long | 87 / 44 | 37 / 5 |

- **Observation.** Setting and group are nearly the same split: almost all never-found G1 spans share a corridor and almost all G2 spans stand alone. Some cells of the by-setting table will have too few spans for an answer.
- **Photo sample.** 20 locations, ten per group, in `photo_sample.csv`. G1 draws mostly from `dev_19` and `dev_01`, which hold most of its spans.

This record changes this file after `prepare`, so `freeze` will record the protocol as changed since `prepare` and no longer equal to the approved hash. The protocol text above it is unchanged. The user's map review and orthophoto check (`tasks/never-found-photo-check.csv`) come next. `freeze` and `measure` have not run.

## Review of the prepare outputs, 30 December 2026

Claude Code checked a progress review written by Codex against the saved `prepare` outputs. It read only `settings.csv`, `areas.csv`, `backgrounds.csv`, `photo_sample.csv`, `prepare.json` and four figures. It opened no image, feature file or model map and ran no command of `never_found`.

- **Correction.** The background count above was wrong. See the dated note on that line.

**Observation, calculated after `prepare` and not in the protocol: the settings split is mostly a base rate.** Never-found spans by setting, from `settings.csv`:

| Group | Shared | Single |
|---|---:|---:|
| G1 | 100 of 112 (89%) | 31 of 39 (79%) |
| G2 | 1 of 9 (11%) | 41 of 87 (47%) |

- Shared corridors make up 74% of eligible G1 spans and 76% of never-found ones. "100 of 131 never-found G1 spans are shared" mostly says where shared corridors are.
- Within G1, single spans are missed nearly as often as shared ones. In G2, the nine shared spans (one system) were mostly found.
- **Interpretation.** Group and setting stay confounded. Before measurement, these counts give no reason to expect that sharing a corridor by itself explains the misses. Questions 1–3 by setting remain the test. The G2 shared cell (one never-found span) cannot be answered.
- **Map pre-check, not the user's review.** `dev_01`, `dev_13`, `dev_19` and `dev_25` were viewed. Lines within 100 m in one clearing are drawn as shared, and parallel lines further apart as single, as the rule says. Backgrounds lie away from mapped power ways. Many short never-found spans in `dev_01` sit beside a substation, which may be a different setting from a long shared corridor. Each area fills about a third of its figure, because the axes include mapped lines outside the area.
- **Photo record.** `tasks/never-found-photo-check.csv` was copied from the template with the answer columns blank. An added `xgis_link` column opens the Maa- ja Ruumiamet map at each span's supports, padded by 150 m. `freeze` reads the record by column name and ignores the extra column. Switch the map to the orthophoto layer and record its year.

## Photo check, freeze and measure, 30 December 2026

**Photo check (the user).** All 20 sampled spans have `line_present = yes`, so neither group meets a stop rule. The clearing was visible at 4 of 20 spans, not visible at 6 and unsure at 10. The user's `several_lines` agreed with the computed corridor setting at 15 of 20 spans. G1-04, G2-01, G2-05 and G2-09 are *single* by the rule but show parallel lines; in `dev_25` the two lines lie more than 100 m apart. G1-07 is *shared* (four mapped neighbours) but shows one line. The setting rule was not changed. The file was saved with `;` delimiters. Claude Code converted it to `,` without changing a value and committed it at `f773a0a`; photo record `ae652bfc…`.

**Freeze.** The user said to continue after filling in the record. 238 tests passed. Command, finished 12:24:59 UTC:

```sh
.venv/bin/python -B -m subgrid.never_found freeze --prepare runs/never-found-20261230/prepare --photo tasks/never-found-photo-check.csv --out runs/never-found-20261230/freeze
```

`freeze.json` `9a52c1b404f65f62840f2db768eb79ba4c7b99e5cd059488a3f4018932976a68`, source `f773a0a`. It records the protocol as changed since `prepare`: against the approved revision (`133cf06d…`, `ae6831b`) this file has only additions, all in the run records. No rule text changed.

**Measure, once.** Started 12:25:12 and finished 12:26:15 UTC, exit 0. The marker reads `MEASURED`.

```sh
.venv/bin/python -B -m subgrid.never_found measure --freeze runs/never-found-20261230/freeze --out runs/never-found-20261230/measure
```

`result.json` `02bfc0cbdd8c461f70747f893501ffd9f757bcac2d94f5de8268e195aaa393b1`, `summary.json` `53ba8718…`, `raw.json` `9b296e86…`, `measures.csv` `ab722668…`.

### Answers for never-found spans

| | G1 (131, 11 systems) | G2 (42, 8 systems) |
|---|---|---|
| **1. Visible in the image?** AUC scene / median | **Yes**, 0.78 / 0.75 (own-copy check 0.79 / 0.75). Stable | **Unclear**, 0.62 / 0.65 (check 0.57 / 0.64). Stable |
| **2. Ranked above background by A0?** | **Yes**, 0.73. Stable; 5 of 5 seeds yes | **Yes**, 0.76. Stable; 5 of 5 seeds yes |
| **3. Response beside the line?** span − background share | No, 0.19 − 0.13 = 0.07. **Unstable**: omitting `train/S8` makes it unclear; 2 of 5 seeds agree, 3 unclear (0.10–0.14) | **No**, 0.24 − 0.27 = −0.03. Stable; 5 of 5 seeds no |

Found spans, for comparison (no answer given): G1 Q1 0.91 / 0.90, Q2 0.96; G2 Q1 0.85 / 0.88, Q2 0.95.

**Absolute response, from `measures.csv`.** The weakest of the three A0 peaks within 40 m:

| | Median (IQR) | All positions ≥ 0.4 | ≥ 0.6 |
|---|---|---:|---:|
| G1 never found | 0.15 (0.04–0.30) | 21 of 131 | 6 |
| G1 found | 0.63 (0.44–0.91) | 17 of 20 | 12 |
| G2 never found | 0.51 (0.29–0.69) | 26 of 42 | 15 |
| G2 found | 0.81 (0.65–0.92) | 49 of 54 | 42 |

**By setting** (an answer only with ≥ 10 never-found spans from ≥ 2 systems; not checked for stability):

| Setting | Spans | Q1 | Q2 | Q3 |
|---|---:|---|---|---|
| G1 shared | 100 | yes (0.82 / 0.80) | yes (0.72) | unclear (0.12) |
| G1 single | 31 | unclear (0.64 / 0.56) | yes (0.74) | no |
| G1 forest / mixed / open | 72 / 37 / 21 | yes / unclear / unclear | yes / yes / **no** (0.54) | unclear / no / no |
| G2 single | 41 | unclear (0.61 / 0.65) | yes (0.76) | no |
| G2 forest / mixed / open | 16 / 11 / 15 | yes / unclear / **no** (0.42 / 0.46) | yes / yes / yes | no / no / no |
| G2 shared | 1 | not answered | not answered | not answered |

**Training coverage.** The fold 0 model, which predicted all of component 1, trained on 34 eligible spans, 4 of them in a shared corridor. Folds 1–3 and the final fit trained on 166–185 spans, 112–116 shared.

**Question 4, description only.** Strong response among never-found spans, archived (leaky) / refitted maps: `dev_05` 1.00 / 0.60, `dev_22` 0.60 / 0.40, `dev_04` 0.73 / 0.37, `dev_01` 0.36 / 0.11. The archived models also trained on more areas.

### Reading, under the protocol's table

- **Observation.** In neither group are the never-found spans invisible to the model. A0 ranks them above background in both, stably, with every seed. In G1 the image also separates them, mainly in shared and forest settings.
- **Observation.** The groups fail differently. G1 responses are low in absolute terms (median weakest peak 0.15, below the 0.4 hysteresis floor). In G2, 26 of 42 never-found spans reach 0.4 at all three positions, and 15 reach 0.6, yet none was a candidate in any of the 26 maps.
- **Observation.** No group shows responses displaced beside the line. G2 is a stable no. G1 is unstable, so no action follows from it.
- **Observation.** Open land is the exception. In G2 open, the image does not separate the line (Q1 no), though the map still ranks it (Q2 yes). In G1 open, the map does not (Q2 no).
- **Interpretation.** For G2, row "2 yes" applies: the map holds evidence that the fixed extraction discards. The loss lies after thresholding (significance cut, length or linking), because many responses already exceed the thresholds. For G1, rows "2 yes" and "1 yes, few training examples" both apply. The model ranks the lines, but weakly, and fold 0 had seen almost no shared corridors.
- **Interpretation.** Nothing here supports more optical representation learning, JEPA included, as the next step, or a corridor-axis target. Radar or laser scanning is supported only for open land, and only weakly.
- **What it would support.** (a) A study of where extraction loses G2 spans that already exceed the thresholds, and of relative-score extraction, evaluated on new areas. (b) For G1, adding line systems with shared corridors to training before trying a new encoder.
- **Limits.** All areas are reused, and G1 is one cluster. AUC against shifted copies of the same corridor is a ranking measure, not detection. The setting rule disagreed with the orthophoto on 5 of 20 sampled spans, so by-setting results carry that error. By-setting answers were not checked for stability. The orthophoto check is not a field check.

A case note for the research vault waits for the user's review of this result.
