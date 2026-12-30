# Does the evidence ranking hold on new areas?

**Protocol, revision 1, 30 December 2026. Approved by the user the same day, with D1–D7 as proposed.** Nothing had been selected, acquired, fitted or scored at approval. Where the text below says *proposed*, read *approved*.

Follows the [budget-ranking screen](Budget-Ranking.md#freeze-and-stage-1-screen-30-december-2026). On development maps, ranking paths by observed length × mean map value × (1 − road probability), with the skip rule (E), met its gate against the frozen length ranking (F). This protocol tests E on areas never used.

## Question

On areas never used for development or testing, does E shortlist more mapped high-voltage spans than F at the same budget, where candidates are rich, without losing spans on the operational baseline or adding much off-power length?

## What is known

- **Development result.** E − F, summed over seeds 0–4:
  - on the A0 baseline, +2 in training and +4 in inner;
  - on the chain maps (C) and the shared-corridor maps (S and U), +51 pooled, out of 174 candidate spans F did not shortlist;
  - off-power km rose by a ratio of 1.054, and the off-power share of used km fell from 58% to 56%.

  The gain came from the score, not from the skip rule (F-skip gained 8 of the 51).
- **Where the room is.** On A0 most candidates already reach the shortlist, so little gain is possible there. The gain was in richer candidate sets: C 103 / 68 against 81 under E in training, and U 102 / 71 against 74 in inner.
- **No unused window under the current rules.** The v6 and v7 selections took every Estonian window that met the window criteria, lay 10 km from every used area and shared no ≥ 35 kV line with one ([v7 rules](power-hv-v7-test-rules.md)).
  - The outer partition is spent: the [JEPA comparison](JEPA-Compare.md#outer-5-areas-63-spans-47-long-16-short-5-systems) unsealed and scored it.
  - There A0 had 30 candidate spans and 27 shortlisted, leaving no room for a ranking to show anything.
- **Inputs that only exist in Estonia.** The road term *r* comes from MOSS-Lite inference on Estonian orthophotos. The LAS reference classes come from Estonian label builds. Both pipelines exist for new Estonian windows. For another country, each needs a new data source.
- **What needs independence.** E has no fitted parameter and was chosen on development maps. A fair test therefore needs:
  - areas not used to choose E;
  - maps from models that never trained on those areas or on their line systems.

  Earlier use of an area for something else matters less for this question than for a model test.

## New areas

**D1, geography.**

- *Proposed.* New Estonian windows under a narrowed exclusion. A window must:
  - meet the [v6 window criteria](power-hv-v6-decision-rules.md#3-fresh-test-areas): a 10 × 10 km window centred on an OSM ≥ 110 kV line, with ≥ 6 km of ≥ 35 kV line inside, WorldCover tree 0.25–0.85, water < 0.10 and valid > 0.98;
  - lie ≥ 10 km from **every** used area (the 127 earlier boxes plus both v6 cohorts and the v7 cohort) and from each other;
  - share no ≥ 110 kV way ID, normalised name or end node (≤ 1 m) with any ≥ 35 kV way of the **fit areas**. These are the 16 WP0 training areas and the 7 U pool areas (`fresh_hv_02`, `_03`, `_07`, `_08`, `fresh_v7_03`, `_05`, `test_v5_01`).

  Lines of inner, outer and spent test areas are allowed. No area is reused, and no test map has trained on a window's lines.
- *Alternative (b).* Drop the whole-line exclusion entirely and keep only the 10 km distance. There are more windows, but the A0 and U maps may then have trained on a window's lines.
- *Alternative (c).* Another country. This needs new sources for the road term and the reference classes, and a failure of P_v4 there would confound the ranking test. It belongs to a separate protocol.

**D2, number and order.**

- *Proposed.* 8 windows, taken greedily in a seeded shuffled order (seed 20261230), 10 km apart.
- If fewer qualify, all are taken, provided there are at least 6. Below 6, the protocol stops and the shortfall is reported. No further relaxation is made without the user's decision.
- *Rationale.* The same as v6: with 8 areas the paired area bootstrap separates a moderate gain from zero. With 6 the interval is about a third wider.

Every area keeps its own OSM snapshot, taken at acquisition. Eligible spans follow the WP0 rule: unique pairs of consecutive supports on a known ≥ 110 kV line, with both supports and the midpoint valid.

## Maps and arms

| Map set | Model | Fits | Role |
|---|---|---|---|
| **N1, A0** | P_v4 final fit on the 16 training areas, seeds 0–4. This reproduces the development A0 inner maps bit for bit at seed 0 | 5 | Guardrail: the operational baseline |
| **N2, C** | The chain arm C at ε = 0 on the N1 maps | 0 | Primary: rich candidates |
| **N3, U** | The shared-corridor U final fit (16 training + 7 pool areas), seeds 0–4 | 5 | Primary: rich candidates |

- **Arms.** F, F-skip, E and D are as in the [budget-ranking protocol](Budget-Ranking.md#the-arms), with unchanged code, budget (0.5572 km per valid km²), 40 m scoring and tolerances.
- **Primary arms.** The primary comparison is E against F. F-skip and D are reported.
- **S left out.** S is not used. It was dominated by one area and its development reading was unclear.

**D3, map sets.**
- *Proposed.* As in the table: N1 as the guardrail, N2 and N3 pooled for the primary statistic.
- *Alternative.* N1 alone. That is the operational pipeline, but it probably has too little room to show a difference.

## Statistic and verdicts

**D4.**

- **Primary statistic.** *G* = (Σ E − Σ F) ÷ Σ F, the relative gain in spans shortlisted. It is pooled over N2 and N3, all new areas and seeds 0–4.
- **Uncertainty.** A paired area bootstrap: 10,000 replicates resample the areas with replacement and recompute *G*. Seed 20261230, percentile 95% interval.
- **Margin.** δ = 0.05.
  - *Rationale.* On the same map types in development (C and U), E gained +33 over F's 207 shortlisted spans, or +0.16. About a third of that is a gain worth carrying forward.
- **Guardrails**, point estimates:
  - On N1, (Σ E − Σ F) ÷ Σ F ≥ −0.03.
  - Off-power km in the shortlists, pooled over N1–N3, rises by a ratio ≤ 1.10.
- **Verdicts**, in v6 wording:

  | Verdict | Condition |
  |---|---|
  | *Established worthwhile improvement* | Lower limit ≥ δ, and the guardrails are met |
  | *Success* | *G* ≥ δ, lower limit > 0, and the guardrails are met |
  | *Improvement below the margin* | Lower limit > 0, but *G* < δ |
  | *Inconclusive* | The interval includes 0, and the upper limit ≥ δ |
  | *Fell short* | Upper limit < δ. E is worse than F if the upper limit < 0 |

  A guardrail failure is reported with the verdict the test would otherwise have had. Improvement is then not established.
- **Descriptive.**
  - Absolute counts, per area and per map set.
  - *G* for N2 and N3 separately, with leave-one-area-out values.
  - Coverage at 60 m, and unbridged coverage.
  - Used km, bridges and LAS reference classes.
  - C + E and U + E against A0 + F. These describe the combined pipelines and decide nothing.

**D5, orthophoto audit.**
- *Proposed.* After scoring, the user checks a blinded sample of off-power shortlisted paths on orthophotos: 30 chosen only by E and 30 chosen only by F, shuffled with a fixed seed. Each path is marked `power`, `other linear feature` (road, track, ditch, forest edge, cutline), `none` or `unsure`.
- This is descriptive. It shows whether E's extra off-power length is false or real but unmapped.
- *Alternative.* No audit.

**D6, what a pass changes.**
- *Proposed.* Under *success* or *established worthwhile improvement*, E becomes the default ranking for later development screens and tests.
- Earlier verdicts stay as scored. Neither the chain test nor added training data is adopted by this test, because each needs its own.

## Stages

```mermaid
flowchart TD
  A["0. Capacity pre-check<br/>lines and WorldCover only"] --> B{"≥ 6 windows?<br/>User approves selection"}
  B -->|no| X["Stop. Report"]
  B -->|yes| C["1. Select, acquire, prepare<br/>S-2, P_v4 features, OSM, MOSS, labels"]
  C --> D["2. Fit and predict<br/>A0 and U, seeds 0-4; data checks only"]
  D --> E{"User approves<br/>freeze"}
  E --> F["3. Score once<br/>F, F-skip, E, D on N1-N3"]
  F --> G["Verdict"]
  G --> H["4. Orthophoto audit by the user (D5)"]
```

### Stage 0: capacity pre-check

- **Inputs.** Count the windows that pass D1 from the 2026-12-08 line snapshot and WorldCover only, as in the 21 December pre-check. No imagery is acquired.
- **Report.** The count, each window's ≥ 110 kV lines and voltage, its distance to the nearest used area, and which earlier areas share its lines.
- **Approval.** The user approves the selection before any acquisition.

### Stage 1: acquire and prepare

- **Pipeline.** As for the v6 and v7 fresh areas:
  - 2025 Sentinel-2 with the v7 scene-coverage fallback, plus the multi-year series;
  - P_v4 features;
  - an OSM power snapshot;
  - MOSS-Lite road probability on the Mac mini;
  - LAS reference labels.
- **Failures.** An acquisition failure is retried. An area whose valid fraction stays below 0.98, or that lacks MOSS or labels, is dropped and reported. There is no replacement.
- **Checks allowed.** Valid fraction, cell counts, eligible spans, MOSS completeness and label counts. Nothing is extracted, ranked or scored.

### Stage 2: fit and predict

- **A0.** The final fit, with seed 0 checked bit-identical to the development inner map (`482b8a23…`).
- **U.** The final fit, with the seed-0 inner map checked bit-identical to the shared-corridor run's.
- **Recording.** Every new-area map is hashed. No map is scored.

### Stage 3: score, once

- **Freeze.** Freeze the code, this file, every input hash and the map hashes.
- **Order.** The scoring command creates its marker with an exclusive file operation. It saves raw per-span flags and path tables for every arm and map before any summary, then the verdict.
- **Check.** F's code must reproduce one development map's flags before any new area is scored.

**D7.** The user approves the pre-check selection, acquisition, the freeze, scoring and the audit as separate steps. *Proposed*, as for earlier studies.

## Expectation, recorded in advance

- **N1.** *G* between −0.02 and +0.05, since A0 leaves little room.
- **N2.** The clearest gain.
- **N3.** A smaller gain.
- **Pooled.** *G* of about +0.10, with a wide interval over 8 areas. *Inconclusive* is a likely outcome.

## Limits

- **Estonia only.** The windows lie in Estonian landscapes chosen by line and tree-cover rules. A pass says nothing about other countries.
- **Shared lines.** Windows may share lines with inner, outer or spent test areas. These were never training areas for the test maps, but they are related corridors.
- **Larger areas.** The new areas are 10 × 10 km, 19 times the development areas. The budget is per km², but each area's shortlist then competes among many more paths.
- **References.** OSM is a weak reference. MOSS-Lite road probability is unvalidated. Off-power length mixes false paths with unmapped real lines, which the audit only samples.
- **Cost.** About an hour of acquisition and preparation per area, plus MOSS inference on the Mac mini and 10 fits.

## Outputs

`runs/ranking-new-areas-<date>/` holds the pre-check, selection, acquisition records, map hashes, freeze, raw flags and path tables, the verdict, the audit sample and the audit record. Record each run here. Add a case note to the research vault only after the user has reviewed the result.

## Stage 0 record, 30 December 2026

**Run.** `python -m subgrid.ranking_new_areas precheck --out runs/ranking-new-areas-20261230/precheck`, 19:02:01–19:02:33 UTC, on the approved protocol (`da91bbe2…`; `precheck.json` confirms the match). Inputs:

- the 2026-12-08 line snapshot;
- the boxes of 59 used areas from 7 registries (the 4 earlier registries, both v6 cohorts and the v7 cohort);
- the WP0 split manifest;
- WorldCover fractions.

No imagery was read. Output `precheck.json`, SHA-256 `2bdfa2df84f01ef4982ce33769691b91bb9ee1b24c22e12a7a60f5f036e0f5ad`. Code: `subgrid/ranking_new_areas.py`, with 5 synthetic tests.

**Exclusion set.** The 23 fit areas (16 WP0 training areas and 7 U pool areas) touch 104 ways of ≥ 35 kV carrying 30 distinct normalised names.

**Window centres.** Of the 2,008 window centres placed every 2 km along ≥ 110 kV lines:

- 1,890 lay within 10 km of a used area;
- 39 were excluded by line: 13 by way ID, 22 by name, 4 by end node;
- none of the rest had less than 6 km of ≥ 35 kV line;
- 79 qualified.

**Capacity.** Walking the 79 in the seeded order (seed 20261230) and keeping windows ≥ 10 km from those already kept, 12 spaced windows pass WorldCover. This is the greedy count in that order, not the largest possible set. No WorldCover read failed.

**Selection (D2).** The first 8 such windows, after 15 WorldCover checks. 8 ≥ 6, so D2 is met. Every window carries a 330 kV line; seven also carry 110 kV lines.

| Window | Bounds (EPSG:3301, m) | kV | Line in window (km) | Tree | Water | Nearest used area (km) | Earlier areas sharing a ≥ 110 kV line (match) |
|---|---|---|---|---|---|---|---|
| new_01 | 605318, 6381670, 615318, 6391670 | 330 | 13.0 | 0.69 | 0.010 | fresh_hv_04 (12.9) | fresh_hv_04 (way ID) |
| new_02 | 716871, 6563810, 726871, 6573810 | 330 | 23.7 | 0.77 | 0.063 | alutaguse (12.2) | alutaguse (way ID, end node); test_se_07, test_se_10 (name) |
| new_03 | 577806, 6462673, 587806, 6472673 | 110, 330 | 11.8 | 0.58 | 0.001 | fresh_hv_09 (10.8) | fresh_hv_09 (way ID) |
| new_04 | 493998, 6485034, 503998, 6495034 | 110, 330 | 13.7 | 0.49 | 0.001 | dev_10 (10.9) | dev_10 (way ID, end node); parnu (name) |
| new_05 | 654917, 6506267, 664917, 6516267 | 110, 330 | 24.8 | 0.48 | 0.001 | dev_16 (13.7) | fresh_v7_02 (way ID, end node); test_se_04, test_se_10 (way ID) |
| new_06 | 511765, 6547769, 521765, 6557769 | 110, 330 | 42.9 | 0.60 | 0.002 | dev_03 (10.1) | dev_13 (name) |
| new_07 | 589436, 6525219, 599436, 6535219 | 110, 330 | 27.9 | 0.49 | 0.002 | fresh_hv_06 (11.3) | dev_16 (way ID); fresh_hv_06 (end node) |
| new_08 | 543595, 6487173, 553595, 6497173 | 110, 330 | 46.3 | 0.57 | 0.002 | parnu (10.3) | fresh_hv_05 (way ID, end node) |

Valid fraction is 1.0 in every window. Line names per window are in `precheck.json`.

**Observations.**

- **No fit area shares a line with a selected window.** This is the D1 rule, and the table confirms it.
- **Every window shares a line with some earlier area.** The earlier areas involved are:
  - inner (dev_10, dev_13, parnu);
  - outer (alutaguse, dev_16);
  - v6 and v7 test areas outside the U pool (fresh_hv_04, _05, _06, _09, fresh_v7_02);
  - earlier test areas (test_se_04, _07, _10).

  The Limits section anticipated this.
- **All windows lie 10–14 km from a used area.** They sit at the edge of the distance rule.

**Next.** D7: the user approves this selection before any acquisition. Nothing has been acquired.
