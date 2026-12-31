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

**Correction, found in Stage 1.** This pre-check had no border test, so two windows broke D1's requirement of Estonian windows: new_01 lies wholly in Latvia and new_02 is 52% in Russia. This record, and the report the user approved, did not say so. See the [Stage 1 record](#stage-1-record-3031-december-2026) for the corrected selection.

## Stage 1 record, 30–31 December 2026

The user approved the Stage 0 selection, and Stage 1 started on 30 December. Code: `subgrid/ranking_new_areas.py` (`cohort`, `acquire`, `prepare`, `labels`, `moss-registry`, `replace-border`, `check`), with 11 synthetic tests in all.

**Pipeline.** The v7 fresh-area pipeline (`power_hv_data`, unchanged, with the scene-coverage fallback), pointed at `runs/ranking-new-areas-20261230/new`:

- Sentinel-2 2020–2025;
- WorldCover;
- OSM power and transport snapshots;
- ETAK and OSM linear references;
- P_v4 feature caches;
- v4 LAS labels.

MOSS-Lite ran on the Mac mini with `moss_las_run.py` (SHA-256 `1c37c03c…`), checkpoint `9554c8ab…` as before, and MPS, in temporary folders. All outputs were copied back with their recorded hashes matching. The folders were then deleted.

**First cohort.** new_01 to new_08 were acquired and prepared on 30 December, 19:07–20:29 UTC on the MacBook and 19:07–20:20 UTC on the mini.

- ETAK returned no features at all for new_01.
- Measured against Estonia's OSM national boundary (relation 79510, fetched 30 December to `data/raw/osm-estonia-boundary-20261230/`), new_01 lies 0% inside Estonia (it is in Latvia, on the Tartu–Valmiera line) and new_02 52% (the rest is in Russia, across the Narva river).
- The other six lie wholly inside Estonia.
- Two earlier test areas also cross the border: fresh_hv_04 (93% inside) and fresh_v7_06 (64%). Neither is a fit area. Neither the v6 nor the v7 selection had a border test.

**Correction, approved by the user on 30 December.**

- **Border test.** D1 now also requires a window to lie ≥ 99% inside the national boundary. The test is applied to the candidates in the seeded order of Stage 0, so the other candidates keep their places.
- **Pre-check rerun.** Output `precheck-border/precheck.json`, SHA-256 `41da9682f80afa104f76aac4864c19f14e435ce1b43e3e11615f77e90edf5e9b`.
  - 17 of the 79 centres lay outside Estonia, leaving 62.
  - 9 spaced windows pass WorldCover. The first 8 are the six valid first-cohort windows, unchanged, and two others.
  - A first attempt hung on a WorldCover read with no timeout and was stopped. The rerun with `GDAL_HTTP_TIMEOUT=60` had two STAC gateway timeouts, both for windows outside the selection. The selection and its WorldCover values match those of a run with no read errors.
- **Swap.** `replace-border` kept new_03 to new_08 under their IDs and added the two windows as new_09 and new_10.
  - The first cohort, MOSS registry and label summary are kept as `*_original.json`.
  - new_01 and new_02 stay on disk, marked as excluded.
  - Cohort `new/cohort.json`, SHA-256 `b5dbc17825bcd72fa7a0fef5ac93084c327bca7004d5548db18660eb6404d4a1`.
- **Replacement runs.** new_09 and new_10 were acquired and prepared on 30 December, 22:07–22:37 UTC on the MacBook and to 22:29 UTC on the mini.
  - new_10 used the scene-coverage fallback once: its first 2023 scene was 8% clear, and the next candidate, 100% clear, was taken.

| Area | Lines (≥ 110 kV) | Shares a line with |
|---|---|---|
| new_09 | Sindi–Harku and Kullamaa–Lihula–Risti, 330 / 110 kV | dev_07, dev_13, dev_22 |
| new_10 | Viru–Mustvee 330 kV, Balti–Tartu 330 kV & Saare–Mustvee 110 kV, Alajõe branch | alutaguse, fresh_v7_02 |

Neither shares a line with a fit area.

**Checks.** `stage1.json`, SHA-256 `bedd8e7d76b56af3abb9fc35b046c8c8d7343ce148c4ae9dab93c0a3b03d2759`, records 56 input hashes. Every area has 1,000,000 cells.

MOSS was complete in every area:

- 576 of 576 tiles, all chosen by the probe rule;
- no read failures;
- every 10 m cell finite;
- grids identical to the feature caches.

| Area | Valid fraction | Eligible spans (long / short) | Ways | MOSS ≥ 0.5 share | Label px: HV / MV / road | OSM power snapshot (UTC) |
|---|---|---|---|---|---|---|
| new_03 | 1.0000 | 26 (26 / 0) | 1 | 0.021 | 3,552 / 12,409 / 42,251 | 30 Dec 19:09 |
| new_04 | 0.9944 | 25 (25 / 0) | 2 | 0.021 | 4,132 / 7,707 / 24,224 | 30 Dec 19:12 |
| new_05 | 1.0000 | 60 (55 / 5) | 6 | 0.028 | 6,286 / 10,305 / 42,927 | 30 Dec 19:14 |
| new_06 | 1.0000 | 49 (14 / 35) | 7 | 0.029 | 4,900 / 12,669 / 46,000 | 30 Dec 19:16 |
| new_07 | 1.0000 | 57 (52 / 5) | 3 | 0.044 | 4,440 / 15,440 / 60,226 | 30 Dec 19:18 |
| new_08 | 1.0000 | 87 (87 / 0) | 4 | 0.036 | 8,450 / 9,953 / 36,553 | 30 Dec 19:20 |
| new_09 | 0.9999 | 29 (20 / 9) | 5 | 0.025 | 3,810 / 9,486 / 36,817 | 30 Dec 22:06 |
| new_10 | 1.0000 | 56 (56 / 0) | 2 | 0.021 | 6,922 / 3,541 / 34,146 | 30 Dec 22:09 |

**Totals.** 389 eligible spans: 335 long and 54 short. No area meets the drop rule, so 8 areas go to Stage 2. Nothing has been extracted, fitted, ranked or scored.

**Observation.** new_03 has all its 26 spans on one way, and new_04 has all its 25 on two. Those areas each contribute effectively one line system.

**Next.** Stage 2: the A0 and U final fits, seeds 0–4, and the new-area maps, with the bit-identity checks of the seed-0 inner maps. Then the user approves the freeze before scoring.

## Stage 2 record, 31 December 2026

**Run.** `python -m subgrid.ranking_new_areas fit`, 22:44–23:08 UTC on 30 December, with `OMP_NUM_THREADS=4` and `OPENBLAS_NUM_THREADS=4` as in the shared-corridor run. Inputs:

- the Stage 1 record (`bedd8e7d…`), with every new feature cache checked against it;
- the shared-corridor pool and `fits.json` (`fe80dec6…`), through that study's input checks, 128 hashes in all.

Output `fits/fits.json`, SHA-256 `e2f2a2c0397d20961d868b729dde678b5f5f5e6d54126d188a6469e31887dd01`.

**Fits.** The shared-corridor code's sampling (`matrix`, `dev_source`, `added_source`) and `linear_v4.hgb(seed)`, unchanged; all 218 columns; 200 iterations each.

- **N1, A0:** the 16 training areas, 219,053 samples (27,053 positive).
- **N3, U:** the same areas plus the 7 U pool areas sharing 48,000 negatives, 295,394 samples (55,394 positive).

**Reproduction.** Before any new area was predicted, each fit's 8 inner maps were compared with the archived ones:

- A0 seed 0 with the refit inner map (`482b8a23…`), and seeds 1–4 with the Stage 2 temporal fits;
- U with the shared-corridor run's `final_U_s<seed>` maps.

All 10 were bit-identical. The protocol required this for seed 0 only.

**New-area maps.** In every map the finite cells are exactly each area's valid cells.

| Map | SHA-256 |
|---|---|
| N1_A0_s0 | `3285ea9a08af1c679d256b3167575033718d23a8ee34dcafd7472a8f8d5228e4` |
| N1_A0_s1 | `7c04a44d87b200b36a075d47c7678e4c05334d8ac9a86316955b139720d6d96d` |
| N1_A0_s2 | `9bac704af436feaffd2f22a576cac32f10c3542adcdac19a9927cf9b72b01d1b` |
| N1_A0_s3 | `397fa6d8887b53d917a8ea83c259ad438be0aec22adce03c5f47bd1200b3c553` |
| N1_A0_s4 | `30fe508858f8936ca0923b277d6b57724e4fc16e8d2d1d0b153ff5e754cd185a` |
| N3_U_s0 | `cfe4f73609d0182c9566f340e70a9eb79cffc773b3b5f7aa41f47d4b92d3694b` |
| N3_U_s1 | `da13b6d089d62a229ddf8c4edfbe7691129f60ecc60f1ad971e4cee565631b2d` |
| N3_U_s2 | `81545b60ab59e298cadb1bd70a9c2d6d27cd367f7c06e69b6625bd6490f73b12` |
| N3_U_s3 | `d8b1d00519dfaccc40a5f3aca1e2d21f7fdda7e1cff6af72aa1da661c57e56cd` |
| N3_U_s4 | `6ed3a51b88c5825873bcdc86aec4fe314fec40439fd2026ab19dfc314f44e5f3` |

N2 (the chain arm C at ε = 0) needs no fit; it is built from the N1 maps at scoring. No map has been extracted, ranked or scored, and no map value was looked at.

**Next.** Stage 3 needs its scoring and freeze code, written and tested before the freeze. The user then approves the freeze and the single scoring run.

## Stage 3 code and development check, 31 December 2026

**Code.** `subgrid/ranking_new_score.py` (`reproduce`, `freeze`, `score`, `audit-sample`), with 14 synthetic tests; the full suite passes (303 tests).

- **Scoring.** It reuses `budget_ranking.score_map` and `paths_for`, unchanged. `freeze` refuses to run unless:
  - `budget_ranking.py` and `chain_significance.py` match the hashes recorded at their own freezes;
  - every other `subgrid` module except the two new-area modules is unchanged since the budget-ranking freeze commit (`4bb88c8`).
- **New-area context.** It is built as `jepa_stage0.area_inputs` builds it for development areas:
  - the scoring mask is cache validity and finite MOSS road probability;
  - the road raster is the MOSS max raster;
  - off-power length is measured against all OSM power ways.

  Eligible spans are recomputed with the WP0 rule and must equal the Stage 1 counts. `freeze` saves them as `spans.json`, and `score` requires them unchanged.
- **Order in `score`.**
  1. Claim the freeze's marker with an exclusive create.
  2. Repeat the development check.
  3. Check every input and map hash.
  4. Score F, F-skip, E and D on N1–N3, seeds 0–4.
  5. Save `raw.json` (per-span flags, area totals, and path tables with each shortlisted path's geometry, off-power length and LAS reference class), then `summary.json` and `result.json`.

**Choices the protocol left open, fixed here before any new area is scored.**

- **Development check.** Run on three development maps rather than one: the seed-0 inner maps of A0 (B paths), C at ε = 0, and U. These are the three map types used on the new areas.
- **Interval.** The 2.5 and 97.5 percentiles use numpy's default linear method. A replicate whose Σ F is 0 has no *G*; it is left out of the percentiles and counted.
- **Verdicts.** They are taken in the table's order, without the guardrails. A guardrail failure is then reported alongside.
- **Audit pools (D5).**
  - A path is *off-power* if at least half its length lies more than 40 m from any OSM power way.
  - *E-only* and *F-only* compare the two arms on the same map, pooled over N1–N3 and seeds 0–4.
  - A geometry that occurs in both pools is dropped from both, and repeats within a pool keep the first.
  - Up to 30 are drawn from each pool without replacement (seed 20261230), shuffled together and numbered A01 onwards.
  - The sample file shows only the number, the area and the geometry. The arm is in a separate key file.

**Wiring test.** No real new-area map was opened. One area (new_09) was scored on a synthetic map, bright along its OSM spans, on B and C paths. Its spans were found, and their LAS reference class read `power_hv`.

**Development check.** `python -m subgrid.ranking_new_score reproduce --out runs/ranking-new-areas-20261230/reproduce`, at 08:27 UTC on 31 December, from commit `8b61c6c`.

- F gave the released flags (all four flag kinds for C and U; all and primary for A0) on every span: 62 spans on each of the three maps.
- Every arm had F's candidates.
- Output `reproduce/reproduce.json`, SHA-256 `209459df6df6fcc04d4699c6c5027476cf8b50d2c6c9e37c4d4b05d3fe18285f`, with 110 input hashes.

No new-area map has been extracted, ranked or scored.

**Next.** The user approves the freeze. `freeze` then pins the code, this file, every input, the ten maps and the spans. Scoring is a separate approval.

## Freeze, 31 December 2026

The user approved the freeze. `python -m subgrid.ranking_new_score freeze --reproduce runs/ranking-new-areas-20261230/reproduce --out runs/ranking-new-areas-20261230/freeze`, at 09:16 UTC, from commit `27e8e5e`.

- **`freeze/freeze.json`**, SHA-256 `9e14060be2bea9c7401c0ef48964053e2f9079a2806c667c2095350f9f1b934b`. It pins:
  - this file as it stood before this record (`02615259…`);
  - 13 code files: the scoring module and its tests, the two reused modules at their earlier freeze hashes, and the other modules they use;
  - the reproduction record (`209459df…`) and its 110 development input hashes;
  - 103 new-area input hashes, including the ten maps;
  - the search settings, the statistic, the guardrails and the audit rule.
- **`freeze/spans.json`**, SHA-256 `549456f4b01aa98dfda4c4342261263c81ab54a352e3e8de8ff962690d39912e`: the 389 eligible spans.

No new-area map has been extracted, ranked or scored. Scoring needs the user's separate approval.

## Stage 3 score, 31 December 2026

The user approved the single scoring run. `python -m subgrid.ranking_new_score score --freeze runs/ranking-new-areas-20261230/freeze --out runs/ranking-new-areas-20261230/score`, 09:17–09:37 UTC, with `OMP_NUM_THREADS=4` and `OPENBLAS_NUM_THREADS=4`.

- **Marker.** `freeze/SCORE_MARKER` was claimed at 09:17:45 UTC from the freeze `9e14060b…`.
- **Development check.** Repeated before any new area was scored: 62 spans on each of A0, C and U, as at the reproduction.
- **Hashes.** Every input, map and span hash matched the freeze.
- **Outputs.**

  | File | SHA-256 |
  |---|---|
  | `raw.json` (23,340 flag rows, 480 area totals, 32,222 path rows) | `ac7512c43e38d4c9058fb5bf8209b629ce47c6e506447d46501121485dd9b1dd` |
  | `summary.json` | `8c50ffb9ac8e8c470f67726daee041de613d7c7001e655571f2fd450c59e0838` |
  | `result.json` | `6d73470cf832646854e89f33fac64626f28835a0f250e49d51397dd9ea02c513` |

### Verdict: *success*

| Quantity | Value | Condition |
|---|---|---|
| *G*, N2 + N3 pooled | **+0.053** (E 1,153, F 1,095) | ≥ δ = 0.05 |
| 95% interval | **+0.020 to +0.087** | lower > 0 |
| Guardrail: *G* on N1 | +0.029 (E 458, F 445) | ≥ −0.03, met |
| Guardrail: off-power km, E ÷ F, N1–N3 | 0.997 (5,319.5 ÷ 5,336.2 km) | ≤ 1.10, met |

No bootstrap replicate had Σ F = 0. Under D6, E becomes the default ranking for later development screens and tests.

**How close to the margin.** These points are interpretation.

- *G* is 0.003 above δ, and the lower limit (+0.020) is below δ. So the gain is shown to be positive, but not to be at least δ. That would have been the *established* verdict.
- Leaving one area out, the pooled *G* ranges from 0.043 to 0.072. It falls below δ without new_06 (0.049), new_07 (0.046) or new_08 (0.043).
- Read the verdict as "E shortlists more mapped spans than F on new areas", not as a measured size of gain.

### Descriptive

Spans shortlisted at 40 m, summed over seeds 0–4 (8 areas, 389 eligible spans per seed):

| Set | Candidates | F | F-skip | E | D | *G* (E vs F) | Leave-one-area-out *G* |
|---|---|---|---|---|---|---|---|
| N1, A0 | 475 | 445 | 445 | 458 | 373 | +0.029 | 0.018 to 0.038 |
| N2, C | 609 | 441 | 441 | 488 | 381 | +0.107 | 0.082 to 0.147 |
| N3, U | 698 | 654 | 654 | 665 | 621 | +0.017 | 0.009 to 0.024 |

**By seed (E − F).**

- N2: +16, +14, +8, +6, +3.
- N3: 0, +1, +2, +4, +4.
- N1: +3, +1, +5, +2, +2.

E never shortlisted fewer spans than F in any set and seed.

**By area (E − F, N2 + N3).**

| Area | new_03 | new_04 | new_05 | new_06 | new_07 | new_08 | new_09 | new_10 |
|---|---|---|---|---|---|---|---|---|
| E − F | +1 | +3 | +8 | +11 | +17 | +18 | −1 | +1 |

Three areas (new_06–new_08) give 46 of the 58.

**Other observations.**

- **F-skip** equals F on the primary flags in every set: the skip rule gains nothing here.
- **D** is below F in every set.
- **Sensitivities (E vs F).**
  - At 60 m: 579 vs 552 (N1), 618 vs 549 (N2), 765 vs 749 (N3).
  - Unbridged: 376 vs 363, 380 vs 324, 602 vs 590.
- **Shortlist km by LAS reference class (E vs F).**
  - N2: power 517.8 vs 441.6, road 267.6 vs 232.6, other 1,440.4 vs 1,535.1.
  - N1: power 508.4 vs 490.9.
  - N3: power 534.5 vs 518.0, road 308.0 vs 320.7.
- **Bridges.** On N2, E's shortlists hold 1,718 bridges totalling 438.9 km, against F's 2,559 bridges and 807.6 km.
- **Budget.** Every shortlist used at most the 2,227.4 km allowed per set. None was empty.
- **Combined pipelines.** These are descriptive and decide nothing: C + E 488 and U + E 665, against A0 + F 445.

**Against the expectation recorded in advance.**

| Set | Expected | Observed |
|---|---|---|
| N1 | *G* between −0.02 and +0.05 | +0.029 |
| N2 | The clearest gain | +0.107, the clearest |
| N3 | A smaller gain | +0.017 |
| Pooled | About +0.10, likely *inconclusive* | +0.053, *success* |

**Next.** The D5 orthophoto audit (`audit-sample`) needs the user's separate approval. A case note goes into the research vault only after the user has reviewed this result.

## Audit sample (D5), 31 December 2026

The user approved drawing the sample. `python -m subgrid.ranking_new_score audit-sample --score runs/ranking-new-areas-20261230/score --out runs/ranking-new-areas-20261230/audit`, at 10:26 UTC, from commit `fd12a34`, with the frozen rule (seed 20261230).

- **Pools.** 1,567 E-only and 1,135 F-only off-power paths, after removing repeated geometries. 30 were drawn from each, then shuffled together as A01–A60.
- **Areas.**

  | Area | new_03 | new_04 | new_05 | new_06 | new_07 | new_08 | new_09 | new_10 |
  |---|---|---|---|---|---|---|---|---|
  | Paths | 13 | 6 | 8 | 8 | 8 | 9 | 7 | 1 |

- **Files.**

  | File | Contents | SHA-256 |
  |---|---|---|
  | `sample.csv` | ID, area and centre; `mark` and `note` to fill | `25b5e78fdcf76fc5582c1d40ccc694c3955008e0d19bb792565f9ea00b5c06ae` |
  | `sample.geojson` | Paths in WGS 84, with ID and area only | `be8fc9094bb71fe0b6dafd6103da9bbf9bfb2c0cb4840d4d739662c407667a59` |
  | `key.json` | Pool, set, map and path of each ID | `07d484df0de68635b856297964f9d7c39653e216e85694e257656069b5d2a5f3` |
  | `audit.json` | The draw record | `a8ad7ebc4479ff8fb6a8f90eb1eb5c724bd3351987928900884d46b63c24096d` |

- **Blinding.** The key is not opened until the marks are in.
- **Marks.** `power`, `other linear feature` (road, track, ditch, forest edge, cutline), `none` or `unsure`.
