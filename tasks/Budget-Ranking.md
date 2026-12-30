# Can ranking by evidence, not length, stop candidates crowding the inspection budget?

**Protocol, revision 1, 30 December 2026. Approved by the user the same day, with D1–D6 as proposed.** Nothing had been run at approval. Where the text below says *proposed*, read *approved*.

Follows the [chain-significance screen](Chain-Significance.md) and the [shared-corridor training study](Shared-Corridor-Training.md). It changes how candidate paths are ranked and admitted to the shortlist. It keeps the maps, extraction, linker, budget and scoring.

## What the budget competition is

Every area gets a fixed inspection budget: **0.5572 km of path per valid km²**. That is the training-only MOSS review rate, about 2.9 km in a 5.2 km² development area. Candidate paths compete for it inside each area:

1. **Ranking.** Each path scores *L* × (1 − *r*). *L* is its length, bridges included, and *r* is the median MOSS road probability along it.
2. **Admission, the stop rule.** Paths are taken in rank order until the next one would exceed the budget. The list then **stops**, even if shorter paths further down would fit.
3. **Scoring.** A span counts if both supports and the midpoint lie within 40 m of one shortlisted path.

Under this rule a path's value per kilometre of budget is just (1 − *r*). The map's response along the path never enters the ranking. It only decides which paths exist. So:

- **Long paths always come first.** A long, weak path away from any power line outranks a short, strong path on one, and uses more of the budget.
- **Bridged length counts twice.** It raises the score and uses up the budget, but it is not evidence.
- **One long path can end a list.** With the stop rule, a high-ranked path that does not fit removes everything below it. At the 0.305 budget one training shortlist was [empty for this reason](JEPA-Compare.md#budget-recomputation-before-the-freeze).

**Evidence that this now limits route recovery.** In both recent studies, better candidates turned into *fewer* shortlisted spans:

| Study | Candidates | Shortlisted | What filled the budget |
|---|---|---|---|
| [Chain screen](Chain-Significance.md#freeze-and-stage-1-screen-30-december-2026), training / inner, C vs B | 103 / 78 vs 93 / 66 | **68 / 47** vs 76 / 53 | 173 bridges, 49.1 km, against 50 and 11.9 km |
| [Shared-corridor study](Shared-Corridor-Training.md#freeze-and-stage-1-run-30-december-2026), G1, S vs A0 | 41 vs 28 | **15** vs 17 | Off-power km 38.9 against 24.7 |

All figures are summed over seeds 0–4. For A0 alone the budget binds less: 93 training candidates against 76 shortlisted, and 66 inner against 53.

## Question

Holding the budget fixed, does a ranking that weights the observed response, and does not count bridged length as value, turn more of the candidates into shortlisted spans without adding off-power length? The question matters most where the candidates have improved but the shortlist has not.

## The arms

All arms use the same candidate paths on each map and the same budget, scoring and tolerances. They differ only in the score used to rank paths and in how paths are admitted.

| Arm | Score | Admission |
|---|---|---|
| **F**, frozen | *L* × (1 − *r*) | Stop |
| F-skip | *L* × (1 − *r*) | Skip: a path that does not fit is passed over, and the next is tried |
| **E**, evidence | *L*ₒ × *m̄* × (1 − *r*) | Skip |
| D, density (sensitivity) | (*L*ₒ / *L*) × *m̄* × (1 − *r*) | Skip |

- ***L*ₒ** is the observed length: the length of the path's own ridge pieces, bridges excluded.
- ***m̄*** is the mean map value sampled every 10 m along those pieces, ignoring missing cells. A path with no finite sample scores 0.
- ***r*** is unchanged from the frozen ranking. Every path still uses its full length *L* in the budget.
- **No fitted parameters.** Every score is fixed by this text, so nothing is tuned on the maps.

**D1, the candidate ranking.**
- *Proposed.* E is the one candidate. F-skip separates the admission rule from the score. D is a sensitivity, reported but never chosen from.
- *Why E rather than D.* D ranks by value per kilometre and favours short, bright fragments, which cannot cover a span of about 280 m.
- *Alternative.* A ranking learned on training paths, for example the probability that a path lies on a mapped power line. That needs a fit, out-of-fold scores and its own protocol.

**D2, admission.**
- *Proposed.* Skip for E. Under a length budget, the skip rule is the usual greedy way to fill it.
- *Alternative.* Stop for E as well. That isolates the score but keeps the empty-list risk.

## Maps

All the maps already exist. No model is fitted.

| Set | Maps | Spans | Gap between candidates and shortlisted under F |
|---|---|---|---|
| **M1, baseline** | A0 seeds 0–4, grouped training and inner | 185 training, 62 inner | 17 training, 13 inner |
| **M2, chains** | The chain arm C at ε = 0 on the same A0 maps | Same | 35, 31 |
| **M3, stronger maps** | Shared-corridor S and U: fold-0 maps for G1 and final-fit maps for inner, seeds 0–4 | 151 G1, 62 inner | S 26 and 25; U 26 and 31 |

A ranking can only reorder paths that exist, so the gap is the most any arm can gain on a map. The gap figures above come from released results.

**D3, map sets.**
- *Proposed.* M1 checks that E does no harm to the operational baseline. M2 and M3 test whether E controls the competition where it was observed.
- *Note.* M2 and M3 were chosen because they showed the problem. Gains there show that E addresses that problem in these maps, not that it improves detection.

## Measures

- **Primary.** For each map, spans shortlisted by E minus F, summed over seeds 0–4.
- **Secondary**, each arm and map:
  - all candidates, as a check that they equal F's;
  - coverage at 60 m;
  - unbridged coverage;
  - shortlisted km, in total, off power (beyond 40 m of a mapped power way) and by LAS reference class (power, road, other);
  - bridges and bridged km in the shortlist;
  - shortlisted paths and their median length;
  - empty shortlists, and paths longer than their area's budget.

## Gate

**D4. E is carried forward only if all of these hold, summed over seeds 0–4:**

1. **No harm on the baseline (M1).** E − F ≥ 0 in training and in inner.
2. **Gain where the competition was seen (M2 and M3).** Pooled over the six map groups (C training and inner; S G1 and inner; U G1 and inner), E − F ≥ +20. It must be positive in each of C, S and U, and positive in at least 4 of 5 seeds when pooled.
3. **Stability.** The pooled M2 and M3 sum stays > 0 with any one training line system, and any one inner component, omitted.
4. **Off-power length.** Pooled over all maps, off-power km in E's shortlists is at most 1.10 × F's.

*Proposed* thresholds. The pooled gap in M2 and M3 is 174 spans, so +20 recovers about an eighth. F-skip and D are reported and cannot meet the gate.

## Stages

```mermaid
flowchart TD
  A["0. Build and reproduce<br/>F equals the released flags on M1, M2 and M3"] --> B{"User approves<br/>freeze"}
  B --> C["1. Screen, once<br/>F, F-skip, E and D on every map"]
  C --> D{"Gate"}
  D -->|not met| E["Stop. Record"]
  D -->|met| F["2. Test on new areas<br/>separate protocol"]
```

### Stage 0: build and reproduce

- **Code and tests.** Unit tests on synthetic paths check that:
  - a long path with low response ranks below a shorter strong one under E, and above it under F;
  - bridged length does not raise E;
  - skip admits a shorter path after one that does not fit, and stop does not;
  - D ranks a short bright fragment first;
  - each gate condition can fail on its own.
- **Reproduction. Stop on any difference.**
  - *M1.* F gives exactly the released Stage 2 `all` and `primary_stop` flags for A0 seeds 0–4.
  - *M2.* F on the C@0 paths equals the chain screen's C@0 flags (`raw.json` `fb14a204…`).
  - *M3.* F on the S and U maps equals the shared-corridor flags (`raw.json` `7ea16536…`).
  - *Candidates.* E's and D's `all` flags equal F's on every map, because the candidates are shared.
- **Data.** Open no outer map. Read no E, F-skip or D shortlist before the freeze.

### Stage 1: screen, once

Freeze the code, this file, the input hashes and the reproduction. Run every arm on every map once. Save raw per-span flags and path tables before any summary, then the gate result.

### Stage 2: new areas

Any ranking change would alter every earlier comparison scored with the frozen search. Adopting it needs a test on areas never used. That needs a new geography or a changed exclusion rule, which is still the open choice (D6 of the chain protocol).

**D5, past results.**
- *Proposed.* Earlier verdicts stay as they were scored. Nothing is re-ranked retrospectively, and E is not used to revisit any closed comparison.

**D6.** The user approves the freeze, Stage 1 and any test as separate steps. *Proposed*, as for earlier studies.

## Expectation, recorded in advance

- **M1.** Within ±3 spans, since most A0 candidates already reach the shortlist.
- **M2.** The clearest gain, because E removes bridged length from the score.
- **M3.** Uncertain. If S's extra off-power responses are as strong as its on-power ones, *m̄* will not separate them, and the gain will be small.

## Limits

- **Reused areas.** All maps are on development areas, and M2 and M3 were chosen after they showed the problem. The screen can stop E, but cannot show that E improves detection.
- **One cluster.** G1 is one linked cluster. M3 uses only G1 and inner.
- ***m̄* uses the same map.** It comes from the map that produced the candidates, so a map that is wrong everywhere is not corrected. The road term is the only independent evidence.
- **Skip changes budget use.** Skip usually fills more of the budget than stop. Used km are reported beside every count.
- **Reference.** OSM is a weak reference. Off-power length mixes false paths with unmapped real lines.

## Outputs

`runs/budget-ranking-<date>/` holds the reproduction, the freeze, raw flags and path tables per arm and map, and the gate result. Record each run here. Add a case note to the research vault only after the user has reviewed the result.

## Stage 0 run, 30 December 2026

The user approved revision 1 (`daf3f46a…`, merged at `a9f50d2`) and asked for Stage 0.

**Code.** [`subgrid/budget_ranking.py`](../subgrid/budget_ranking.py) and its [tests](../tests/test_budget_ranking.py). It has three commands. `reproduce` is Stage 0. `freeze` and `screen` are Stage 1, built but not run. The nine new tests use synthetic paths and maps, and check that:

- a long weak path loses to a short strong one under E but not under F or F-skip;
- bridged length raises F but not E;
- skip admits a shorter path after one that does not fit, and stop does not;
- D ranks a short bright fragment first and E does not;
- the road probability discounts every score;
- the mean map value ignores missing cells, and is 0 when none is finite;
- each gate condition can fail on its own;
- the summary works end to end, including the omission of systems and components.

All 279 tests passed.

**Reproduction.** 18:32:53–18:34:29 UTC, exit 0. `reproduce.json` `912fa694787290191f14b8d50389b59cd58ff2d6aeb470b689cb78715afce09a`, 137 input hashes. These include the chain `raw.json` `fb14a204…` and the shared-corridor `raw.json` `7ea16536…`, `fits.json` `fe80dec6…` and the 20 S and U maps.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -u -m subgrid.budget_ranking reproduce --out runs/budget-ranking-20261230/reproduce
```

F equalled the released flags for every span and map:

| Set | Span–map pairs checked | Against | F candidates / shortlisted, training or G1 | Inner |
|---|---:|---|---|---|
| M1, A0 seeds 0–4 | 1,235 | Stage 2 `all` and `primary_stop` | 93 / 76 | 66 / 53 |
| M2, chain C at ε = 0 | 1,235 | Chain screen C@0, all four flags | 103 / 68 | 78 / 47 |
| M3, S | 2,130 for S and U together | Shared-corridor flags, all four | 41 / 15 | 75 / 50 |
| M3, U | | | 47 / 21 | 102 / 71 |

- E, F-skip and D had exactly F's candidates on every map.
- Their shortlists were computed in memory in order to check the candidates, but were neither counted nor saved.
- The pooled gap between candidates and shortlisted spans in M2 and M3 is 174, as the protocol states.
- No outer map was opened.

**How the code reads the protocol.**

- **Mean value.** *m̄* is sampled every 10 m from 5 m along each observed piece, or at the midpoint of a piece shorter than 10 m.
- **Ties.** Paths with equal scores keep their path order, as `jepa_compare.rank_paths` does.
- **Stability.** Omission units are training line systems and inner components, taken from the Stage 2 rows as in the chain screen.
- **Reference class.** Classes for shortlisted paths come from `moss_las_eval.seg_truth`.

**Next.** The freeze, which needs the user's approval (D6). This record changes the protocol file, so `freeze` will record it as no longer equal to the approved hash. The text above this section is unchanged.

## Freeze and Stage 1 screen, 30 December 2026

The user approved the freeze and one screen run.

**Freeze.** 18:37:48–18:38:00 UTC, exit 0, source `4bb88c8`. `freeze.json` `220980d3279eb1fb53ffea3f73c72b287372939f90c8aa26705fc00795aa4d1e`, 157 input hashes, including the LAS labels. The protocol is recorded as no longer equal to the approved hash, because of the appended Stage 0 record.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -u -m subgrid.budget_ranking freeze --reproduce runs/budget-ranking-20261230/reproduce --out runs/budget-ranking-20261230/freeze
```

**Screen, once.** 18:38:04–18:39:49 UTC, exit 0, log `runs/budget-ranking-20261230-screen.log`. The marker records the start at 18:38:08 from that freeze. F again equalled the released flags on every map. `raw.json` `0f811810…` was saved before the summary. `summary.json` `5f7a911d…`, `result.json` `c9c68119…`.

```sh
.venv/bin/python -B -u -m subgrid.budget_ranking screen --freeze runs/budget-ranking-20261230/freeze --out runs/budget-ranking-20261230/screen
```

### Gate (D4): met

| Condition | Result | Needed |
|---|---|---|
| 1. M1, E − F | Training **+2**, inner **+4** | ≥ 0 each |
| 2. M2 and M3, E − F pooled | **+51**: C +26, S +18, U +7 | ≥ +20, each family > 0 |
| Pooled per seed | +13, +11, +10, +10, +7 | > 0 in ≥ 4 seeds |
| 3. Smallest pooled sum with one unit omitted | +22 (inner component 16) | > 0 |
| 4. Off-power km, all maps | F 376.0, E 396.2, ratio **1.054** | ≤ 1.10 |

**E is carried forward under the protocol.** The next step is a test on new areas, under a separate protocol (Stage 2).

### Descriptive, from the saved outputs

Spans shortlisted, summed over seeds 0–4:

| Map group | Candidates | F | F-skip | **E** | D (sensitivity) |
|---|---:|---:|---:|---:|---:|
| M1 A0, training | 93 | 76 | 77 | **78** | 71 |
| M1 A0, inner | 66 | 53 | 53 | **57** | 57 |
| M2 C, training | 103 | 68 | 72 | **81** | 65 |
| M2 C, inner | 78 | 47 | 48 | **60** | 59 |
| M3 S, G1 | 41 | 15 | 15 | **20** | 28 |
| M3 S, inner | 75 | 50 | 52 | **63** | 55 |
| M3 U, G1 | 47 | 21 | 22 | **25** | 24 |
| M3 U, inner | 102 | 71 | 71 | **74** | 51 |

- **The skip rule alone explains little.** F-skip gained 8 of E's 51 pooled spans in M2 and M3, and 1 in M1.
- **Budget use.** Pooled over the eight groups, used km were F 647, F-skip 711 and E 709.
  - The off-power share of used km was F 58%, F-skip 60% and E 56%.
  - No shortlist was empty, and no path exceeded its area's budget.
- **Bridges in the shortlist.**
  - C training: F 89 bridges and 22.3 km; E 60 and 12.1 km.
  - C inner: F 84 and 26.8 km; E 42 and 8.7 km.
- **Shortlisted km by LAS reference class, power.** F to E rose in every set: A0 83.9 → 89.6, C 72.8 → 92.3, S 57.3 → 69.4, U 64.4 → 71.7. Road km stayed within ±2 km.
  - F's figures equal the chain screen's B (83.9) and C@0 (72.8), as a cross-check.
- **Coverage at 60 m and unbridged coverage** rose with E in every group.
- **D was mixed.** It shortlisted 28 G1 spans in S, but lost in M1 training (71 against 76) and in U inner (51 against 71). As a sensitivity it cannot be chosen.

### Interpretation

- **Ranking by evidence controls the budget competition in these maps.** *Observation.* E turned 51 more of the 174 unshortlisted candidates into shortlisted spans. It did so at the same budget, with half the bridged length in chain maps and more power km. Off-power length rose by 5% in total, but fell as a share of the budget used. Most of the gain comes from the score, not from the skip rule.
- **The losses in the last two studies were largely budget losses.** *Observation.* Under E, the chain arm shortlisted 81 training and 60 inner spans, against 78 and 57 for A0 under E. The shared-area arm S shortlisted 20 G1 spans, against 17 for A0 under F. *Calculated after the screen; these comparisons were not planned and enter no decision.* *Interpretation.* Better candidates and stronger maps can help once the ranking stops rewarding length alone.
- **The baseline barely changes.** *Observation.* E adds 2 training and 4 inner spans on A0, within the expectation recorded in advance.

### Limits

- **Reused areas.** All maps are on development areas, and M2 and M3 were chosen because they showed the problem. The screen supports a test of E on new areas. It does not show that E improves detection.
- **The same map.** *m̄* comes from the map that produced the candidates.
- **Off-power length.** It mixes false paths with unmapped real lines, and OSM is a weak reference.
- **Past results.** Under D5, earlier verdicts stay as they were scored.
