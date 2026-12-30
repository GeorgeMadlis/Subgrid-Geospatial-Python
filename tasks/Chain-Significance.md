# Does testing significance on linked chains recover fragmented routes?

**Protocol, revision 1, 30 December 2026. Approved by the user the same day, with D1–D7 as proposed.** Nothing has been run at approval. Where the text below says *proposed*, read *approved*.

Follows the [strong-span trace](Strong-Span-Trace.md). It changes one rule of the frozen extraction and keeps everything else.

## Question

The frozen extractor tests significance on each piece alone, then links the pieces that pass. Along many mapped lines the ridge breaks into short pieces, and a piece of 3–4 samples cannot pass. Would linking first, then testing the linked chain, recover more spans at the same inspection budget, without joining across real breaks?

## What is known

- **Trace.** For the 26 strong never-found G2 spans, 30 of 52 lost positions fell at the significance cut, and no single piece reached a whole span. Rejected pieces near lost positions had a median of 3 samples and log₁₀ NFA 4.36. 11 of the 26 had pieces near all three positions before the cut. This arm cannot recover the other 15.
- **Strong found spans lose positions the same way.** A chain test could change many routes, not just the never-found ones.
- **Joins.** In Stage 0, 8 of 11 connection losses had no permitted chain. No verified line ends or breaks exist. The 80 audit chips sample LAS detections, are unlabelled and cannot measure false joins.
- **Refit noise.** Across A0 seeds 1–4, one arm's span counts varied by 3–7. Arms B and C below share each map, so their difference within a seed has no refit noise. Differences across seeds reflect the map.

**Expectation, recorded in advance.** C covers more training and inner spans than B. It also adds off-power length and bridges, some across real breaks. Of the 26 strong never-found G2 spans it recovers at most 11, and probably fewer, because greedy linking may join the pieces differently.

## The two arms

Both use the frozen ridge, hysteresis and internal-linking steps. That produces pieces after the length and width checks, the extractor's `keep_all` output.

| | B, frozen | C, chain test |
|---|---|---|
| Pieces linked | Those with log₁₀ NFA < 0 | **All** pieces |
| Linker | `linked_corridors.paths`, gap ≤ 3 × 278.85 m | Same, unchanged |
| Significance | Per piece, before linking | **Per linked path**, after linking |
| Ranking and shortlist | Length × (1 − median MOSS road probability); stop before the first path over 0.5572 km per valid km² | Same |
| Scoring | Both supports and the midpoint within 40 m of one path | Same |

**Chain significance (C).** The frozen `linear_v4.nfa_log10` is applied to the whole linked path, bridges included:
- **Samples.** One every 20 m along the full path. A sample on a bridge counts in *n* and succeeds only if the map there meets the usual rule: centre ≥ τ and at least one flank < τ. Gaps therefore cost evidence.
- **Width.** The flank offset uses the length-weighted median width of the path's pieces (`width_m`).
- **Other settings.** τ values, *q*_τ and the number of tests are as frozen (H × W × 16 orientations × 5 τ). A path is kept if its log₁₀ NFA < ε.

**D1, number of tests.**
- *Proposed.* Keep the frozen count. The linker uses each piece at most once, so it tests no more objects than there are pieces. The frozen extractor already tests internally linked chains with the same count.
- *Sensitivity, reported, never chosen from.* ε = −2 and −4, as if there were 100 or 10,000 times more tests.

**D2, paths that fail as a whole.**
- *Proposed.* A failing path is discarded, even if some of its pieces would pass alone. C is then a pure change of rule.
- *Reported.* Every span that B covers and C loses, with its cause.
- *Alternative.* Keep a failing path's individually passing pieces, linked as in B. That hybrid is harder to interpret and changes the budget competition.

## Stages

```mermaid
flowchart TD
  A["0. Build and reproduce<br/>B equals the released Stage 2 flags for A0 seeds 0-4"] --> B{"User approves<br/>freeze"}
  B --> C["1. Development screen, once<br/>training and inner, A0 seeds 0-4"]
  C --> D{"Gate"}
  D -->|not met| E["Stop. Record"]
  D -->|met| F["2. Blinded orthophoto audit of bridges<br/>by the user"]
  F --> G{"Safety rule"}
  G -->|not met| E
  G -->|met| H["3. Test on new areas<br/>separate protocol"]
```

### Stage 0: build and reproduce

- **Code and tests.**
  - Implement C in a new module.
  - Unit tests on synthetic maps: a chain of short pieces passes when the pieces sit on one line; scattered pieces with long gaps fail; a bridge sample counts as a failure where the map is low.
- **Reproduction.** B must give exactly the released `all` and `primary_stop` flags of Stage 2 (`spans.csv` `079b3eb8…`) for A0 seeds 0–4, training and inner. Otherwise stop.
- **Data.** Open no outer map. Read no C result before the freeze.

### Stage 1: development screen

- **Spans and maps.** The 185 training and 62 inner WP0 spans. Grouped A0 seed 0 (`08a7a794…`, `482b8a23…`) and A0 seeds 1–4 from Stage 2. Both arms run on every map, once.
- **Primary measure.** Spans shortlisted at the primary stop (40 m), C minus B, on the same map.
- **Secondary measures**, for each arm and map:
  - all candidates;
  - unbridged coverage;
  - coverage at 60 m;
  - shortlisted km more than 40 m from any mapped power way;
  - km by reference class (power, road, other);
  - number of bridges and their total length in the shortlist.
- **Descriptive only.** Recovery of the 26 strong never-found G2 spans and the 11 that had pieces before the cut. These were chosen by looking at these maps, so they never enter the gate.

**D3, gate. C advances to Stage 2 only if all of these hold:**

1. **Training.** Summed over seeds 0–4, C − B shortlisted ≥ +10 (*proposed*), and C − B > 0 in at least 4 of 5 seeds.
2. **Inner.** The same, with sum ≥ +5 (*proposed*).
3. **Stability.** Each sum stays > 0 with any one line system omitted, and in inner with any one component omitted.
4. **Off-power length.** Pooled shortlisted km beyond 40 m of a mapped power way rises by no more than 25% (*proposed*).

Anything else stops C under this design. The ε sensitivities and 60 m results are reported but cannot meet the gate.

### Stage 2: blinded bridge audit

The proxy measures cannot tell a false join from an unmapped real line. The user checks bridges on orthophotos, as in the never-found check.

- **Sample.** From the seed-0 shortlist of both arms, all bridges longer than 15 m. Draw *n* from bridges only C makes and *n* from bridges both arms make, shuffled with a fixed seed. The arm is hidden. **D4:** *n* = 30 each, *proposed*.
- **Record**, one row per bridge with an X-GIS link to its extent:

  | Column | Values |
  |---|---|
  | `continues` | `yes` (a line or clearing runs across the gap) / `no` / `unsure` |
  | `what` | `power`, `road`, `forest edge`, `other` |
  | `photo_year` | year |
  | `note` | free text |

- **D5, safety rule.** C passes if the share of `no` among C-only bridges is at most the share among shared bridges plus 0.10 (*proposed*). Also report the share of `power`, and Wilson 95% intervals.

### Stage 3: new areas

Every qualifying Estonian window has been used under the current exclusion, so a fresh test needs a new geography or a changed exclusion rule. **D6** is that choice. It belongs to a separate protocol and is not settled here.

## Running once

- Freeze the code, this file, the input hashes and B's reproduction before Stage 1.
- Stage 1 creates its marker with an exclusive file operation, saves raw per-span flags and path tables for both arms before any summary, then saves the gate result.
- **D7.** The user approves the freeze, Stage 1, the audit and any test as separate steps. *Proposed*, as for earlier studies.

## Limits

- Stage 1 uses reused development areas. It can stop C but cannot show that C improves detection.
- One component holds 151 of the 185 training spans. Inner has 62 short spans in 4 systems, one per component.
- Greedy linking on more pieces changes which pieces are joined, so C can lose routes B finds. The gate counts net change, and losses are reported.
- Chain significance and the shortlist interact: longer chains rank higher by length. The road discount and the gap samples partly offset this, but no rule controls it directly.
- An orthophoto audit is not a field check, and 30 bridges per stratum give wide intervals.
- The 15 strong spans lost before the cut, at the hysteresis region, ridge mask or branch steps, are outside this question.

## Outputs

`runs/chain-significance-<date>/` holds the reproduction check, the freeze record, per-span flags and path tables for each arm and map, the gate result, the audit sample and the audit record. Record each run here. Add a case note to the research vault only after the user has reviewed the result.

## Stage 0 run, 30 December 2026

The user approved revision 1 (`8b731bb0…`, merged at `0a00fba`) and asked for Stage 0.

**Code.** [`subgrid/chain_significance.py`](../subgrid/chain_significance.py) and [tests](../tests/test_chain_significance.py) at `2eab649`. It has three commands: `reproduce` (Stage 0), and `freeze` and `screen` (Stage 1, built but not run). The 12 new tests use synthetic maps and check that:
- a chain of short pieces on one line passes while each piece fails alone;
- scattered pieces with long gaps fail;
- bridge samples count as failures where the map is low;
- each gate condition can fail on its own;
- arm B's scoring equals `jepa_compare.score_map`;
- arm C, the path table and the summary run end to end.

All 254 tests passed.

**Reproduction.** Command, 13:36:50–13:37:27 UTC, exit 0:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -u -m subgrid.chain_significance reproduce --out runs/chain-significance-20261230/reproduce
```

`reproduce.json` `0f14839d2dbe3f8d174421b6d144157ce66735d7b28f2bea4aa8560d28540264`. For A0 seeds 0–4, training and inner, arm B's whole result dictionary equalled `score_map` in every area. Its `all` and `primary_stop` flags equalled Stage 2 `spans.csv` (`079b3eb8…`) for every span. Candidates / shortlisted:

| Seed | Training | Inner |
|---|---|---|
| 0 | 21 / 19 | 15 / 11 |
| 1 | 19 / 14 | 15 / 12 |
| 2 | 16 / 14 | 12 / 10 |
| 3 | 18 / 14 | 11 / 7 |
| 4 | 19 / 15 | 13 / 13 |

These agree with R26: seed 0 is 21 / 19 and 15 / 11; the five-seed means are 18.6 / 15.2 and 13.2 / 10.6. Arm C ran on no real map. No outer map was opened.

**Next.** The freeze, which needs the user's approval (D7). This record changes the protocol file, so `freeze` will record it as no longer equal to the approved hash. The text above this section is unchanged.

## Freeze and Stage 1 screen, 30 December 2026

The user approved the freeze and one screen run.

**Freeze.** 13:45:32–13:45:43 UTC, exit 0, source `c12348f`. `freeze.json` `d086e83464238587879dfba98b46eb3d234ecc3190d2791d635022ddea9d5752`, 154 input hashes. The protocol is recorded as no longer equal to the approved hash, because of the appended Stage 0 record.

```sh
.venv/bin/python -B -u -m subgrid.chain_significance freeze --reproduce runs/chain-significance-20261230/reproduce --out runs/chain-significance-20261230/freeze
```

**Screen, once.** 13:45:48–13:47:15 UTC, exit 0. The marker records the start at 13:45:51 from that freeze. `raw.json` `fb14a204…` was saved before the summary. `summary.json` `b9647b15…`, `result.json` `c4a3249c…`.

```sh
.venv/bin/python -B -u -m subgrid.chain_significance screen --freeze runs/chain-significance-20261230/freeze --out runs/chain-significance-20261230/screen
```

### Gate (D3): not met

| Condition | Training | Inner |
|---|---|---|
| C − B shortlisted, seeds 0–4 | −2, −2, −1, 0, −3 | −2, −4, +1, +3, −4 |
| Sum (needed) | **−8** (≥ +10) | **−6** (≥ +5) |
| Positive seeds (needed) | 0 (≥ 4) | 2 (≥ 4) |
| Minimum sum with one system omitted | −14 | −7 |
| Off-power km, pooled | B 98.3, C 104.2, ratio 1.06 (≤ 1.25): passes | |

**Under the protocol, C stops under this design.** Stage 2 (the bridge audit) does not start.

### Descriptive, from the saved outputs

Spans by arm, summed over seeds 0–4, as candidates / shortlisted:

| Arm | Training | Inner |
|---|---|---|
| B | 93 / 76 | 66 / 53 |
| C, ε = 0 | 103 / 68 | 78 / 47 |
| C, ε = −2 (sensitivity) | 103 / 83 | 76 / 47 |
| C, ε = −4 (sensitivity) | 103 / 88 | 74 / 55 |

Paths, pooled over the 10 maps, *calculated after the screen from `raw.json`*:

| | Paths | Candidate km | Shortlisted paths | Median length | Median observed share | Bridges in shortlist |
|---|---:|---:|---:|---:|---:|---|
| B | 1,232 | 421 | 347 | 469 m | 1.00 | 50, 11.9 km |
| C, ε = 0 | 1,387 | 611 | 241 | 694 m | 0.87 | 173, 49.1 km |
| C, ε = −4 | 668 | 372 | 241 | 674 m | 1.00 | 135, 33.4 km |

- **Shortlisted km by reference class**, B / C at ε = 0: power 83.9 / 72.8, road 24.8 / 23.0, other 75.0 / 82.3.
- **Lost by C.** 42 span–map pairs shortlisted by B were not shortlisted by C at ε = 0.
- **Strong never-found G2 spans.** The frozen measure, seed 0, recovered 0 of 26 in every arm. Across any seed, *calculated after the screen*, C made 3 candidates and shortlisted 2 (3 at ε = −4). All 3 are among the 11 with pieces before the cut.

### Interpretation

- **The chain test finds more spans, but the shortlist loses them.** *Observation.* C at ε = 0 added candidates in both partitions (+10 and +12 summed). It shortlisted fewer, because its paths are longer and carry far more bridge length. Ranked by length under a fixed budget, they displace shorter, well-observed paths. The protocol's limits anticipated this interaction, and no rule controlled it.
- **Stricter chains did better.** *Observation, sensitivity only.* At ε = −4, C shortlisted 88 training spans against B's 76, and 55 inner against 53, with less candidate length than B. By the protocol, the sensitivities cannot meet the gate. *Hypothesis.* The weak, gap-filled chains that pass at ε = 0 cost budget. A stricter cut, or ranking that discounts bridges, might keep C's candidate gain. Either would be chosen after seeing these results on reused areas, so it needs a new protocol and new areas.
- **The never-found spans are mostly not recovered.** *Observation.* At most 3 of the 26 became candidates in any seed. Fragmentation before the cut explains part of their loss, but joining the fragments does not recover most of them under the frozen linker and ranking.

### Limits

Development areas, reused; one component holds 151 of 185 training spans. Weak OSM reference. The path statistics and any-seed recovery above were not planned measures. No bridge was audited, so false joins are unmeasured.
