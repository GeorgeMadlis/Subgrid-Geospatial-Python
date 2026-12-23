# Power corridor rescoring: decision rules (draft 2)

**Status: approved by the user on 24 December 2026, with the proposed values.** Written before any rescoring code
or result. Values marked **[approved]** were proposals in draft 2 and were accepted unchanged. Changes from draft 1
are listed in §10.

- **Question:** how many of the 154 high-voltage spans "missing at extraction" are explained by scoring each mapped
  line separately, and where were the others lost?
- **Scope:** saved maps and segments only. No training, new imagery, new areas or detector changes.
- **Sources:** [cached comparison](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/Power_Corridor_Cached_Comparison.md),
  [≥ 110 kV fresh tests](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/Power_HV_v6_Fresh_Test.md),
  [problem formulation](../../Second-Brain-Subgrid-Geospatial/01_Big_Picture/Problem_Formulation.md) (vault `c6d9ef1`);
  Python `a323b0a`. Rescoring concerns Stage A, the resolved corridor. It makes no claim about towers or conductors.

## 1. Inputs already seen

All 18 areas are spent, and every published v5, v6 and v7 result has been seen. The outcome is therefore
descriptive. **The v6 and v7 verdicts and the original 154 / 213 (72.3%) count stay on record, whatever the new
scores show.** Only their interpretation can change.

1. **Each mapped line is scored separately.** `ref_samples` samples every reference line, and `reference_lines`
   adds ETAK and OSM lines without removing duplicates. The eight v6 areas have 25,209 hv samples (252 km), but
   the cohort table lists only 137 km of ≥ 35 kV line.
2. **A crossing can count as a hit.** C uses distance alone, without direction.
3. **The three long routes in `test_v5_03` (104 spans) appear to share wide clearings.** They supply 94 of the
   154 missing spans, so the 154 are far from independent.

## 2. The object

One **corridor** is a strip carrying one or more mapped overhead lines of ≥ 110 kV (class 1, ETAK or OSM).

- **Parallel:** local directions differ by at most 20°, modulo 180°.
- **Duplicate:** parallel reference lines at most 15 m apart are one line. **[approved: 15 m]** The distribution of
  ETAK–OSM offsets is plotted at the inspection (§8), before any score is opened.
- **Same corridor:** parallel lines whose neighbours are at most 100 m apart for at least 200 m of route, provided
  the outermost lines are also at most 100 m apart. **[approved: 100 m, 200 m]**
- **Wider chains, branches and junctions** (for example lines at 0, 90 and 180 m) are not grouped automatically.
  The user groups or splits them at the inspection. Any left open are class U in Part A. Part B leaves them out and
  reports their length.
- **Envelope:** on a transect perpendicular to the corridor, the interval between its two outermost lines. For a
  single line, this is the line itself.
- **Corridor samples:** take lines in order of voltage, then length, then source ID. Sample each every 10 m. Drop
  a sample if its transect already contains a kept sample of the same corridor. Each cross-section counts once.
- **Corridor system:** corridors that share a mapped line. This is the unit for counting independent evidence.

The envelope comes from mapped lines only. NDVI and WorldCover are not used to draw it: both are detector inputs,
and NDVI shows almost no contrast in `test_v5_03`.

## 3. Scoring variants

Each variant changes one thing. T is the distance allowed beyond the envelope.

| Variant | Change from the row above | T | Role |
|---|---|---:|---|
| S0 | none: present scorer | 40 m | reproduce the saved scores |
| D | duplicates removed | 40 m | effect of double counting |
| G | transect matching instead of raster distance | 40 m | effect of the matching method |
| S1 | lines grouped into corridors | 40 m | effect of the object definition |
| **S2** | detection within 20° of the corridor | 40 m | **primary** |
| S3 | wider tolerance | 60 m | stability check |

- **C:** share of reference samples (corridor samples from S1 on) whose transect meets a detected line inside the
  envelope plus T.
- **K:** share of all valid detection samples inside the envelope plus T. S2 and S3 also require the direction
  test. A sample more than 40 m from every hv line counts only if no other positive class matches it, so a road
  is not newly credited as power.
- **Duplicated detections:** report detected length per km of corridor hit. Tracing both edges must not look like
  a gain.
- **Sensitivity:** repeat S2 with grouping limits of 50, 75 and 150 m. This does not feed the decisions.

**S2 measures agreement with a mapped corridor, not recognition of the physical clearing.** For an isolated line
the envelope is the line itself, so a detected clearing edge 80 m away fails both S2 and S3. For every span
position, therefore, also record the signed offset to the nearest parallel detection within 150 m.

**Why T stays at 40 m.** It keeps the change of object separate from a looser tolerance. It also equals the
protection zone Elering gives for 220 and 330 kV lines, 40 m each side; for 110 kV the zone is 25 m
([Elering](https://elering.ee/en/node/8), accessed 24 December 2026). The zone is a legal strip, not a measured
clearing width.

## 4. Chance control

- Shift every envelope sideways by ±300, ±400 and ±500 m and score it in the same way.
- Drop shifted positions outside the valid area, or whose zone comes within 100 m of a mapped power line.
- Match real and shifted samples: each real span is compared only with its own remaining shifts, and each span has
  equal weight.
- Report how many positions remain. If fewer than half remain for a corridor, mark its chance rate as unreliable.

## 5. Part A: the 154 spans

Keep the original 213 spans, their three positions (both ends and the midpoint) and the rule that different lines
may cover different positions. A position has a **pixel response** if LAS, P_v4 or power U-Net reaches 0.4 in the
S2 zone. Put each of the 154 in the first class that fits:

| Class | Test | Meaning |
|---|---|---|
| U. Unresolved | a position has invalid pixels, or its corridor grouping was left open | cannot be judged |
| A. Scoring | an extracted LAS line, before the NFA filter, hits under S2 at all three positions | agrees with the mapped corridor, but was scored as missing |
| B1. Other branch | a wider power candidate hits under S2 at all three | found by another branch, unused by the route search |
| B2. Response only | pixel response at all three | signal present, no usable line |
| C2 / C1 / C0 | pixel response at two / one / none | partial or no response |

- **B2 does not show that useful information was discarded.** For each B2 span, record the stage where coverage
  ends: mask, centreline, joining, length or width filter.
- **C1 and C2 can arise by chance.** If each position responds by accident 30% of the time, a span with no real
  signal is C1 in 44% of cases and C2 in 19%. Compare both with their shifted rates before reading them as partial
  evidence.
- Report which map produced each response. P_v4 responds widely, and it has no hidden layers to probe.
- Show results per corridor system, with and without `test_v5_03`. State **the number of corridor systems** first.

## 6. Part B: saved detections

Rescore the saved segments under all six variants, per area and pooled by cohort:

| Cohort | Areas | Outputs |
|---|---:|---|
| v5 test | 4 | v5 power, v5 LAS |
| v6 fresh | 8 | v6, v5, P_v4 + NFA |
| v7 fresh | 6 | v7, v6, v5, v5 at 0.55, P_v4 + NFA |

Report C, K, F, the chance rate of C and duplicated detections. State whether the order of methods changes. Do not
pool the cohorts: they were selected differently.

## 7. Decisions

**Raw counts say where spans were lost. Shifted controls say whether a class exceeds coincidence.** The classes
cover every span, so real-minus-shifted differences always sum to zero and are never compared with each other.

### Does scoring explain the losses?

| Result, out of 154 | Consequence |
|---|---|
| Class A minus its expected chance count ≥ 52 (one third) **[approved]** | Scoring explains a substantial part. Make S2 the primary score for future work and restate the baselines. |
| A + U ≤ 15 (10%), without subtracting chance **[approved]** | Separate scoring of lines explains little. Report S2 as secondary. This does not show that the clearing went unrecognised: check the offsets. |
| Anything else | Unresolved. Report both scores. The user chooses the primary score. |

### What comes next?

Let E = B1 + B2 and N = C0 + C1 + C2.

A span with no real signal can still leave class C by accident. The corrected number without a full response is
**N\* = 154 × (real share of N) / (shifted share of N)**, capped at 154 − A. E\* is what remains after A, U and
N\*. This assumes accidental responses are as common on real corridors as on shifted ones, so it is a check, not
the main result.

- **Work on extraction** if E > N and E\* > N\*.
- **Write rules for an exploratory feature probe** if N ≥ E and class C spans occur in at least three corridor
  systems. **[approved: three]**
- **Otherwise,** report the evidence as insufficient and stop.

### Stability

A decision is called **unstable**, and no action follows from it, if it changes when:

- S3 replaces S2;
- any one corridor system is left out; or
- all U spans are assigned to E, or all to N.

With seven routes and at most seven corridor systems, no confidence interval is given for Part A.

**Expectation, recorded in advance.** The published cross-sections for `test_v5_03` show the mean LAS response
peaking at only about 0.4–0.45 near the clearing edges, below the 0.6 needed to start a line. Many of its spans may
therefore fall in B rather than A. Some edges also lie close to the 40 m limit, so S2 and S3 may disagree there.

## 8. Order of work and checks

1. **Synthetic tests.** Lines 60 m apart merge and 105 m apart do not. Lines at 0, 90 and 180 m are referred to the
   user. Parallel overlap under 200 m does not merge. ETAK and OSM copies count once. Crossing lines stay separate.
   A perpendicular detection fails S2. Lines on both clearing edges count once in C.
2. **Reproduction of S0.** 5,577 of 13,473 hv samples for v5 on the v5 areas; 25,209 hv samples and C 0.521 /
   K 0.496 for v6; C 0.322 / K 0.197 for v7. The span trace gives 154 / 10 / 17 / 11 / 21, with 94 of 104 missing in
   `test_v5_03` and 74 of the 154 reached by the wider candidates.
3. **Shared-clearing figure.** The vault says 90–100% of `test_v5_03` spans lie within 100 m of another hv line, but
   the tracked code does not contain that calculation. Recompute it after removing duplicates, which could inflate it.
4. **User inspection.** Reference-only maps of the merged corridors, the open chains and the ETAK–OSM offsets, with
   no detections, probabilities or scores shown. The user's groupings are saved and hashed.
5. **Freeze** these rules and the groupings, then open the new scores once.

A failed check stops the run. Any later change to these rules is dated and listed as a deviation.

## 9. Outputs and limits

- **Outputs:** `runs/power-corridor-rescore-<date>/` (ignored by Git) with corridors, per-span classes, offsets,
  counts, hashes and log; a run summary in `tasks/`; a short case note in the vault.
- **Limits:** agreement with maps is not field verification. ETAK and OSM may share omissions. The distance and
  angle limits are choices, not measurements. Shifted zones may cross different land cover from the real corridor.
- **Deferred:** feature probing, JEPA, counting and any training, until the user has reviewed this result.

## 10. Changes from draft 1

| Change | Origin |
|---|---|
| Raw counts choose the next step; net shares are no longer compared with each other | ChatGPT review: draft 1 had an error |
| Class C split into C0, C1 and C2; class U added; B2 reworded and traced by stage | ChatGPT review |
| 100 m cap on the whole corridor, 200 m overlap, wider chains go to the user | ChatGPT review |
| Variants D and G; offsets recorded; S2 described as map agreement | ChatGPT review |
| Chance-corrected N\*; warning that C1 and C2 arise by chance | Claude |
| 15 m duplicate limit; corridor systems as the independent unit | Claude |
| Decisions must survive S3, leave-one-out and both assignments of U | Claude, extending draft 1 |
