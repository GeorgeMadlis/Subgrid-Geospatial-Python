# Where does extraction lose spans with a strong response?

## Plan recorded before the check, 30 December 2026

Follows the [never-found result](Never-Found-Spans.md#photo-check-freeze-and-measure-30-december-2026) and the user's request to start the extraction trace. Descriptive. No model is fitted, and no threshold, filter, linker or ranking is changed or tried.

**Question.** In G2, 26 of 42 never-found spans reach 0.4 within 40 m at both supports and the midpoint in A0 seed 0, yet none was a candidate in any of the 26 Stage 2 maps. At which stage of the frozen extraction were they lost?

**Population.**

- The 26 spans with `group = G2`, `never_found = True` and `strong_A0_s0 = True` in never-found `measures.csv` (`ab722668…`): 10 training and 16 inner, from 8 line systems.
- For comparison: the 49 strong *found* G2 spans, and the 21 strong never-found G1 spans. These are descriptive only.

**Maps.** A0 seed 0 only: grouped training out-of-fold `P_v4_train_oof.npz` (`08a7a794…`) and inner `P_v4_inner_val.npz` (`482b8a23…`). These are the maps behind the A0 rows of the Stage 0 trace and the never-found measure. Outer rows and every other arm are not read into the analysis. The saved Stage 0 CSV holds released outer rows, so they are filtered out on reading.

**Stages**, as defined in [`jepa_stage0.trace`](../subgrid/jepa_stage0.py) with a 40 m tolerance:

| Stage | Meaning |
|---|---|
| `raw_any` | Every position lies near some ridge branch after non-maximum suppression and 0.4/0.6 hysteresis |
| `raw_one` | One raw branch reaches all three positions |
| `extracted_any` | Every position lies near some piece after internal linking, length and width checks and the significance cut |
| `extracted_one` | One extracted piece reaches all three |
| `candidate` | One linked path reaches all three |

### Step A: saved flags

Read the A0 rows of the Stage 0 trace (`runs/jepa-stage0-20261226/spans.csv`, manifest `8a5889a8…`). Check that its hash matches the manifest, that `candidate = 0` for all 26 spans, and that every span is present once. Assign each span to the first loss:

1. **No raw branch.** `raw_any = 0`: a strong peak with no ridge branch near at least one position. The loss is at suppression or hysteresis.
2. **Raw, then lost in extraction.** `raw_any = 1` and `extracted_any = 0`.
3. **Extracted pieces, but separate.** `extracted_any = 1` and `extracted_one = 0`, with no linked path reaching all three.
4. **Other.** Any other pattern is reported as it is.

Report counts by partition and line system, and without `inner_val/S3`, which holds 8 of the 26 spans. For the comparison groups, report the same flags.

### Step B: only if step A leaves losses in category 2

Extend [`ridge_filter`](../subgrid/ridge_filter.py) to the inner A0 map, with tests, and reuse its classification for spans lost in extraction:

- lost before the significance cut;
- near separate pieces only before the cut;
- one piece near all three before the cut.

Report the lengths, sample counts and log₁₀ NFA of rejected pieces that reached a lost position. Match all proximity flags to the saved trace first.

For category 1, report the distance from each lost position to the nearest raw branch and the map value there. For category 3, report the gap between pieces at the lost position.

## Limits, stated in advance

- 26 spans in 8 systems, in reused areas. Inner validation has been seen before. OSM is a weak reference.
- "Strong" uses a 40 m disc. A raw branch must lie within 40 m of the position, so the two can differ for a peak near the edge of the disc.
- This describes where spans are lost. It cannot show that any change would recover them without false joins.

## Run, 30 December 2026

**Step A** joined the saved Stage 0 flags (`spans.csv`, matching its manifest `8a5889a8…`) to never-found `measures.csv` (`ab722668…`). It found `candidate = 0` for all 26 spans. Category 2 was not empty, so step B ran.

**Step B.** [`subgrid/strong_trace.py`](../subgrid/strong_trace.py) and [tests](../tests/test_strong_trace.py) at `79eeb93`. 242 tests passed. Command, 13:04:24–13:04:34 UTC, exit 0:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -u -m subgrid.strong_trace --out runs/strong-span-trace-20261230
```

`summary.json` `aa068f6b…`, `detail.json` `1dae74bb…`. Checks that passed:
- In every area traced, the frozen significance cut reproduced the frozen pieces.
- Position flags before and after the cut matched the saved trace (`trace.csv`, manifest `a7afb330…`).
- Training reasons matched the Ridge-Filter `detail.json`.

Only the A0 maps `08a7a794…` and `482b8a23…` were opened.

**Deviations from the plan.**

- *Category 1 loss points.* The positions are taken from the saved trace's per-position flags: valid, ≥ 0.4, hysteresis region, ridge mask, branch, before the cut and after it. The plan named only the distance to the nearest raw branch, which is also reported.
- *Ordering.* A cell ≥ 0.6 inside the 40 m disc is not treated as a required step, because hysteresis connects to one anywhere.
- *Not reported.* The gap between pieces for category 3 (one span) was not computed.

### Observations

**First loss per span**, A0 seed 0:

| | Strong G2 never found (26) | Strong G2 found (49) | Strong G1 never found (21) |
|---|---:|---:|---:|
| No raw branch near some position | 13 | 4 | 16 |
| Raw branches near all positions, all lost in extraction | 12 | 17 | 5 |
| Extracted pieces near all positions, no permitted join | 1 | 0 | 0 |
| Candidate in this map | 0 | 28 | 0 |

For the 26 spans: 10 training and 16 inner. Without `inner_val/S3`, 10 / 8 / 0. No single raw branch reached all three positions for any of the 26 (`raw_one = 0`). The saved profile counts 9–15 raw branches along many spans of 200–500 m.

**First failing step per position** (3 per span):

| Step | Strong G2 never found (78) | Strong G2 found (147) | Strong G1 never found (63) |
|---|---:|---:|---:|
| Kept after the cut | 26 | 111 | 18 |
| Significance cut | **30** | 29 | 18 |
| Internal linking, length or width | 6 | 1 | 0 |
| Ridge mask (suppression) | 8 | 4 | 10 |
| Outside the hysteresis region | 7 | 2 | 16 |
| Branch | 1 | 0 | 1 |

- **No single rejected piece reached all three positions** in any population. Relaxing the cut alone would not give one covering piece.
- **Rejected pieces near lost positions, counted once per area.** 44 pieces, median 76 m, 3 samples, log₁₀ NFA 4.36. Three are below 1 and six below 2. The near misses are long:

| Area | Length | log₁₀ NFA |
|---|---:|---:|
| `dev_11` | 432 m | 0.38 |
| `dev_13` | 157 m | 0.45 |
| `dev_11` | 226 m | 0.48 |
| `dev_25` | 236 m | 1.28 |
| `dev_02` | 213 m | 1.29 |
| `dev_22` | 116 m | 1.40 |

  The comparison groups: strong found G2, 28 pieces with a median of 3.82. Strong G1 never found, 17 pieces with a median of 5.09, none below 1.
- **Positions lost at the region, mask or branch steps** (16). The nearest raw branch lies 44–141 m away, median 69 m: present, but beyond the 40 m tolerance. The seven positions outside the region peak at 0.44–0.55, with no ≥ 0.6 cell in the disc.

### Interpretation

- **Fragmentation is the main loss.** *Interpretation.* Along these spans the ridge breaks into many short pieces before any filter. The significance cut then removes most of them, since a piece of 3–4 samples cannot reach significance. Strong *found* spans lose positions the same way in this map, so the never-found spans differ in degree rather than kind.
- **A lower cut would recover little on its own.** *Interpretation.* Most rejected pieces are far from passing, and none covers a span. A handful of long pieces narrowly fail, mainly in `dev_11`.
- **The cut sees pieces one at a time.** *Hypothesis.* The evidence lies in many weak pieces along one line. A significance test on linked chains rather than single pieces, or a continuity-constrained search, matches this pattern better than a relative threshold. That joins the open question on [safe joins](../../Second-Brain-Subgrid-Geospatial/07_Open_Questions/RESEARCH_QUESTIONS.md). Any such method must count false joins across verified breaks.
- **About a third of lost positions sit 44–141 m from a ridge.** *Open.* This could be mapping offset in OSM, a ridge on the clearing edge or a different nearby feature. The 40 m tolerance decides these cases.

### Limits

26 spans in 8 systems, on reused areas. One map (A0 seed 0), while "never found" covers 26 maps. OSM is a weak reference. This shows where spans are lost under the frozen rules. It does not show that any change would recover them safely.
