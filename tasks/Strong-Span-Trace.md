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
