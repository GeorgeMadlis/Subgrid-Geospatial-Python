# Does the significance filter discard whole pieces near training spans?

## Plan agreed for this review, 26 December 2026

Follow [the Stage 0 follow-up](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/JEPA_Ridge_Diagnostic_Stage_0.md#next-checks-under-a-separate-protocol) at research revision `4381adf`. This descriptive check uses A0 alone. The released trace already identifies 20 extraction misses on the four training folds. The question is whether any one piece reached all three positions before the significance cut. Separate pieces near the three positions do not establish a continuous route.

- Use the 16 WP0 training areas, original 10 m EPSG:3301 grids, grouped A0 maps and archived Stage 0 candidate flags. Use all 185 eligible support pairs. Keep the 40 m tolerance. Exclude D2, inner and outer predictions.
- Within candidate misses that had nearby raw branches at both supports and the midpoint but lost proximity during extraction, separate losses before the cut from losses at the cut. For the latter, count how often a **single** pre-cut piece reached all three positions. Match all proximity flags to the archived trace.
- Keep the original internal linking, length and width checks. Describe the lengths, sample counts and log₁₀ NFA of the rejected pieces that reached a subsequently lost position. Count a piece once per area even if several positions or spans use it. Compare with pieces passing the existing strict cut below zero. Report all results by component and without component 1.
- Do not tune a threshold, change a path or rerun scoring. The test addresses proximity to weak mapped references. It cannot measure the gain from changing the filter or tell whether extra joins are safe.
