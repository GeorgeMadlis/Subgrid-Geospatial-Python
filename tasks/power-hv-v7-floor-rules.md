# Power v7 decision rules: a completeness floor, then maximum correctness

Written 2026-12-21, after the v6 fresh test and **before** any v7 result. The user asked to "set a minimum
completeness and maximise correctness". The v6 test showed that maximising F_hv cost 0.12 C_hv, beyond the
0.05 guardrail ([run record](Power-HV-v6.md)). Inputs already seen: the v6 development and fresh-test results
and their maps. The eight fresh areas are therefore spent, like the four v5 test areas.

## 1. Target and scorer

Unchanged from [v6 §1](power-hv-v6-decision-rules.md): C_hv, K_hv and F_hv on pooled ≥ 110 kV counts, with
40 m tolerance and the v4/v5 reference rules.

## 2. Development areas and validation

- **Areas:** the 12 spent areas, which are `test_v5_01`–`04` and `fresh_hv_01`–`04` and `06`–`09`. The failed
  area `fresh_hv_05` is excluded. Pixel maps are the fixed final-fit maps each area already has.
- **Strata:** ≥ 220 kV for `test_v5_01`, `test_v5_03` and fresh 02, 03, 04 and 09; 110 kV for the other six.
- **Validation:** leave one spent area out (12 folds). Stage B is fitted on the 29 development areas (D = dev29),
  or on those plus the other 11 spent areas (D = dev29+spent), and the held-out area is scored. Counts are
  pooled over the 12 held-out areas.
- **Configurations:** the v6 factorial, which is width cap W 150/300 m × truth T y5/yhv × D, so eight in all.
- **Thresholds:** τ ∈ {0.05, 0.10, …, 0.95}.

## 3. The floor and the choice

- **Reference completeness:** C_ref is the pooled C_hv of v5 (W150, y5, dev29) at τ = 0.5 on the 12 areas.
- **Floor:** C_floor = C_ref − 0.03. A (configuration, τ) pair is admissible if its pooled C_hv ≥ C_floor.
  - Rationale: the v6 guardrail allowed C_hv to fall 0.05 below v5. Selecting at −0.03 keeps 0.02 in reserve
    for the optimism of picking the strictest admissible threshold.
- **Objective:** among admissible pairs, take the highest pooled K_hv.
- **Ties:** pairs within 0.01 K_hv of the best tie. Among tied pairs, take the configuration with the fewest
  changes from v5, then the higher C_hv, then the higher τ.
- **Reported alongside:** the same pair's F_hv; v5 at 0.5 and v6 (v5 at 0.8) on the same folds; per area and
  per stratum. As descriptive output only, the choice under floors of C_ref − 0.05 and C_ref − 0.00.
- **Reproduction check:** v5 at 0.5 must equal the frozen v5 segments on `test_v5_01`–`04` and the v6 test's
  v5 counts on the fresh areas.

## 4. What this does not establish

The development areas include the eight fresh areas whose v6 results are known. The chosen pair is selected
in-sample on 12 areas, so its scores are optimistic. Only a test on further fresh areas can confirm it. Under the
v6 whole-line exclusion, a pre-check of line geometry and WorldCover found only six non-overlapping windows:
one ≥ 220 kV and five 110 kV. So no fresh test is run under these rules. How to source a further test is left to
the user.
