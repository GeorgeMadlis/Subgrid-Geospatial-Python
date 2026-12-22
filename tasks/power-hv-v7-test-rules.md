# Power v7 fresh test: decision rules

Written 2026-12-22, **before** the fresh areas were selected and before any of their imagery, labels or outputs
existed. User decision of 2026-12-22: "use the six remaining areas for the fresh test" (option (a) of
[v7 floor rules §4](power-hv-v7-floor-rules.md)). Inputs already seen: everything in the
[v6 run record](Power-HV-v6.md), including the v7 floor development (`runs/power-hv-20261221/floor/floor.json`,
SHA `7cf231e6…ce11`), and the capacity pre-check of 21 December (line geometry and WorldCover only), which found
one ≥ 220 kV and five 110 kV windows.

## 1. What is tested

- **v7 (frozen):** Stage B configuration `W300_yhv_dev29+large` at τ = 0.35, chosen by the floor rule. The
  configuration has a width cap of 300 m, the hv-only truth (p(power_hv)) and, as training data, the development
  and spent areas.
- **Final fit:** Stage B fitted once on the 29 development areas plus the 12 spent areas used in the floor
  development. Those are `test_v5_01`–`04`, `fresh_hv_01`–`04` and `fresh_hv_06`–`09`, with `fresh_hv_05`
  excluded. Pixel maps and all other settings are as in the floor development.
- **Primary comparator:** frozen v5 (`W150_y5_dev29`) at τ = 0.5.
- **Secondary comparators:** these are reported, but no verdict depends on them.
  - v5 at τ = 0.55, the v5 threshold that reached the floor in development (C 0.545, K 0.224). It shows whether
    v7 beats simply raising the v5 threshold.
  - v6 (v5 at τ = 0.8).
  - P_v4 + NFA.
- **Target and scorer:** unchanged from [v6 §1](power-hv-v6-decision-rules.md). The scores are C_hv, K_hv and
  F_hv on pooled ≥ 110 kV counts, with 40 m tolerance.

## 2. Fresh areas

- **Selection:** [v6 §3](power-hv-v6-decision-rules.md), with these changes:
  - The used-AOI registry also includes both v6 fresh cohorts: `cohort_original.json`, which still contains the
    dropped `fresh_hv_05`, and `cohort.json`. Whole-line exclusion and the 10 km distance rule apply to them as
    well.
  - **No stratum quota.** Every window that qualifies in the seeded shuffled order is taken, greedily, at least
    10 km from each other (seed 20261221, the 2026-12-08 line snapshot).
  - IDs are `fresh_v7_01`, `fresh_v7_02` and so on. The run folder is `runs/power-hv-20261222/`.
- **Expected:** six areas (one ≥ 220 kV, five 110 kV), as in the pre-check. If selection gives a different
  number, the areas it selects are used and the difference is reported.
- **Imbalance (stated in advance):** the cohort is mostly 110 kV. In development, the v7 gain came from the
  ≥ 220 kV areas, and in the 110 kV areas C_hv fell by 0.07 against v5. So this test mainly asks whether the
  change holds in 110 kV landscapes, and the completeness guardrail is at risk. Pooled counts are primary, as in
  v6. Results by stratum are descriptive; one ≥ 220 kV area supports no stratum claim.
- **Scene coverage (a fix for the `fresh_hv_05` failure):**
  - Problem: `pick_best_year_item` searches only the five least cloudy scenes per year, so it can return a scene
    that barely covers the area.
  - Fix: for these areas, if the scene it returns has an AOI clear fraction below 0.98, the remaining candidate
    scenes are scanned in the same order. The first with a clear fraction of at least 0.98 is taken, or else the
    best one found.
  - Every earlier fresh area except `fresh_hv_05` (2025) had a clear fraction of at least 0.995, so the fix leaves
    their acquisition rule unchanged.
  - The fallback is recorded in the manifest.
- **Failure handling:** an acquisition failure is retried. No replacement windows exist, so an area that still
  cannot be used (its valid fraction after preparation is below 0.98) is dropped. The test then runs on the rest
  and the drop is reported.

## 3. Statistic, margin and verdicts

- **Primary statistic:** ΔK_hv = K_hv(v7) − K_hv(v5 at 0.5), on counts pooled over the fresh areas. The v7
  claim is higher correctness at nearly unchanged completeness, so correctness is the primary quantity. ΔF_hv and
  ΔC_hv are secondary.
- **Uncertainty:** a paired area bootstrap. Each of the 10,000 replicates resamples the areas with replacement
  and recomputes the pooled C, K and F for both methods and their differences. The seed is 20261221 and the
  interval is the percentile 95% interval. The 200-pixel tile bootstrap is reported as secondary.
- **Margin:** δ = 0.03 K_hv.
  - Rationale: this is the v6 margin, about 15% of the v5 K_hv level of about 0.2. The development gain was
    0.10.
- **Completeness guardrail:** the C_hv of v7 must not fall more than 0.05 below that of v5 at 0.5 (point
  estimate, as in v6). The ΔC interval is reported alongside.
- **Verdicts on ΔK_hv** (v6 wording):
  - *Established worthwhile improvement:* the lower limit is at least δ and the guardrail is met.
  - *Success:* ΔK is at least δ, the lower limit is above 0 and the guardrail is met.
  - *Improvement below the margin:* the lower limit is above 0 but ΔK is below δ.
  - *Inconclusive:* the interval includes 0 and the upper limit is at least δ.
  - *Fell short:* the upper limit is below δ. If the upper limit is below 0, v7 is worse than v5.
  - A guardrail failure is reported with the verdict the test would otherwise have had. Improvement is then not
    established.
- **Descriptive:** per-area and per-stratum C, K and F for all outputs; leave-one-area-out ΔK; detected km;
  maps.

## 4. Run once

- **Order:**
  1. Selection (geometry and WorldCover only).
  2. Freeze the protocol (`tasks/power-hv-v7-protocol.json`): these rules' SHA, the `floor.json` SHA, the cohort
     SHA, the configurations and thresholds.
  3. Acquire, prepare, label, refit P_v4 (with the `test_v5_03` reproduction check) and run the U-Nets on the
     Mac mini.
  4. Run the test command once.
- **Reproduction checks before scoring:**
  - The final-fit v5 model must reproduce the frozen v5 segments on `test_v5_01`–`04`.
  - The v7 final fit uses exactly the 41 training areas named in §1.
- **Reporting:** every pre-declared output is reported, whatever the verdict.
