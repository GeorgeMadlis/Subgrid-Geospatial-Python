# Power v6 decision rules (≥ 110 kV target)

Written 2026-12-21 at the user's request, **before** any v6 development result, fresh-area selection or fresh-area
data existed. Inputs already seen: the v5 frozen test, the Codex cached comparison of 21 December and the
`test_v5_03` cross-section diagnosis (`runs/power-hv-20261221/diagnosis/`). The four v5 test areas are spent and
are development data from here on.

User decisions of 2026-12-21: make ≥ 110 kV the main target; Claude to propose and apply a success margin and a
number of fresh test areas.

## 1. Target and scorer

- Reference: ETAK/OSM `power_hv` (class 1, ≥ 110 kV), v4/v5 label rules, 10 m reference samples.
- **C_hv** = hv reference samples within 40 m of a detected line / all valid hv reference samples.
- **K_hv** = valid detection samples whose matched class (v4 `sample_class`, smallest distance / tolerance) is
  `power_hv` / **all** valid detection samples (including `power_mv`, other classes, ignored and unmatched).
- **F_hv** = 2·C·K/(C+K) on counts pooled over areas.
- Secondary: the v5 all-power C, K, F; C for `power_mv`; unmatched km per km².

## 2. Candidate v6 changes (development comparison)

Factorial over three changes from v5; all other Stage B settings unchanged (v4 feature set, classifier settings,
seed 0, union candidates at log10 NFA < 8):

| Factor | v5 (simpler) | Change |
|---|---|---|
| W: width cap of the P_v4 and power-U-Net skeleton branches | 150 m | 300 m (wide shared corridors, diagnosis) |
| T: Stage B truth | `power` = hv + mv | `power` split into `power_hv` and `power_mv`; output p(power_hv) |
| D: Stage B training areas | 29 development areas | 29 development + spent large v5 areas |

**Validation.** Leave one large area out (LOLO) over the four spent v5 areas: for each held-out area, fit Stage B
on the development areas (D = 29) or on development plus the other three large areas (D = 29+3), then score the
held-out area. Pixel maps are fixed: out-of-fold maps on development, final-fit maps on large areas, exactly as the
fresh areas will receive them.

**Threshold.** For each configuration, τ ∈ {0.1, 0.2, …, 0.9}; τ* maximises the pooled LOLO F_hv. Within 0.005
of the maximum, take the higher τ.

**Choice.** The configuration with the highest pooled LOLO F_hv at its τ*. Any configuration within 0.01 of the
best counts as tied; among tied configurations take the one with the fewest changes from v5, then the higher F_hv.
This selection is optimistic (best of 8 × 9 on four areas) and is reported as such.

**Final fit for the test.** Fit the chosen configuration on all of its training areas (29, or 29 + 4) and apply τ*.

## 3. Fresh test areas

- **Number: 8** 10 × 10 km areas, 4 with a line ≥ 220 kV and 4 with 110 kV only (the v5 strata).
  - Rationale: v5 per-area paired differences between power methods had SD ≈ 0.06 F. With 8 areas the standard
    error of a pooled ΔF is about 0.02 and the 95% half-width about 0.045–0.05, enough to separate a 0.05 gain
    from zero. Four areas give about ±0.10. Cost grows about linearly (≈ 1 h acquisition and preparation per
    area). 230 windows passed the line-level exclusions below before the WorldCover filter.
- **Selection rule (v5 rule plus exclusions):** windows centred every 2 km along OSM lines ≥ 110 kV
  (2026-12-08 snapshot), ≥ 6 km of ≥ 35 kV line inside, WorldCover tree 0.25–0.85, water < 0.10, valid > 0.98;
  ≥ 10 km from every previously used AOI (127 boxes: MOSS registry, v3 cohorts, v5 test) and from each other.
- **Whole-line exclusion:** reject a window if any ≥ 110 kV way intersecting it (a) has a way ID, or (b) a
  normalised name, of any ≥ 35 kV way intersecting a used AOI, or (c) shares an end node position (≤ 1 m) with
  such a used way.
- Seed 20261221; greedy in shuffled order, as v5.
- If fewer than 8 windows qualify, take all that qualify (at least 6) and report the shortfall.

## 4. Success margin and decision rule

- **Comparator:** frozen v5 Stage B at p ≥ 0.5 (unchanged models), scored on the ≥ 110 kV target.
  Secondary baseline: P_v4 + NFA.
- **Primary statistic:** ΔF_hv = F_hv(v6) − F_hv(v5), pooled counts over the fresh areas.
- **Uncertainty:** paired area bootstrap, 10,000 replicates (resample areas with replacement; pool each method's
  counts; recompute both F and their difference); percentile 95% interval. Tile bootstrap reported as secondary.
- **Margin δ = 0.03 F_hv** (about 15% of the v5 level of ≈ 0.21; three times the 0.01 used to accept v5
  features on development).
- **Guardrails:** neither C_hv nor K_hv of v6 below v5's by more than 0.05 (point estimates).
- **Verdicts:**
  - *Established worthwhile improvement:* lower limit ≥ δ and guardrails met.
  - *Success:* ΔF ≥ δ, lower limit > 0 and guardrails met.
  - *Improvement below the margin:* lower limit > 0 but ΔF < δ.
  - *Inconclusive:* interval includes 0 and upper limit ≥ δ.
  - *Fell short:* upper limit < δ (worse than v5 if the upper limit < 0).
- Any guardrail failure is reported with the verdict it would otherwise have had.

## 5. Run once

The protocol (`tasks/power-hv-v6-protocol.json`) is written after the development comparison and before fresh-area
acquisition. The test command runs once; every pre-declared output is reported. Failures of acquisition are
retried; an area that cannot be acquired is replaced by the next eligible window in the shuffled order, and the
replacement is reported.
