# JEPA features added to P_v4: route comparison

Design and criteria: `Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/JEPA_PV4_Route_Comparison_Design.md` (approved on 25 December 2026 with three amendments; the user chose the 0.305 budget as primary). Code: `subgrid/jepa_compare.py` (local: freeze, fits, scores) and `subgrid/jepa_compare_worker.py` (Mac mini: encoder features and supervised-control encoders). Tests: `tests/test_jepa_compare.py`.

## Budget recomputation (before the freeze)

The review found that the WP0 rate (0.5572 km per valid km²) came from archived v5 LAS paths made under the old folds, and old folds 1, 3 and 4 each fed both current training and outer areas. Applying the fixed search to the grouped P_v4 training out-of-fold maps, and keeping the top tenth of paths per area (rounded up) as before, gives **0.30485 km per valid km²**: 25.49 km over 83.62 km² (`runs/budget-oof-20261225/budget.json`, SHA-256 `d8f8e6b7…`; script beside it). The top tenth per area ranged from 0.81 to 3.66 km.

**Check on training areas after the user chose 0.305, before any fitting** (training out-of-fold maps and training labels only; `runs/budget-oof-20261225/train_oof_shortlist_check.txt`):

| Training spans (185: 64 long, 121 short) | Covered |
|---|---|
| Any candidate path, no budget | 21 (10 long, 11 short) |
| Primary budget 0.305, stop rule | 8 (7, 1) |
| Primary budget, skip rule | 9 |
| Historical 0.557, stop rule | 19 (10, 9) |
| Historical, skip rule | 20 |

One of 16 primary-stop shortlists was empty, because the top-ranked path (3.66 km) exceeded the area budget (1.59 km). At 0.305 the shortlist keeps 8 of the 21 spans any candidate reaches; at 0.557 it keeps 19. The primary measure therefore has little room on 63 outer spans. This was reported to the user. The protocol was frozen as approved; the historical budget is scored for every arm as a sensitivity.

## Freeze

`python -m subgrid.jepa_compare freeze --out runs/jepa-compare-20261225/stage`

- `protocol.json` records every constant (arms, search, budget, criteria), the source hashes, WP0 manifest and labels, the ten WP1 encoders (dense and pixel, seeds 17–21), the P_v4 refit files, the budget file, the C2 folds (the refit's grouped training folds) and the line system of each eligible-span way: 4 inner-validation and 5 outer systems, matching WP0.
- `data.npz` (`551584ff…`) holds standardised 2025 reflectance and validity for all 29 areas, with WP1's training-partition normalisation unchanged, and weak labels for the 16 training areas only. The training and inner-validation images are identical to the WP1 bundle (checked at freeze).
- Before the freeze, the scoring code was smoke-tested on two training areas with their out-of-fold maps. No inner-validation or outer output was produced before the freeze.

## Worker run (Mac mini)

The bundle, both worker files and the ten encoders were copied to a new temporary directory on the mini, `/Users/server/subgrid.liH54VHp`, with matching checksums on both sides. A smoke run (one seed, 3 updates) passed. The full run took 834 s (Python 3.12.12, torch 2.14.0, MPS). All 25 supervised encoders completed with no empty batches; the mean loss over the last ten updates was 0.19–0.40, against log 2 ≈ 0.69 at the start, and the effective rank on the WP1 diagnostic batch was 4.7–13.1. All 49 output files were copied back to `runs/jepa-compare-20261225/features/`, with matching checksums.

## Fits

`python -m subgrid.jepa_compare fit --stage … --features … --out runs/jepa-compare-20261225/fits`

All 21 fits completed on the MacBook (`fits.json`, SHA-256 `db455a3d…`; protocol `47dac709…`). Each used the same 219,053 training cells as the P_v4 refit, with 346 columns (218 P_v4 + 128 encoder) for A1, C1, C2 and D1, and 238 (218 + 20) for D2. Every fit ran the full 200 boosting iterations. For each fit, the inner-validation maps and the sealed outer maps were written and hashed. All 42 map files match their recorded hashes. No map has been scored, and the outer files have not been opened. The full test suite passed (113 tests).

## Amendment 1: primary budget 0.557 (26 December 2026)

After the fits, and before any partition was scored, the user switched the primary budget to the historical 0.5572 km per valid km². The recomputed 0.3049 becomes the sensitivity. The reason was the training-only check above.

`python -m subgrid.jepa_compare amend` wrote `stage/amendment_1.json` (`bc29defb…`). The amendment records the protocol hash, the previous and new source hashes and the fit-record hash. The command refuses to run once any partition has been scored. Only the budget changed; the protocol file, fits and maps did not. The source change added the `amend` command and relabelled the second budget as "sensitivity".

## Inner validation (8 areas, 62 short spans, 4 systems)

`python -m subgrid.jepa_compare score --part inner_val` → `score_inner/score_inner_val.json` (`9552d9c2…`). Every arm used 21.0–22.5 km of the 23.3 km allowed, except C2, which used 15.4–20.0 km. No shortlist was empty.

Spans covered, primary budget and stop rule (five-seed mean, with the range in brackets):

| Arm | Mean | Range | Mean AP (weak labels) |
|---|---|---|---|
| A0 P_v4 | 11 | — | 0.180 |
| A1 + dense JEPA | 10.6 | 8–15 | 0.177 |
| C1 + masked pixel | 13.2 | 8–16 | 0.182 |
| C2 + supervised | 13.0 | 11–15 | 0.193 |
| D1 + random | 10.4 | 8–13 | 0.177 |
| D2 + raw/contrast | 14 | — | 0.182 |

**Paired differences (Σ over seeds).**
- A1 − A0 = −2: seeds −1, −1, −1, +4, −3.
- A1 − C1 = −13: seeds −4, −6, −4, +7, −6.
- A1 − C2 = −12: seeds −2, −4, −1, 0, −5.
- A1 − D1 = +1.
- A1 − D2 = −17.

**Against the outer criteria, if applied to inner validation:**
- Gain over A0: not met. The coverage difference is negative, and off-power km is higher for A1 (mean 14.5 km) than for A0 (13.9 km).
- G4 coverage part: not met against either control; ≥16 net detections were needed.

**Diagnostics.**
- All-candidate coverage: A0 15; A1 10–16; C1 9–16; C2 11–16; D2 14.
- Unbridged primary coverage: A0 9; A1 6–13.
- The false-join proxy was 0–2 per map.

**Systems.** System S0 (dev_08, 9 spans) is never covered by any arm. S1 (dev_23) and S3 (dev_22, Pärnu, dev_10, dev_13) carry most of the differences.

**Reading (interpretation).** On inner validation, adding the dense JEPA features did not help P_v4. The masked-pixel, supervised and simple contrast features each did better than JEPA, and JEPA was level with random features. The numbers are small: 62 short spans, coverage counts of 8–16, and seed ranges as wide as the differences between arms. Inner validation has no long runs, so this does not predict the outer result. As the protocol requires, inner validation decides nothing.

## Outer (5 areas, 63 spans: 47 long, 16 short; 5 systems)

The user asked for the outer maps to be unsealed after the comparison files were committed (`345f3c5`). Nothing changed between the inner score and the unsealing. `python -m subgrid.jepa_compare score --part outer --unseal` → `score_outer/score_outer.json` (`62f30968…`). The marker `fits/OUTER_UNSEALED` blocks a second unsealing. No shortlist was empty except one, for C1 seed 18. Every arm used 10.8–14.0 km of the 14.6 km allowed.

Spans covered, primary budget 0.557 and stop rule:

| Arm | Mean (SD) | Coverage | Long / short (seed range) | No budget | Unbridged | 0.305 budget | Mean AP |
|---|---|---|---|---|---|---|---|
| A0 P_v4 | 27 | 42.9% | 18 / 9 | 30 | 25 | 6 | 0.204 |
| A1 + dense JEPA | 17.8 (3.1) | 28.3% | 9–13 / 3–10 | 21–27 | 9–20 | 5–16 | 0.235 |
| C1 + masked pixel | 18.2 (2.9) | 28.9% | 5–13 / 5–11 | 19–26 | 11–19 | 1–11 | 0.225 |
| C2 + supervised | 19.8 (2.4) | 31.4% | 10–15 / 7–9 | 17–26 | 12–21 | 4–9 | 0.323 |
| D1 + random | 15.8 (0.8) | 25.1% | 4–9 / 7–12 | 18–23 | 12–15 | 2–7 | 0.220 |
| D2 + raw/contrast | 22 | 34.9% | 13 / 9 | 25 | 17 | 8 | 0.211 |

**Paired differences (Σ over five seeds).**
- A1 − A0 = **−46**: seeds −9, −6, −14, −10, −7, a mean of −14.6 points. It stays negative after omitting any one system (−21 to −45).
- A1 − C1 = **−2**: seeds +2, +3, −7, −5, +5.
- A1 − C2 = **−10**: seeds +1, +1, −5, −6, −1.
- A1 − D1 = +10.
- A1 − D2 = −21.

**Off-power km in the shortlist:** A1 mean 5.9 km against A0 3.3 km. The false-join proxy was 0–1 per map.

**Decision under the frozen criteria.**
- **Gain over the operational baseline: not met.** A1 covers fewer spans than A0 in every seed and with any system omitted, and it shortlists more km off power lines.
- **G4: criterion not met, on the coverage part.** The test needed ≥16 net additional detections against each control; A1 reached −2 against C1 and −10 against C2.
- **Break part:** insufficient evidence; no breaks are verified.

These results are reported without retuning.

**Observations.**
- Adding any 20 or 128 feature columns lowered span coverage compared with P_v4 alone. Every added-feature arm also lost long-run coverage: A0 covers 18 long-run spans, and the others cover 4–15.
- Cell AP against the weak labels rose for every added-feature arm: A1 0.235, C2 0.323, A0 0.204. Pixel-level gains did not carry over to routes under the fixed extraction.
- JEPA did better than random features (+10) and level with masked pixels (−2).

**Possible explanations (hypotheses, not tested).**
- The added columns may make the probability maps less continuous along corridors, so the fixed 0.4 / 0.6 hysteresis extracts shorter or broken ridges.
- They may also add off-power ridges that use up the budget. The all-candidate counts (A0 30, others 17–27) point to the first explanation: the loss already occurs before ranking.
- Testing either would need a new protocol and fresh geography. The outer partition is now spent.

**Limits.**
- 63 spans in 5 systems.
- OSM weak labels.
- A single P_v4 fit seed.
- One fixed extraction.
- 500-update encoders.
- This bounds this recipe of stacking JEPA features into P_v4. It does not show that JEPA representations are useless for power lines.
