# Power v6: ≥ 110 kV target, `test_v5_03` diagnosis and a fresh regional test

## Scope agreed on 21 December 2026

The user asked to start the missed-span diagnosis on `test_v5_03`, make ≥ 110 kV the main target, and for
Claude to propose and apply a success margin and a number of fresh test areas. This follows the
[power corridor plan](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/Power_Corridor_Metrics_Plan.md)
and builds on the [Codex cached comparison](Power-Corridor-Metrics.md) of the same day. Research record:
[≥ 110 kV fresh test](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/Power_HV_v6_Fresh_Test.md).

Order of work, as recorded in the run folder `runs/power-hv-20261221/` (ignored by git):

1. Cross-section diagnosis on the spent v5 areas (`diagnosis/`).
2. [Decision rules](power-hv-v6-decision-rules.md) written before any development result.
3. Development comparison of eight Stage B configurations (`develop/`, log `develop.log`).
4. Fresh cohort selection (`fresh/cohort.json`), then the [frozen protocol](power-hv-v6-protocol.json)
   (SHA-256 `2a31c2cd…8f50`, copy `protocol_frozen.json`), then acquisition and the single test run.

## Commands

```bash
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/subgrid-mpl
R=runs/power-hv-20261221
.venv/bin/python -m subgrid.power_span_profiles --trace runs/power-corridor-20261221/paths/span_trace.csv --out $R/diagnosis
.venv/bin/python -m subgrid.power_hv_figures cross-sections --out <vault>/attachments/power-hv-20261221/route_cross_sections.png
.venv/bin/python -u -m subgrid.power_hv develop --out $R/develop > $R/develop.log 2>&1
.venv/bin/python -u -m subgrid.power_hv_data select
#   freeze tasks/power-hv-v6-protocol.json here
.venv/bin/python -u -m subgrid.power_hv_data acquire > $R/acquire.log 2>&1
$R/after_acquire.sh          # prepare (3 in parallel), labels, P_v4 refit + check, stage U-Net job
.venv/bin/python -u -m subgrid.power_hv_data replace --drop fresh_hv_05 --reason "..."   # see below
.venv/bin/python -u -m subgrid.power_hv_data acquire > $R/acquire_replacement.log 2>&1
.venv/bin/python -u -m subgrid.power_hv_data prepare --aid fresh_hv_09; then labels, pv4, stage-unet --job $R/unet2
#   U-Net inference on the Mac mini: rsync $R/unet/input to a mktemp dir, run power_unet_worker.py with the
#   mini's torch environment, rsync out/ back to $R/unet/incoming, shasum -c, move maps to fresh/pred/unet/
.venv/bin/python -u -m subgrid.power_hv test --protocol tasks/power-hv-v6-protocol.json --out $R/test > $R/test.log 2>&1
```

## Checks before the test

- **Mac mini inference.** `power_unet_worker.py` (torch 2.14, MPS, arm64) reproduced the six saved v5 final-fit
  maps on `test_v5_03` to within 3.0 × 10⁻⁶; the seed-mean LAS map gave the same 834 NMS segments (223.84 km).
  Only the worker, weights and layer arrays were copied; the temporary directory was removed after verification.
- **P_v4 refit.** Refitting the v5 test HGB on the 29 development areas reproduced the saved `test_v5_03` map to
  within 3.0 × 10⁻⁸ (64 s).
- **Stage B.** The v5 configuration at p ≥ 0.5 reproduced the frozen per-area segment geometry and the all-power
  F of 0.2095 exactly; on the ≥ 110 kV target it gives C 0.414, K 0.138, F 0.207, as in the Codex check.

## Development result (four spent large areas)

| Configuration | τ* | F_hv | C_hv | K_hv | km | F_hv at 0.5 |
|---|---:|---:|---:|---:|---:|---:|
| **W150, v5 truth, 29 areas (v5 model)** | **0.8** | **0.296** | 0.275 | 0.321 | 50 | 0.207 |
| W150, v5 truth, 29 + large | 0.5 | 0.233 | 0.230 | 0.235 | 60 | 0.233 |
| W150, hv truth, 29 | 0.5 | 0.217 | 0.292 | 0.173 | 99 | 0.217 |
| W150, hv truth, 29 + large | 0.3 | 0.206 | 0.440 | 0.134 | 193 | 0.172 |
| W300, v5 truth, 29 | 0.8 | 0.288 | 0.274 | 0.304 | 51 | 0.217 |
| W300, v5 truth, 29 + large | 0.5 | 0.240 | 0.264 | 0.220 | 74 | 0.240 |
| W300, hv truth, 29 | 0.4 | 0.206 | 0.398 | 0.139 | 167 | 0.191 |
| W300, hv truth, 29 + large | 0.4 | 0.212 | 0.303 | 0.163 | 112 | 0.210 |

The rule chose the v5 model with τ = 0.8 (no structural change); W300 tied within 0.01. Selection over 72
configuration-threshold pairs on four areas is optimistic. **Known flaw:** the choice rule ranks by F only. On
development the chosen output loses 0.14 C_hv against v5, beyond the 0.05 guardrail that the verdict applies.
The rule was frozen before this was noticed and was not changed.

## Fresh cohort

Eight windows, no shortfall. Of 368 windows that passed distance and length, 159 were excluded by way ID (87),
end node (42) or name (30), leaving 209 candidates. Original `fresh/cohort.json` SHA-256 `9c09c46d…5d61`.

| AOI | Stratum | Lines (OSM names) | ≥ 35 kV km | Tree fraction |
|---|---|---|---:|---:|
| fresh_hv_01 | 110 kV | Maaritsa–Kanepi 110 kV | 10.8 | 0.56 |
| fresh_hv_02 | ≥ 220 kV | Kilingi-Nõmme–Sindi 330 kV & 110 kV | 10.8 | 0.78 |
| fresh_hv_03 | ≥ 220 kV | Paide–Kiisa 330 kV; Kohila–Rapla 110 kV | 29.5 | 0.51 |
| fresh_hv_04 | ≥ 220 kV | Tartu–Valmiera 330 kV; Tsirguliina–Valga/Valka 110 kV | 40.0 | 0.60 |
| fresh_hv_05 | ≥ 220 kV | Paide–Sopi 330 kV; Paide–Türi–Vändra 110 kV | 23.9 | 0.68 |
| fresh_hv_06 | 110 kV | Roosna-Alliku–Aravete 110 kV | 11.8 | 0.38 |
| fresh_hv_07 | 110 kV | Kuusalu–Kolga, Kolga–Loksa 110 kV | 10.8 | 0.74 |
| fresh_hv_08 | 110 kV | Sõmerpalu–Linda 110 kV | 10.1 | 0.61 |
| fresh_hv_09 (replaces 05) | ≥ 220 kV | Tartu–Kilingi-Nõmme 330 kV; Viljandi–Kilingi-Nõmme 110 kV | 13.5 | 0.82 |

### Acquisition and the replacement of `fresh_hv_05`

- **Overpass.** The first acquisition stopped at `fresh_hv_06` when every Overpass endpoint failed (`acquire.log`).
  The first retry failed the same way; the second acquired 06–08 (`acquire_retry1.log`, `acquire_retry2.log`).
- **`fresh_hv_05` could not be acquired.** Its 2025 Sentinel-2 scene
  (`S2B_MSIL2A_20250908T095029_R079_T35VLE`) covers 0.68% of the window. `pick_best_year_item` in
  `corridor_v3_data.py` reads only the five lowest-cloud candidates and keeps the best, with no minimum coverage,
  so the v4 feature cache was valid on 0.68% of pixels; selection requires more than 0.98. The other five years
  were 99.8–100% clear. This was found when the U-Net maps came back, before the test was run.
- **Replacement (rules §5).** `power_hv_data replace --drop fresh_hv_05` keeps the other seven areas unchanged and
  takes the next window in the frozen shuffled order that is in the same stratum, is not already used, is at
  least 10 km from every original area (05 included) and passes the WorldCover criteria. The refactored candidate
  order was first checked to reproduce the frozen eight-area cohort exactly. The replacement, `fresh_hv_09`, is
  at shuffled position 8; all six of its years are 99.97–100% clear.
- **Cohort hashes.** The frozen cohort is kept as `fresh/cohort_original.json` (SHA-256 `9c09c46d…5d61`, as in the
  protocol). The new `fresh/cohort.json` (SHA-256 `d9666433…6791`) records the swap under `replacements`. The
  test accepts a cohort that differs from the protocol only when such a record names the frozen hash, and it
  writes the deviation into `results.json`. The protocol file itself was not changed.
- **Not fixed.** The five-candidate scene picker without a coverage floor remains in `corridor_v3_data.py`; it did
  not affect the other areas here (2025 coverage ≥ 0.9993).

## Fresh test result (run once, 21 December 2026)

`test.log`, `test/results.json` (SHA-256 `fa30e71e…2f3`), segments in `test/segments/`; 451 s. The deviation record
for `fresh_hv_05` is in `results.json`. Eight areas, 800 km², 25,209 hv reference samples.

| Output | C_hv | K_hv | F_hv | Detected km | All-power F | C_mv |
|---|---:|---:|---:|---:|---:|---:|
| **v6** (v5 model, p ≥ 0.8) | 0.521 | 0.496 | **0.508** | 166 | 0.305 | 0.037 |
| v5 (p ≥ 0.5) | 0.644 | 0.223 | 0.332 | 465 | 0.287 | 0.101 |
| P_v4 + NFA (log10 NFA < 0) | 0.610 | 0.087 | 0.153 | 728 | 0.186 | 0.150 |

- **ΔF_hv (v6 − v5) = 0.176**, paired area bootstrap 95% interval 0.125–0.234 (10,000 replicates, 8 areas).
  Tile bootstrap (secondary, 199 tiles of 2 × 2 km): 0.129–0.221. v6 − P_v4 + NFA: 0.355 (0.259–0.459; tiles
  0.287–0.418).
- **Guardrails.** K_hv rises by 0.272 (met). **C_hv falls by 0.123, beyond the 0.05 guardrail (failed).**
- **Verdict under rules §4:** the interval lies above δ = 0.03, which would be *established worthwhile
  improvement*, but that verdict requires the guardrails, so **the pre-declared improvement is not established;
  it is reported as "established worthwhile improvement on F_hv with a failed C_hv guardrail"**. The development
  run had already shown this trade-off (C_hv −0.14), and the choice rule that caused it was frozen beforehand.
- **By stratum (F_hv v6 / v5):** ≥ 220 kV 0.571 / 0.416; 110 kV 0.371 / 0.188.
- **Per area:** v6 has the higher F_hv in all eight areas; leave-one-area-out ΔF ranges 0.150–0.196.

| AOI | Stratum | v6 C / K / F | v5 C / K / F | P_v4 + NFA F |
|---|---|---|---|---:|
| fresh_hv_01 | 110 kV | 0.420 / 0.646 / 0.509 | 0.507 / 0.370 / 0.428 | 0.133 |
| fresh_hv_02 | ≥ 220 kV | 0.699 / 0.364 / 0.478 | 0.874 / 0.210 / 0.338 | 0.165 |
| fresh_hv_03 | ≥ 220 kV | 0.713 / 0.619 / 0.663 | 0.755 / 0.363 / 0.490 | 0.217 |
| fresh_hv_04 | ≥ 220 kV | 0.378 / 0.483 / 0.424 | 0.592 / 0.204 / 0.304 | 0.223 |
| fresh_hv_06 | 110 kV | 0.268 / 0.236 / 0.251 | 0.286 / 0.117 / 0.166 | 0.048 |
| fresh_hv_07 | 110 kV | 0.899 / 0.349 / 0.503 | 0.929 / 0.118 / 0.210 | 0.180 |
| fresh_hv_08 | 110 kV | 0.155 / 0.159 / 0.157 | 0.308 / 0.050 / 0.087 | 0.031 |
| fresh_hv_09 | ≥ 220 kV | 0.764 / 0.768 / 0.766 | 0.879 / 0.463 / 0.606 | 0.199 |

**Reading.** v6 is the unchanged v5 model at a stricter threshold, so the comparison measures an operating point,
not a new model: v6 keeps 36% of v5's detected length and drops 77% of its unmatched length (0.42 → 0.10 km per
km²) while losing 19% of the hv reference it covered. The fresh windows were chosen along ≥ 110 kV lines with at
least 6 km of line inside, so their scores are not comparable with the v5 frozen-test areas.

**Tile bootstrap.** Not computed by the test command; computed afterwards from the saved segments by
`python -m subgrid.power_hv_tiles --test $R/test` (`test/tile_bootstrap.json`), with v5's 200-pixel tiles. Tile
sums reproduce the area counts and the pooled F exactly.

**Files left in the run folder.** `unet/` is the first U-Net job (with `fresh_hv_05`); its maps were replaced by
those from `unet2/`. `fresh/aois/fresh_hv_05`, `fresh/cache/fresh_hv_05.npz` and its labels are kept as the record
of the failed area.

## v7: completeness floor, then maximum correctness (development only)

Requested after the v6 test: "set a minimum completeness and maximise correctness".
[Rules](power-hv-v7-floor-rules.md) (SHA-256 `1dcaf52e…2a62`) were written before any v7 result.

```bash
.venv/bin/python -u -m subgrid.power_hv_floor develop --out $R/floor > $R/floor.log 2>&1        # 1,338 s
.venv/bin/python -m subgrid.power_hv_figures floor-curve --floor $R/floor/floor.json --out <vault>/attachments/power-hv-20261221/floor_curve.png
.venv/bin/python -m subgrid.power_hv_figures fresh-maps --test $R/test --out <vault>/attachments/power-hv-20261221
```

The 12 spent areas (four v5 test areas, eight fresh v6 areas) were each held out in turn. The run tested the
eight v6 configurations at thresholds 0.05–0.95. v5 at 0.5 reproduced the frozen v5 segments and the v6 test's
fresh-area counts.

| Output (pooled over 12 held-out areas) | C_hv | K_hv | F_hv | Detected km |
|---|---:|---:|---:|---:|
| v5 (τ 0.5) | 0.564 | 0.198 | 0.293 | 658 |
| v5 model at the floor (τ 0.55) | 0.545 | 0.224 | 0.317 | 560 |
| **chosen: W300, hv truth, 29 + spent areas, τ 0.35** | **0.544** | **0.298** | 0.385 | 395 |
| v6 (v5 model, τ 0.8) | 0.435 | 0.455 | 0.445 | 216 |

- **Floor** C_floor = 0.564 − 0.03 = 0.534. Of 152 pairs, 62 were admissible. The chosen pair has the highest
  K_hv, with no tie within 0.01, and it uses all three changes. At the same completeness, it gains 0.074 K_hv
  over simply raising the v5 threshold.
- **Strata.** For ≥ 220 kV, C rose from 0.580 to 0.586 and K from 0.262 to 0.410. For 110 kV, C fell from
  0.533 to 0.463 and K rose from 0.121 to 0.164. The floor is pooled, so the 110 kV completeness loss of 0.07
  is allowed by the rule, but it exceeds the old guardrail.
- **Per area.** `test_v5_03`, the shared-corridor area, gains completeness (0.28 → 0.42) and correctness
  (0.14 → 0.30). `fresh_hv_01` loses completeness (0.51 → 0.26).
- **Other floors (descriptive).** At C_ref − 0.05: W300, power truth, 29 + spent, τ 0.40 (C 0.519, K 0.338). At
  C_ref − 0.00: W150, hv truth, 29 + spent, τ 0.30 (C 0.567, K 0.245).
- **Limits.** This is selection on 12 areas whose results had been seen: the best of 152 pairs, with the
  "29 + spent" models trained on the other 11 of those areas. No fresh test was run. Only six windows remain
  under the whole-line exclusion (one ≥ 220 kV, five 110 kV); see rules §4.
- Output: `floor/floor.json` (SHA-256 `7cf231e6…ce11`).

## v7 fresh test (run once, 22 December 2026)

The user chose the six remaining windows on 22 December. The [test rules](power-hv-v7-test-rules.md)
(SHA-256 `c005995a…c8df`) were written before selection. The protocol `tasks/power-hv-v7-protocol.json`
(`63f6b3a3…b401`) was frozen after selection and before acquisition.

```bash
R7=runs/power-hv-20261222
.venv/bin/python -u -m subgrid.power_hv_data --set v7 select > $R7/select.log
.venv/bin/python -m subgrid.power_hv_floor freeze --out tasks/power-hv-v7-protocol.json
$R7/pipeline.sh            # acquire (with scene fallback), prepare, labels, pv4, stage-unet
#   U-Net inference on the Mac mini as before ($R7/unet), maps copied to $R7/fresh/pred/unet/
.venv/bin/python -u -m subgrid.power_hv_floor test --protocol tasks/power-hv-v7-protocol.json --out $R7/test   # 862 s
.venv/bin/python -m subgrid.power_hv_tiles --set v7 --test $R7/test
.venv/bin/python -m subgrid.power_hv_figures v7-maps --test $R7/test --out <vault>/attachments/power-hv-20261222
```

**Cohort** (`fresh/cohort.json`, `909dde15…5912`). There were 62 candidates after the distance and line filters;
whole-line exclusion removed 91 by way ID, 27 by name and 18 by end node. Every qualifying window was taken.

| Area | Stratum | Lines | hv reference samples |
|---|---|---|---:|
| `fresh_v7_01` | 110 kV | Iru, Lasnamäe, Aruküla, Kallavere 110 kV (east Tallinn) | 7,384 |
| `fresh_v7_02` | ≥ 220 kV | Balti–Tartu 330 kV and Tartu–Saare 110 kV | 4,127 |
| `fresh_v7_03` | 110 kV | Rõngu–Tõrva 110 kV | 2,334 |
| `fresh_v7_04` | 110 kV | Orissaare–Valjala 110 kV (Saaremaa) | 2,121 |
| `fresh_v7_05` | 110 kV | Valgu–Vigala 110 kV | 2,102 |
| `fresh_v7_06` | 110 kV | Rõuge–Ruusmäe and Ruusmäe–Alūksne 110 kV | 1,783 |

**Checks before scoring.**

- Scene fallback (rules §2) changed four year-scenes:
  - `fresh_v7_01`: 2020, 2021 and 2025, whose first picks were 0.978, 0.980 and 0.973 clear and whose
    replacements were 0.980, 0.980 and 0.996;
  - `fresh_v7_04`: 2020, from 0.506 to 0.9996;
  - `fresh_v7_06`: 2024, from 0.825 to 0.9997.
- Valid fractions after preparation were 0.996–1.000, so no area was dropped.
- The P_v4 refit reproduced `test_v5_03` (maximum difference 0.0).
- U-Net maps were checked by checksum both ways, and the remote directory was removed.
- The v5 fit reproduced the frozen v5 segments on `test_v5_01`–`04` and the v6 test's v5 counts on the eight
  v6 areas.
- The v7 final fit used 53,258 rows from 29 development and 12 spent areas.
- `fresh_v7_06`: the southern 2–4 km of the window has far fewer ETAK features than the rest (11 and 64 km per
  2 km band, against 113–165 km further north), so it very probably lies in Latvia, where the reference is
  OSM-only. The rules have no border criterion, so the area was kept.

**Result** (`test/results.json`, `9ab8179e…b2cb`; pooled over the six areas).

| Output | C_hv | K_hv | F_hv | Detected km |
|---|---:|---:|---:|---:|
| **v7 (W300, hv truth, 29 + 12 areas, τ 0.35)** | **0.322** | **0.197** | 0.245 | 171 |
| v5 (τ 0.5) | 0.456 | 0.130 | 0.202 | 352 |
| v5 at τ 0.55 | 0.430 | 0.147 | 0.219 | 288 |
| v6 (v5 model, τ 0.8) | 0.253 | 0.321 | 0.283 | 81 |
| P_v4 + NFA | 0.364 | 0.063 | 0.107 | 518 |

- **Verdict:** ΔK_hv = +0.068, 95% [0.032, 0.124]. Its lower limit is at least δ = 0.03, so on correctness
  alone the verdict is *established worthwhile improvement*.
- **Guardrail failed:** ΔC_hv = −0.134, 95% [−0.237, +0.005], against an allowance of −0.05. **The improvement
  is therefore not established.** Development had put v7's completeness 0.02 below v5; on fresh areas it was
  0.13 below.
- **Tile bootstrap (152 tiles, secondary):** ΔK [0.034, 0.104], ΔC [−0.217, −0.060], ΔF [0.006, 0.080].
- **Secondary comparisons:**
  - Against v5 at 0.55: ΔK +0.050 [0.013, 0.096] and ΔC −0.108 [−0.195, +0.009].
  - Against v6: ΔK −0.124 [−0.182, −0.056] and ΔC +0.070 [0.031, 0.151]. F_hv is 0.245 for v7 against 0.283
    for v6, with ΔF [−0.114, +0.011].
  - Against P_v4 + NFA: ΔF +0.138 [0.059, 0.248].
- **Per area (C / K, v7 against v5):**

  | Area | v7 C / K | v5 C / K |
  |---|---|---|
  | 01 | 0.12 / 0.11 | 0.40 / 0.09 |
  | 02 | 0.14 / 0.19 | 0.16 / 0.13 |
  | 03 | 0.37 / 0.17 | 0.46 / 0.10 |
  | 04 | 0.73 / 0.47 | 0.64 / 0.27 |
  | 05 | 0.82 / 0.21 | 0.82 / 0.20 |
  | 06 | 0.43 / 0.13 | 0.74 / 0.11 |

  K rose in all six areas. C fell in five, most in 01 and 06 and only by 0.004 in 05, and rose only in 04.
- **Leave one area out:**
  - ΔC stays between −0.05 (without 01) and −0.17.
  - ΔK stays between +0.046 and +0.077.
- **Strata:**
  - ≥ 220 kV, one area: C 0.143 against 0.156, K 0.188 against 0.132.
  - 110 kV: C 0.369 against 0.535, K 0.199 against 0.130.
- **Level.** This cohort is harder than the v6 fresh areas: v5 scores C 0.456 and K 0.130 here, against 0.644
  and 0.223 there.
- **Maps** (`v7_maps.jpg`, `v7_maps_by_area.pdf` in the vault attachments):
  - Area 02: both v5 and v7 almost entirely miss the straight 330 kV line crossing open farmland.
  - Area 01: v5 follows parts of the urban 110 kV lines in east Tallinn, and v7 drops most of them.
  - Area 06: v5 traces most of the north–south line, and v7 only parts of it.
  - Area 05: v7 adds detections along streams and ditches.
