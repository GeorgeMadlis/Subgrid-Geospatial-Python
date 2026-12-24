# Power corridor rescoring: run record

Follows the [approved decision rules](power-corridor-rescore-rules.md) (SHA-256 `201b70dd…88d1`, approved
24 December 2026). Python base `d06d1ce` plus the uncommitted [module](../subgrid/power_corridor_rescore.py) and
[synthetic tests](../tests/test_power_corridor_rescore.py). Outputs are in the Git-ignored
`runs/power-corridor-rescore-20261224/`. No training, downloads, new imagery or changes to existing modules,
protocols or run folders.

**Status: done. Groupings frozen and `score` run on 24 December 2026; outputs in `runs/power-corridor-rescore-20261224/score/`.**

## Commands

```bash
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/subgrid-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R=runs/power-corridor-rescore-20261224
.venv/bin/python -m unittest discover -s tests                      # 87 tests, OK
.venv/bin/python -u -m subgrid.power_corridor_rescore prepare --out $R > prepare.log 2>&1   # 48 s
.venv/bin/python -u -m subgrid.power_corridor_rescore check --run $R > $R/check.log 2>&1      # 34 s
#   after the inspection: edit $R/groupings.json, write and commit tasks/power-corridor-rescore-protocol.json
#   with rules_sha256 and groupings_sha256, then once:
# .venv/bin/python -u -m subgrid.power_corridor_rescore score --run $R > $R/score.log 2>&1
```

MacBook Pro, Python 3.11.8. `prepare` was run twice: the first run's chain figure was unreadable, so the folder
was deleted and rebuilt with a cross-section profile panel. Nothing else changed between the two runs.

## How the rules were implemented

Choices approved with the plan on 24 December 2026:

- **Duplicates and grouping use transects.** A sample's perpendicular must meet the other line within the limit
  (15 m for duplicates, 100 m for grouping), and that line must be within 20° there. Straight-line distance was
  rejected because a line would pair with the end of a short neighbour up to 80 m beyond its tip, so overlaps
  under 200 m would merge.
- **Corridors are stretches, not whole lines.** Lines share a corridor only where they run together for at least
  200 m of consecutive samples. Elsewhere each line is its own corridor. A shared stretch whose outermost lines are
  more than 100 m apart on any transect becomes an open chain for the user.
- **Sample order:** voltage (ETAK `nimipinge`, OSM `voltage`, highest value if several), then length, then source
  ID. Voltage and IDs come from the raw ETAK and OSM files and are checked against the saved reference line by line.
- **Open chains** are class U in Part A. Part B drops their reference samples and the detection samples inside
  their zone from D onwards, and reports their length. `S0_domain` is S0 restricted to the same domain, so that
  D changes only the duplicates.
- **Leave-one-system-out thresholds** are ⌈n/3⌉ and ⌊n/10⌋ of the spans that remain (52 and 15 at n = 154).
- **Freeze:** `score` requires a tracked `tasks/power-corridor-rescore-protocol.json` holding the SHA-256 of the
  rules file and of `groupings.json`. It also requires a passed `check.json` made with the same module source.
  It rebuilds the automatic corridors and stops if they differ from `groupings.json`.

A Python audit hook stopped `prepare` from opening any detection, probability map, score or results file.
`prepare.json` lists the 194 files it opened or wrote. The inputs were cohort files, reference labels, validity
grids, raw ETAK and OSM, the `test_v5_03` OSM supports, `moss-las/aois.json` and `towers.json` (VV validity of the
span positions).

## Results of `prepare` (reference lines only)

- **Duplicates.** 28,512 of the 28,514 OSM ≥ 110 kV samples that have a parallel ETAK line within 100 m lie within
  15 m of it (median 0.92 m, 99th percentile 5.2 m). Removing duplicates roughly halves the hv samples:
  - v5 areas: 13,473 → 6,740;
  - v6 areas: 25,209 → 12,907, or 129 km against the 137 km of ≥ 35 kV line in the cohort table.
- **Multi-line corridors (automatic):** three in `fresh_hv_04` and four in `fresh_v7_01`. All other corridors are
  single lines.
- **Open chains: one,** `test_v5_03` X00. It holds the three long routes (ETAK 4503063 330 kV, 4500958 110 kV and
  4499904 330 kV), 32.4 km of samples. The 110 kV line runs about 30 m from the first 330 kV line, and the second
  330 kV line runs about 70–90 m from it. The width exceeds 100 m in only two places: where the second 330 kV line
  diverges at the western end (up to 130 m), and a short spike to 230 m at the sharp bend about 9 km along, where
  the transect meets the line beyond the bend.
- **Shared clearing (`test_v5_03`, 104 spans, midpoints):**
  - before removing duplicates: 104 of 104 within 100 m of another hv line;
  - after: 101 of 104 (97.1%), whether or not the other line must be parallel.

## Results of `check` (rules section 8, step 2)

| Check | Reproduced | Expected |
|---|---|---|
| Synthetic tests | 18 passed | all pass |
| v5 on the v5 areas | 5,577 of 13,473 hv samples | 5,577 of 13,473 |
| v6 on the v6 areas | 25,209 samples, C 0.521, K 0.496; per-area counts equal `results.json` | same |
| v7 on the v7 areas | C 0.322, K 0.197; per-area counts equal `results.json` | same |
| Span trace | 154 / 10 / 17 / 11 / 21 of 213; every span outcome equals `span_trace.csv` | same |
| `test_v5_03` | 94 of 104 missing | same |
| Wider candidates | 74 of the 154 | same |
| Routes used by `prepare` | the same three `test_v5_03` routes and span counts as the trace | — |

`check.json` records the module SHA-256 `f073db0c…`.

## Decisions and freeze

The user inspected the maps and decided the one open chain, `test_v5_03` X00 (L000, L001 and L002; pieces
`L000.1`, `L000.3`, `L002.1`, `L002.3`, `L001.0`): **group**, as one three-line corridor. That is the only
change to `groupings.json` (line 258, `"open"` to `"group"`). A dry run on the reference lines only, under the
`prepare` guard, rebuilt all 18 areas exactly as saved and resolved X00 to one corridor of five pieces.

[`power-corridor-rescore-protocol.json`](power-corridor-rescore-protocol.json) freezes the rules
(`201b70dd…88d1`) and `groupings.json` (`3fd05ef5…ed89`), with the checked module hash `f073db0c…`. The `score`
gate accepts it.

## First `score` attempt and fix

The first `score` run (08:41–08:46 UTC) computed Parts A and B and the sensitivity runs, then stopped writing
`part_a_spans.csv`: `write_csv` took its columns from the first row, and the B2 stage columns occur only on B2
rows. It wrote one row and no summary. Before the fix, its log showed per-area Part A class counts only, with no
coverages, chance rates or decisions. That attempt is kept in `score-failed-20261224/`, and the first check in
`check-f073db0c.json` and `.log`.

The fix changes only `write_csv`: its columns are now every key in any row, in order of first appearance. A
nineteenth synthetic test covers it. The full suite passed (88 tests), `check` passed again with the same section 8
values under module SHA-256 `78c2bd3a…`, and `score` reran from the start. The protocol's rules and groupings
hashes are unchanged; its recorded module hash `f073db0c…` is the code that passed the first check.

## Results of `score`

### Part A: the 154 spans (S2, T = 40 m)

| U | A | B1 | B2 | C2 | C1 | C0 |
|---|---|---|---|---|---|---|
| 2 | 2 | 34 | 97 | 14 | 5 | 0 |

- **Chance:** 2 spans in A against 4.7 expected from shifted controls; 148 spans had shifted positions.
- **Both U spans** have invalid pixels. No grouping is open after X00 was grouped.
- **`test_v5_03`:** A 2, B1 27, B2 62, C2 2, U 1. Without it: U 1, B1 7, B2 35, C2 12, C1 5.
- **Where B2 spans were lost**, per map: LAS mostly at the mask (67 of 97), the power U-Net at the mask (88),
  P_v4 at the centreline (43).
- **Does scoring explain the losses?** A + U = 4 ≤ 15, so "separate scoring explains little". **Unstable:** under
  S3 (T = 60 m), A rises to 28 (17.2 above chance; 27 of them in `test_v5_03`) and A + U = 31, so the result is
  "unresolved". Under section 7, no action follows from this decision.
- **What comes next?** E = 131 > N = 19 and E\* = 124.4 > N\* = 25.6 (shifted share of N 0.74), so "work on
  extraction". Stable: S3, each corridor system left out, and U assigned to E or to N give the same answer.
- **Against the recorded expectation:** as predicted, most `test_v5_03` spans fall in B rather than A, and S2 and
  S3 disagree there.

### Part B: coverage by cohort

The order of methods does not change in any variant or cohort. S0_domain equals S0, because no chain is open.

| Cohort, method | C at S0 | C at S2 | K at S0 | K at S2 | Chance C at S0 | Chance C at S2 |
|---|---|---|---|---|---|---|
| v5 test, v5 power | 0.414 | 0.386 | 0.138 | 0.104 | 0.038 | 0.007 |
| v5 test, v5 LAS | 0.476 | 0.384 | 0.027 | 0.020 | 0.188 | 0.067 |
| v6 fresh, v6 | 0.521 | 0.491 | 0.496 | 0.434 | 0.011 | 0.003 |
| v6 fresh, v5 | 0.644 | 0.577 | 0.223 | 0.183 | 0.054 | 0.015 |
| v6 fresh, P_v4 + NFA | 0.610 | 0.516 | 0.087 | 0.076 | 0.084 | 0.022 |
| v7 fresh, v7 | 0.322 | 0.275 | 0.197 | 0.167 | 0.020 | 0.002 |
| v7 fresh, v6 | 0.253 | 0.233 | 0.321 | 0.289 | 0.010 | 0.002 |
| v7 fresh, v5 | 0.456 | 0.348 | 0.130 | 0.101 | 0.071 | 0.013 |
| v7 fresh, v5 at 0.55 | 0.430 | 0.336 | 0.147 | 0.118 | 0.051 | 0.008 |
| v7 fresh, P_v4 + NFA | 0.364 | 0.302 | 0.063 | 0.052 | 0.081 | 0.014 |

- Detected length per km hit roughly doubles from S0 to D because removing duplicates halves the reference length;
  read it within a variant, not across S0 and D.
- Chance rates are marked unreliable for 17 v7 corridors at S0 (18 at S2, 22 at S3), where fewer than half the
  shifted positions remain, and for 1 to 2 corridors in the other cohorts.
- All variants, per-area counts and the sensitivity runs are in `part_b.json` and `sensitivity.json`. The
  sensitivity runs leave chains open, so their U counts (65, 92 and 94) are not comparable with the primary run.

## Limitations

- Agreement with maps is not field verification, and ETAK and OSM may share omissions.
- At sharp bends a transect can meet a parallel line beyond the bend, which widens the envelope locally (seen in
  X00).
- The sensitivity runs at 50, 75 and 150 m leave every chain open, because the user's decisions apply only at
  100 m.
