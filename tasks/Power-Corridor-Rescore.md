# Power corridor rescoring: run record

Follows the [approved decision rules](power-corridor-rescore-rules.md) (SHA-256 `201b70dd…88d1`, approved
24 December 2026). Python base `d06d1ce` plus the uncommitted [module](../subgrid/power_corridor_rescore.py) and
[synthetic tests](../tests/test_power_corridor_rescore.py). Outputs are in the Git-ignored
`runs/power-corridor-rescore-20261224/`. No training, downloads, new imagery or changes to existing modules,
protocols or run folders.

**Status: `prepare` and `check` done; groupings decided and frozen on 24 December 2026. `score` has not been run.**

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

## Limitations

- Agreement with maps is not field verification, and ETAK and OSM may share omissions.
- At sharp bends a transect can meet a parallel line beyond the bend, which widens the envelope locally (seen in
  X00).
- The sensitivity runs at 50, 75 and 150 m leave every chain open, because the user's decisions apply only at
  100 m.
