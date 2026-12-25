# WP2a: tracing power routes on the saved v5 maps

## Scope agreed on 25 December 2026

Follow WP2a of the [JEPA power-line plan](../../Second-Brain-Subgrid-Geospatial/03_Disciplines/JEPA_Power_Line_Detection_Plan.md#4-wp2-trace-routes-by-minimising-energy). Research base `7400bd2935f6625166e5cb1e4e28748ae1d0ea11` with that plan uncommitted. Python base `d2201777b2cdd1326a20793584b64d4476140552` with the new [tracer](../subgrid/power_tracer.py) and [tests](../tests/test_power_tracer.py) uncommitted. The user approved starting the tracer on the saved maps and allowed changes to the proposed thresholds, if recorded.

- **Question.** On identical saved maps, does a step-by-step tracer recover more mapped high-voltage spans than ridge extraction followed by the existing linker, at the same review budget in km?
- **Inputs.** Read-only. The 43-area registry `runs/moss-las/aois.json` (SHA-256 `20942bc1…6fd9fd`), of which the 29 development areas and the four 10 × 10 km v5 areas have saved maps. Development maps are the out-of-fold v5 U-Nets (`runs/linear-v5/oof/UNET_{L,P}_s{0,1,2}`, three-seed means) and v4 boosted power (`runs/linear-v4/oof/P_v4.npz`). The v5-area maps are `runs/linear-v5/test_pred/v5_maps_used.npz` (`LAS__`, `POW__`, checked identical to the three-seed means) and `HGB_P_v4.npz`. MOSS maximum road probability, validity masks, OSM spans and the saved V5_LAS fragments come from `runs/moss-las/`. EPSG:3301, 10 m grids. No new imagery, model fitting or audit key.
- **Candidate maps.** `LAS` (v5 LAS U-Net), `POW` (v5 power U-Net), `PV4` (v4 boosted power) and `MAX` (cell-wise maximum of LAS and POW).
- **Population and status.** Development selects. The four v5 areas are scored once with the frozen protocol. **All four have been examined before**, including the rescore of their 154 missing spans. Their results are diagnostics on the same 213 spans as earlier comparisons, not a transfer test.

## Method

**Energy.** A tracer state is a position and bearing. An action turns by at most 15° and steps 40 m. For a plan of eight actions (320 m) the energy is the sum over steps of the mean class cost −log p, sampled every 10 m on the map smoothed with σ = 1 cell, plus 0.5 × |turn| in radians. Cells flagged invalid cost −log p_stop, which is neutral. Leaving the area costs a large penalty. This WP has no JEPA predictor, so the prediction-consistency term of the plan is absent (β = 0).

**Search.** CEM with 256 samples, 16 elites and three iterations, warm-started from the previous plan shifted by one step. Carry out the first step only, then replan. A step is weak when its mean cost exceeds −log p_stop. Take a weak step only if a later step of the best plan is strong and the bridged length stays at most 120 m. Stop at the area boundary, on a loop within 15 m, on reaching an accepted path, or when no strong step lies ahead. Trailing weak steps are removed.

**Seeds.** Local maxima of the smoothed map in 150 m windows whose raw value is at least 0.6, strongest first. The bearing is the direction with the lowest mean cost along a 320 m line through the seed, scanned in 5° bins. Skip seeds within 40 m of an accepted path. Trace both ways. Keep paths of at least 200 m, unless at least 70% of their length lies within 20 m of an accepted path. No mapped geometry, class or support enters seeding, tracing or ranking.

**Arms on the same areas.**

| Arm | Candidate paths |
|---|---|
| B0 | The saved V5_LAS ridge fragments, joined by the existing linker at three mean spans, as in the earlier review |
| B1 | Ridge extraction (`extract_nms`, hysteresis 0.4/0.6) on the tracer's selected map, joined by the same linker |
| T | The tracer on the selected map |

**Ranking and budget.** All arms use the earlier rule, length × (1 − median MOSS road probability sampled every 5 m). The budget is km per valid km², frozen from the saved development MOSS shortlist: 79.909 km over 151.568 valid km², **0.5272 km/km²**. The primary shortlist stops before the first path that would exceed an area's budget, as the plan specifies. A second shortlist skips such a path and continues. It was added as a sensitivity after the development selection showed that the primary rule selects nothing when the top path is longer than a small development area's budget.

**Score.** A mapped span counts once when both supports and its midpoint lie within 40 m of the same path, as in the [placement review](Tower-Placement.md). Long runs have at least ten consecutive valid high-voltage spans. Shortlisted km are classed by the majority reference class of their 10 m samples (40% rule). Bridged km count linker gaps above 15 m and tracer weak steps. These are map agreements, not verified breaks or field truth.

## Decision rules

1. **G2, landscape.** At development high-voltage route points every 100 m, at least 100 m from run ends, compute the mean class cost along 320 m rays in both directions for bearing offsets of −30° to +30° in 2.5° steps. A map passes if at least 60% of points have their minimum within 5° of the mapped bearing. Only passing maps enter selection. The plan's proposed 5° criterion is kept. The plan said "most points", fixed here as 60%. The check of rising energy at real line ends was not run: OSM way ends cannot be told apart from way splits, junctions and area edges without further inspection.
2. **Selection on development only.** Over passing maps and p_stop ∈ {0.2, 0.3, 0.4}, choose the most high-voltage spans (long and short runs) in the primary shortlist. Break ties by the power share of shortlisted km, then the lower p_stop. `select` freezes `protocol.json` with the tracer's source hash, and `score` refuses to run if the source has changed.
3. **No retuning** on the v5 areas after scoring.

### Changes from the plan, all before any real-data run except the last

- Smoothing σ = 1 cell instead of the first draft's 2, and the seed threshold applied to the raw map. In the synthetic test, σ = 2 lowered a 30 m line below the seed level. The ridge extractor also uses σ = 1.
- The stop rule was first drafted on the mean energy of the whole plan. The synthetic test showed that it trims about 200 m from every end, so it was replaced by the rule above.
- The seed bearing was first taken from the Hessian, which was 16° off on a synthetic line at 120°. It was replaced by the scan.
- Out-of-bounds cells first produced NaN energies and an empty plan. They now cost the floor probability, 0.02.
- After the development selection: the skip-rule sensitivity shortlist. It does not change the primary rule, the selection or the frozen settings.

## Commands

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=runs/power-tracer-20261225
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -u -m subgrid.power_tracer landscape --out $R/landscape > $R/landscape.log 2>&1
.venv/bin/python -u -m subgrid.power_tracer select --out $R/select --landscape $R/landscape/landscape.json > $R/select.log 2>&1
.venv/bin/python -u -m subgrid.power_tracer score --out $R/score --protocol $R/select/protocol.json > $R/score.log 2>&1
```

The MacBook Pro ran everything locally on CPU, Python 3.11.8, NumPy 2.4.6, SciPy 1.17.1 and Shapely 2.2.0. The workload is small, so the Mac mini was not used.

## Results, 25 December 2026

Runtime: landscape about 10 s, selection 3 min, score 481 s and the area-03 export 96 s, all on the MacBook Pro. The run directory is the ignored `runs/power-tracer-20261225/`.

### G2 landscape on development

729 route points on development high-voltage runs.

| Map | Minimum within 5° | Passes (≥ 60%) | Points where the map responds (≥ 0.4) | Of those, within 5° |
|---|---:|---|---:|---:|
| LAS | 39.5% | no | 254 | 65.4% |
| POW | 46.2% | no | 223 | 78.0% |
| PV4 | 63.5% | **yes** | 469 | 77.6% |
| MAX | 48.3% | no | 339 | 70.5% |

The mean energy curves of all four maps have a single valley at the mapped bearing. The by-response split was added as a diagnostic. It shows that the failures come mainly from route points where a map is silent, where the landscape is flat. A first run before the out-of-bounds fix gave 46.5% for POW. Every other value was identical. Only the final run is used.

### Development selection (PV4 only)

| p_stop | hv spans in primary shortlist (long + short) | Power share of shortlisted km |
|---:|---:|---:|
| 0.2 | 0 | 0.000 |
| 0.3 | 12 | 0.583 |
| 0.4 | **24** | 0.509 |

Frozen: PV4, p_stop 0.4. At 0.2 the top-ranked path in each small development area was longer than the area's budget, so the primary rule selected nothing.

### Frozen protocol on development and the four v5 areas

Spans covered by all candidate paths / by the primary shortlist. The skip-rule sensitivity is identical for every v5 row and differs on development only where shown.

| Population | Spans | B0 v5 LAS ridge | B1 ridge on PV4 | T tracer on PV4 |
|---|---:|---:|---:|---:|
| Dev, hv long runs | 112 | 22 / 7 | 33 / 25 | 51 / 4 (skip: 9) |
| Dev, hv short runs | 171 | 32 / 12 (skip: 16) | 42 / 31 | 61 / 20 (skip: 21) |
| **v5, hv long runs** | **213** | **32 / 24** | **61 / 58** | **95 / 71** |
| v5 area 01 | 25 | – / 3 | – / 8 | – / 5 |
| v5 area 02 | 42 | – / 13 | – / 16 | – / 17 |
| v5 area 03 | 104 | – / 0 | – / 25 | – / 41 |
| v5 area 04 | 42 | – / 8 | – / 9 | – / 8 |
| v5, other voltage, long runs | 419 | 112 / 39 | 48 / 30 | 93 / 41 |
| v5, other voltage, short runs | 53 | 19 / 2 | 10 / 2 | 17 / 2 |

B0's all-path counts reproduce the earlier review, 32 of 213 and 22 of 112. Under the earlier top-tenth rule (198.4 km) that review shortlisted 21 of 213. The km budget here (210.9 km) gives B0 24.

**Shortlisted km on the v5 areas by majority reference class.**

| Arm | Paths | km | Median path km | hv power | Other power | Road | Other LAS | Ignored line | None | Bridged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 152 | 209.6 | 1.12 | 13.4 | 8.3 | 100.6 | 31.8 | 31.9 | 23.6 | 11.7 |
| B1 | 252 | 210.3 | 0.66 | 22.7 | 13.5 | 53.7 | 13.4 | 8.6 | 98.4 | 12.4 |
| T | 53 | 204.8 | 3.56 | 22.7 | 3.6 | 50.0 | 7.6 | 0.0 | 120.9 | 13.2 |

### Interpretation (reviewer)

1. **Most of the gain comes from the map, not the tracer.** On the same budget, ridge extraction on PV4 (B1) covered 58 of 213 spans against 24 for the v5 LAS ridge (B0). The gain appeared in all four areas and on development. PV4 was chosen by the development landscape check, but the earlier [rescore](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/Power_Corridor_Rescore.md) had already shown that P_v4 responds on many missed spans. This comparison is therefore not blind to that prior finding.
2. **The tracer's advantage under the budget is not established.** It reached more spans with all its candidates everywhere (v5 95 against 61, development 51 and 61 against 33 and 42). In the shortlist it gained 13 spans on the v5 areas, but area 03 accounts for +16, while the other three areas lost 3. On development it covered fewer spans than B1 under either shortlist rule. Its paths are long (median 3.56 km), so few fit the budget, and the shared ranking rule favours length.
3. **More of the tracer's shortlist lies away from any mapped line**: 120.9 km against 98.4 for B1. This could be unmapped structure or false continuation. The orthophoto audit is unlabelled, and no verified-break set exists, so false joins were not measured.
4. All four v5 areas have been examined before. This is a diagnostic comparison, not transfer evidence.

### Retained files

| File | SHA-256 |
|---|---|
| `subgrid/power_tracer.py` | `b2f0340953ed97db524c0f90d038dbf06c45630e5ce6b4d104b3db85e1f8cb68` |
| `tests/test_power_tracer.py` | `ae440e67c1dc1ccbf43ecf8630cabbb88626a162c62b744514b6cfce6622fba5` |
| `landscape/landscape.json` | `1a49e49a99996cfafb634466b4e0843ebb80e8a27b9ccfccd1edd4260ed5a42b` |
| `select/protocol.json` | `3282843aa6a5224b6d972824fec4935ee6114eefed55f643f60211f803ad12e6` |
| `score/results.json` | `561b99204f354e203ea5a50ac78c6dce20f4439625e12ebf8afa07a855fd1965` |
| `score/paths.json` | `17a5a3be2fe523306cb7789e12ca63a19afa268b0ff426bdc9002e8a5886791c` |

`export/test_v5_03_paths_epsg3301.geojson` holds every candidate path of the three arms in area 03, with arm, shortlist flag, score and reference class, for inspection. The full suite of 94 tests passed before the run.

### Next steps proposed

- Rank on development before budgeting, for example by mean PV4 probability along a path, or by splitting tracer paths into pieces of about one span before ranking. Choose the rule on development only.
- Repeat B1 and T on the 14 v6 and v7 areas, also seen, with length ranking, because they have no MOSS maps.
- Label the 80-chip orthophoto audit, and build a verified-break set, before judging the unmatched km and false joins.
- Add the prediction-consistency term once WP1 features exist.
