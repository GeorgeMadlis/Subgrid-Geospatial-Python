# Testing Sentinel-1 tower spacing along linked corridors

## Question and scope

Can several detected linear structures form one long enough path for the blind tower-spacing scan to work? Can the scan recover spacing even along a mapped high-voltage line? Requested follow-up to [the all-AOI run](MOSS-LAS-All-AOIs.md) and [§8 of the research note](https://github.com/GeorgeMadlis/Second-Brain-Subgrid-Geospatial/blob/a01460d1491c2d86c9a0e06e1912a0f6bdebe6a9/04_Problems_and_Cases/MOSS_LAS_All_AOIs.md). This is exploratory. The earlier test regions have already been used.

## Plan recorded before scoring linked paths on 19 December 2026

- Use the existing 43-area registry in `runs/moss-las/aois.json` (SHA-256 `20942bc1090b09593088d075d283bde29c884dae454223c5a2ad7296123fd9fd`). Keep v3 dev29, v3 south-east 10 and v5 test 4 separate. Use their EPSG:3301 grids with no boundary changes. Read the cached object geometries and June–August 2025 RTC stacks. No new acquisition or fitting.
- Use v5 LAS where available (33 areas) as the primary detector. Check MOSS maximum and mean separately (43 each). Within each area and detector compare single fragments, the original 15 m / 25° junction rule, and extensions across aligned gaps of up to three mean high-voltage spans. Also report six spans as a sensitivity check. Match each end at most once and prevent cycles.
- For gaps over 15 m, use the outer 150 m of each fragment or the whole fragment if shorter. Require both ends to face the gap within 15° and limit the projected lateral error to 40 m at each end. Prefer junctions, then shorter gaps. Keep the actual polylines and insert straight bridges. Require end-to-end extent of at least ten development mean high-voltage spans (2,886.74 m), extent/path length ≥ 0.95 and ≥ 50% of path length on input fragments. Record the bridge lengths. Link without consulting class, support positions or radar.
- Apply the previous 5 m profile and irregular-comb test to the **whole** path including bridges. Use 250–330 m periods in 10 m steps (primary VV), with the original 150–450 m scan for comparison. Retain the same 199 draws and 0.05 nominal threshold. Record VH and the VV/VH average as diagnostics. Count all road hits and other hits. The bands, channels and overlapping variants are dependent. Treat individual p-values as exploratory.
- Score the reference class on the whole path using the previous 40% rule. Also count consecutive OSM ≥110 kV spans on a single way with both supports and the midpoint within 40 m of the path. Length alone does not establish a span count. Compare the blind scan with the paired support-versus-midpoint VV test on matched runs of ≥10 spans.
- Repeat the paired test on all mapped lines as a consistency check. As a diagnostic, scan the centrelines of contiguous mapped high-voltage spans using the same profile and both bands, withholding positions from the scan. Use the same ≥10 actual spans threshold for this control even if the path is shorter than 2,886.74 m. Weak references and common endpoints limit inference.

## Exploratory follow-up selected after seeing the endpoint results

The endpoint rule produced no high-voltage matches at ten spans. Some v5 fragments near power lines appeared aligned over kilometres despite divergent local headings. On the four already used 10 km squares, compare the same LAS fragments with a second layer that adds the existing frozen v5 Stage B power predictions (p ≥ 0.5). No training or reference features enter the joins.

Join distant fragment ends with a straight axis. Accept fragment chords within 15° with both ends within 40 m of the axis. Count occupied 10 m bins by projecting 10 m samples within that strip. Count each bin only once even if two predictions overlap. Keep axes spanning at least ten development mean spans with ≥50% coverage and no gap over six spans. Prefer the largest number of occupied bins, breaking ties by coverage, and use each fragment once per layer. Reapply the same paired and blind checks and record median MOSS road probability for diagnosis. This is a separate, post hoc analysis.

## Run record, 19 December 2026

Run locally on the MacBook Pro using Python 3.11.8, NumPy 2.4.6, SciPy 1.17.1 and Shapely 2.2.0. No new imagery, model inference or remote jobs. The [input record](MOSS-LAS-All-AOIs.md) documents the product IDs, grids, reference snapshots and acquisition manifests. The [v5 protocol](linear-v5-protocol.json) defines the extra predictions. The initial comparison plan is commit `00d294f`. Code revisions in execution order were `2c92b78`, `6a31e10` and `b43671a` (spacing code committed after execution). Unrelated probe and template edits were present.

```sh
export MPLCONFIGDIR=/private/tmp/subgrid-mpl
mkdir -p runs/moss-las/linked/axes
.venv/bin/python -m subgrid.linked_corridors > runs/moss-las/linked/run.log 2>&1
.venv/bin/python -m subgrid.corridor_axes > runs/moss-las/linked/axes/run.log 2>&1
.venv/bin/python -m subgrid.corridor_spacing > runs/moss-las/linked/spacing.log 2>&1
.venv/bin/python -m unittest discover -s tests -v
```

The June–August 2025 VV and VH mean profiles use the previous cross-track maximum within 10 m, in dB above a 200 m running median. Each scan compares the best mean over regularly spaced positions with 199 maxima from irregular grids on the same profile. The seed is the first four bytes of the SHA-256 of the path WKB, little endian. The same path uses the same draws across channels. The original implementation truncates any irregular grid that extends past the profile, so effective counts can differ. The p-values are nominal throughout.

### Observations

All long candidates came from the four 10 km squares. No qualifying v5 path came from the 29 development areas. The 10 south-east areas have only MOSS layers, which produced no long paths there. Variant counts overlap.

| Detector | Single | Junction | Three-span gap | Six-span gap | Road / other at three spans | VV hits at three spans, narrow / original |
|---|---:|---:|---:|---:|---:|---:|
| v5 LAS | 3 | 13 | 15 | 15 | 14 / 1 | 0 / 0 |
| MOSS maximum | 6 | 11 | 12 | 12 | 11 / 1 | 1 / 0 |
| MOSS mean | 8 | 10 | 12 | 12 | 11 / 1 | 0 / 0 |

- The 15 primary v5 paths joined 61 fragments over 67.77 km including 1.57 km of bridges. Five crossed a gap over 15 m. No endpoint variant qualified as a power corridor. The MOSS maximum hit was a mapped road.
- The exploratory axes yielded 13 LAS candidates and 16 with Stage B added. Each layer found the same high-voltage route in `test_v5_01`. The two axes measured 3.31 and 3.97 km, had 68% and 60% bin coverage and gave narrow VV p = 0.520 and 0.390 (original 0.900 and 0.965). Only seven consecutive mapped spans matched either axis, covering 3.10 km with mean paired VV +0.12 dB. The ten-span paired test was ineligible. Two LAS and three combined-layer narrow VV hits were on road or other mapped structures. Neither band identified the additional lower-voltage match.
- At known positions, 17/19 high-voltage way–area pairs with ≥10 valid spans showed positive mean VV excess, 12/19 at one-sided Wilcoxon p < 0.05. On the 19 contiguous mapped controls in 13 areas, the blind VV scans flagged 2/19 narrow (both p = 0.045, neither significant at known positions) and 1/19 original (p = 0.005). VH flagged 1 and 3, the VV/VH average 0 and 2. No blind result clears 0.05/19. Adjacent spans share supports and some areas share a way.
- A post hoc diagnostic let the mapped support distances choose each route's best period and phase, extending the grid beyond its ends. At ±10 m along the line, 116/368 support occurrences aligned in the narrow band and 147/368 in the original band. The median within-route shares were 33% and 42%. This measures geometric compatibility, independent of radar brightness. It cannot establish individual tower detections.

### Verification and outputs

All 43 RTC file hashes matched their manifests. All six earlier per-line summaries (three channels by two voltage groups) reproduced exactly. The four v5 LAS geometry lists matched the earlier test export. Checks on all 129 endpoint records across variants reconciled path and bridge lengths, verified coverage, limits, fragment uniqueness within variants and agreement with the exported geometries. All 29 axis records passed length, coverage, maximum gap and fragment reuse checks. The final suite passed 43 tests. Some mapped discs were outside the raster and gave all-NaN warnings. Invalid pairs were excluded. The initial diagnostic needed explicit conversion of JSON nulls to missing floats, now covered by a regression test. All scanned profiles had full VV coverage.

All full results are ignored under `runs/moss-las/linked/`. The two `results.json` files include per-area input hashes or the parent result hash. GeoJSON coordinates use EPSG:3301. Fragment indices are zero-based within the detector layer, with Stage B appended for combined axes.

| Output | SHA-256 for this execution |
|---|---|
| `results.json` (93 s) | `7706af380601e580ba8c53a8ecf658a82047e31d772f1e580221e0a6d09fc24b` |
| `axes/results.json` | `974e38768468afbe486407c5272a7acc93026fe4f5ee13ee3878a222fb4f904e` |
| `spacing_diagnostic.json` | `cafd1a86b2154dd9ece82ff682d8fd622eb8a424e0914a355465b818c289c0d6` |
| `axis_pairs.json` | `7f176b99c8c30a1fe6cbddf2e35a3cc27809d2301410afea550350a9552ea927` |

**Interpretation.** The ten-span screen failed to deliver enough mapped high-voltage spans for an end-to-end sensitivity estimate. Before repeating on fresh geography, compare a variable-spacing model with geometry alone and matched road controls, score position recovery on held-out supports and check whether separate orbit directions add useful radar information.
