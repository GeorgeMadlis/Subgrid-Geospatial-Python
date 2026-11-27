# Pärnu corridor: purpose and conditional edge localisation

- Research working note: [Pärnu corridor and edge investigation](../../Second-Brain-Subgrid-Geospatial/08_Working_Notes/Parnu_Corridor_Edge_Investigation.md); [AOI authority](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/AOI_and_Candidate_Linear_Disturbance.md); [purpose case](../../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/Corridor_Purpose_Investigation.md); [viewer catalogue](../../Second-Brain-Subgrid-Geospatial/05_Sources_and_Evidence/Interactive_Geospatial_Applications.md). Research HEAD when inspected: `fb3c7e54a34b3b4e6af4b189eea5743fa1caf0ae`; new notes and catalogue edits are uncommitted and therefore not represented by that commit. Python starting HEAD: `598718055b7aced22b34c9438d23757dc2e623e2`.
- Configuration: [parnu-corridor.json](parnu-corridor.json). The run-specific inspection map is built with `python3 -m subgrid.build_map`; see the run summary below.

## Inputs and geometry

- Adopt the existing EPSG:3301 rectangle `[533841.76, 6477730.43, 536642.07, 6479586.97]` (xmin, ymin, xmax, ymax), as specified in the AOI note, SHA-256 `d0c067730282172712fe31d285fa51ad069cfaa976c5c9b8d0b58d1477601622`. Proposed enclosing EPSG:3301 rectangle `[533841.76, 6477730.43, 536763.36, 6479586.97]` and original quadrilateral are distinct alternatives. The SE quadrilateral vertex is outside the adopted rectangle by 121.29 m; do not silently expand it.
- Axis: `../Second-Brain-Subgrid-Geospatial/04_Problems_and_Cases/attachments/candidate-centreline.geojson`, research HEAD above, SHA-256 `fbfa952d0d357229d8a77c136c7663e953ae40894fce29b6661812143ecfc1ad`. One manually interpreted 11-vertex LineString; coordinate values are longitude/latitude (GeoJSON WGS84, CRS84 ordering), endpoints approximately `(24.627463145, 58.443952582)` and `(24.579929574, 58.452993392)`. Its `source_crs` property says EPSG:3301 and is provenance, not its coordinate CRS. Uncertainty unquantified; no surveyed boundary or class. Transform with explicit axis order and validate, clipping only for selected AOI display while retaining the original.
- At task preparation, optical imagery, independent reference edges and infrastructure data had not been selected or acquired; see the run below. Record each provider, asset ID, source path/URL, revision or SHA-256, observation/acquisition date, CRS, grid, resolution, licence, access method and coverage before use. Existing `python3 -m subgrid acquire` imports permitted direct assets with a manifest; do not use viewer URLs as asset URLs. The run below records subsequent acquisition and results.

## Questions and evaluation

1. **Purpose:** compare power transmission, railway, road, forestry and shared or successive use by alignment, status, identifiers and dates across dated imagery and independent operator, plan and register records. Original cause and present use are separate; a nearby or planned line is not proof, and common OSM lineage is not independent confirmation. Record observations, contradictions and uncertainty; no local identity is established.
2. **Conditional Stage B:** using the manual Stage A axis, test whether a blurred optical edge model improves each clearing edge's location over the strongest-gradient baseline relative to independently digitised, dated orthophoto edges. Mixed forest/clearing reflectance changes with edge position within a sensor's spatial response, but contrast, blur and noise limit identifiability. Construct local metric normals to the axis and sample both sides; flag sharp bends, endpoints and competing transitions. Use the same profiles and valid support, account for georegistration, shadows, PSF uncertainty and temporal change, and compare signed/absolute cross-track errors, failures and uncertainty on spatially held-out segments. The reference is an aerial observation, not a field survey. No individual object or purpose is inferred from an edge.

## Prior implementation patterns inspected

GitHub `GeorgeMadlis/sentinel-monthly-forest-cover` commit `bb1b51437a4df274c5bca2c4a66b742c2ef21a93`, directory `reviews/20261006T174722Z-sentinel-road-investigation/`: actual Python files listed were `add_metrics.py`, `audit.py`, `experiment.py`, `fetch_orthophotos.py`, `finish_review.py`, `persistence.py`, `plot_signals.py`, `verify_and_figures.py`, `write_report.py`. Read `fetch_orthophotos.py`, `experiment.py`, `verify_and_figures.py`, `finish_review.py`, `write_report.py` and followed imports into `forest_change/raster.py`, `forest_change/leaflet.py`, `forest_change/providers.py`, `forest_change/evidence.py` at that commit. No code copied yet.

Applicable patterns: provenance ledger with request, hash, layer year distinguished from actual acquisition; explicit output grid and windowed warping with nearest for categorical and bilinear for continuous data; matched-footprint preview overlays and separate analysis grid; vendored Leaflet assets and local link audit; checksum inventories and limitations. Verify provider permissions and response content; a WMS rendering and requested sampling are not native orthophoto data. The example uses a broad 24.4–24.9° E, 58.2–58.6° N AOI, display EPSG:3857, derived EPSG:3301 WMS requests and an analysis grid from its prior run; it compares 2025 reference and 2026 target Sentinel data, with 2024/2025 WMS layer labels. Its screen-derived ROIs, years, thresholds, grids, access assumptions and sample sizes are not validated for this task. Registration checks there are coarse, not subpixel reference accuracy.

## Next implementation and validation

Build a local inspection map from the configuration: show selected AOI, clearly labelled alternatives, original provisional line and verified general viewer links, with visible provenance and no claimed imagery or data connections. Validate CRS, extents, coordinate order, links and generated assets; record command, revision, hashes and results in a run summary. Later acquire appropriate dated imagery and independent references before fitting or assessing either method. Keep credentials, raw data and full run outputs in ignored locations; leave changes uncommitted.

## Implementation run, 26 November 2026

The Python workflow is now available as `python3 -m subgrid.parnu` with `acquire`, `analyse` and `evaluate` subcommands; see the README for commands and import instructions. The earlier map-building step remains a separate, unimplemented task. The run used the adopted rectangle and the provisional axis, and did not establish corridor purpose or accuracy.

Run directory: `runs/parnu-20261126` (ignored). Commands:

```sh
MPLCONFIGDIR=/private/tmp/subgrid-mpl python3 -m subgrid.parnu acquire --run runs/parnu-20261126 --candidates 5
MPLCONFIGDIR=/private/tmp/subgrid-mpl python3 -m subgrid.parnu analyse --run runs/parnu-20261126
MPLCONFIGDIR=/private/tmp/subgrid-mpl python3 -m subgrid.parnu evaluate --run runs/parnu-20261126
MPLCONFIGDIR=/private/tmp/subgrid-mpl python3 -m unittest discover -s tests -v
```

Sentinel-2 L2A item `S2C_MSIL2A_20250910T094051_R036_T35VLE_20250910T131012`, acquired 2025-09-10, was selected after comparing AOI SCL clear coverage for five candidates. Its SCL clear fraction is 1.0 using classes 4–7; class 7 is uncertain. RGB, B08 and SCL AOI windows and previews were acquired. Overpass timed out; no OSM counts or corridor-purpose conclusion are available. A separate Overpass mirror also timed out. No dated orthophoto crop, official feature geometry or independent edge labels were acquired. The [national orthophoto download page](https://geoportaal.maaamet.ee/eng/spatial-data/orthophotos/download-orthophotos-p662.html) offers map sheets; the appropriate sheet and imagery date have not been established. The manifest preserves failure details, provenance and checksums.

The analysis sampled 64 transects and 128 side profiles, producing 256 method predictions and a diagnostic plot. These are exploratory positions, not validated edges. Accuracy is pending; the synthetic known-edge test passed. The AOI, provisional axis, previews, rasters, samples, predictions, annotation template and manifest are available for a downstream viewer, but Prompt 3 integration has not been verified.

## Offline inspection map, 26 November 2026

Built from `runs/parnu-20261126/manifest.json` and its recorded files with:

```sh
python3 -m subgrid.build_map --run runs/parnu-20261126 --output runs/parnu-20261126-map
```

Outputs are `runs/parnu-20261126-map/` and `runs/parnu-20261126-map.zip` (ignored). Open `index.html` directly, or from the extracted directory run `python3 -m http.server 8000 --bind 127.0.0.1`. Source: `subgrid/build_map.py` and `subgrid/map_assets/`, with Leaflet 1.9.4 vendored under its BSD licence. This builder explicitly rejects runs with different OSM or reference availability rather than misrepresenting them. Alternative AOIs are not in this run manifest and were not added.

The run contains no OSM snapshot, orthophoto or independent edge labels, so infrastructure overlays, infrastructure feature popups and reference errors cannot be inspected; acquire and document those inputs before extending this map. The 2025-09-10 Sentinel imagery and model outputs do not establish purpose or accuracy. An EPSG:3301 source-pixel centre was transformed to the EPSG:3857 display grid and back with less than 0.01 m numerical error; this tests coordinate transformation, not physical image registration. The AOI bounds fall within the display footprint. The imagery uses a shared Web Mercator grid, bilinear for continuous bands and nearest for SCL. Independent surveyed control and visual inspection are still needed to assess actual alignment.

ZIP integrity passed. A fresh extraction opened via `file://` in headless Chrome with offline network emulation and external DNS blocked. The AOI fit, zoom, NIR toggle, opacity, transect profile, profile prediction hiding, prediction popup and loaded true-colour/NIR images passed scripted browser checks; observed requests were local files. The quality-mask interaction, infrastructure popups, labels and visual alignment to independent control were not tested. Existing unit tests passed (1 test).

## OSM power towers and poles layer, 27 November 2026

Python source HEAD before this change: `b7ee472ea669f6e5386c339508faee6475367c8e`. AOI: `runs/parnu-20261126/aoi.geojson` ("previously defined rectangle EPSG:3301"); the builder checks that the power layer was clipped to this exact file by SHA-256. Commands:

```sh
python3 -m subgrid.osm_power --aoi runs/parnu-20261126/aoi.geojson --out data/raw/osm-power-parnu-20261127 \
  --overpass https://maps.mail.ru/osm/tools/overpass/api/interpreter --overpass https://overpass-api.de/api/interpreter
python3 -m subgrid.build_map --run runs/parnu-20261126 --output runs/parnu-20261126-map --power data/raw/osm-power-parnu-20261127
```

Source: OpenStreetMap through the Overpass API (`https://overpass-api.de/api/interpreter`), OSM base `2026-11-27T09:16:57Z`, © OpenStreetMap contributors, ODbL 1.0. The query selects nodes tagged `power=tower` or `power=pole` in the AOI bounding box, plus the power ways that pass through them; points are then kept only if the AOI polygon covers them. The raw response, query, GeoJSON and a manifest with checksums are in `data/raw/osm-power-parnu-20261127/` (ignored). FLOSM shows the same OSM nodes, so it is not an independent source. An earlier attempt the same morning returned 502 from overpass-api.de and timed out on other mirrors. The first successful response (mail.ru mirror) was discarded because it lacked way node lists, so points could not be linked to lines.

Observed: 29 towers and 13 poles, all 42 in the bbox also inside the polygon. Nine towers are on OSM way "Harku — Lihula — Sindi 330/110 kV" (`voltage=330000;110000`) and two on a 35 kV line. The other 31 nodes (18 towers, 13 poles) are not members of any OSM power way. No node has `ref`, `operator`, `material` or `design` tags. Interpretation, not verified: towers next to the provisional centreline suggest a mapped transmission line along part of the corridor. Pole and tower positions are as mapped by volunteers, not surveyed. Completeness is unknown; low-voltage poles may be missing. No cross-check against ETAK lines or orthophotos was done.

The map bundle `runs/parnu-20261126-map.zip` was rebuilt (SHA-256 `98ad553c…5e46`). It adds "Infrastructure · Power towers" and "Power poles" layers with popups showing tags, parent line, OSM version and edit time, and an external OSM link. It also adds `power_points.geojson` with its manifest for GIS use, an inventory entry and ODbL attribution in the map and `LICENCES.txt`. The previous bundle is preserved as `runs/parnu-20261126-map-v1-no-power(.zip)` (SHA-256 `fe21cc4f…3662`). Railway and road overlays remain unavailable.

Verification: unit tests passed (3 tests, including AOI clipping and line linking). ZIP integrity passed. A fresh extraction opened via `file://` in headless Chrome with external DNS blocked. It showed 29 tower and 13 pole markers, an opened tower popup with line and OSM metadata, OSM attribution, the inventory entry and the loaded true-colour image. Visual check of a screenshot only; alignment to independent control was not tested.
