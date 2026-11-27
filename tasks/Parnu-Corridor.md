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

## Sentinel-1 corridor-contrast layer, 27 November 2026

Python source HEAD before this change: `769bbf934d24341d750d43b1e0bb5421f9438b60`. The new `subgrid/sentinel1.py` and the `build_map --s1` changes were uncommitted when run. AOI: `runs/parnu-20261126/aoi.geojson` ("previously defined rectangle EPSG:3301"). Both the composite and the map builder check that AOI by SHA-256. Commands:

```sh
python3 -m subgrid.sentinel1 acquire --run runs/parnu-20261126 --out data/raw/s1-grd-parnu-20250801-20250930
python3 -m subgrid.sentinel1 composite --dir data/raw/s1-grd-parnu-20250801-20250930 --run runs/parnu-20261126 \
  --power data/raw/osm-power-parnu-20261127
python3 -m subgrid.build_map --run runs/parnu-20261126 --output runs/parnu-20261126-map \
  --power data/raw/osm-power-parnu-20261127 --s1 data/raw/s1-grd-parnu-20250801-20250930/composite
```

**Source.** Sentinel-1 IW GRDH (VV+VH) from the Microsoft Planetary Computer `sentinel-1-grd` collection, read with an anonymous collection SAS token, as for the run's Sentinel-2 assets. Retrieved 2026-11-27T09:45Z. The `sentinel-1-rtc` collection was not used because its description says a Planetary Computer account is required.

- **Search and selection.** The search for 2025-08-01/2025-09-30 returned 67 records. It found 52 passes after removing 13 duplicate catalogue records (with and without the datatake suffix) and 2 adjacent slices of one pass. Ten passes on descending track R51 were rejected because the AOI falls in the zero-filled near-range border of the swath, although the catalogue footprint covers it. This was checked separately: 0 valid pixels in the AOI box. The remaining 42 scenes, from 2025-08-01 to 2025-09-30, are on descending R153 (11) and R80 (10) and ascending R160 (11) and R58 (10).
- **Orbits and geometry.** 38 scenes used predicted orbits (PREORB) and 4 restituted orbits. At the AOI, incidence is about 32.6° ascending and 37.9° descending, and look azimuths are about 78° and 281°.
- **Provenance.** Per-scene product IDs, asset URLs, annotation XML SHA-256 values, windows and GCPs are in `scenes/*.json`. Search pages are in `stac_search.json` and checksums in `manifest.json` (SHA-256 `8c6699fb…25ea`); all are ignored by Git.
- **Annotation path.** In this catalogue the `schema-product-*` assets point to RFI annotations. The product annotation is taken from the same SAFE folder and checked by root element and polarisation.
- **Licence.** Contains modified Copernicus Sentinel data 2025, processed by ESA. Sentinel data legal notice applies.

**Processing.**

1. *Radiometry.* Ellipsoid gamma0 is computed from the calibration LUT, and range × azimuth thermal noise is subtracted, because the products had no noise correction applied. Values are floored at −50 dB.
2. *Geocoding.* Each scene is warped by GDAL thin-plate spline through the 16 annotation grid points near the window onto the run's Sentinel-2 grid: EPSG:3301, 10 m, 281 × 186, from `B08.tif`. The resampling is bilinear on linear power. The native GRD resolution is about 20 × 22 m on 10 m pixels.
3. *Height correction.* GRD positions assume the annotation height (about 15 m near the AOI). A scatterer higher by Δh is imaged Δh / tan(incidence) nearer the sensor, in opposite directions for ascending and descending passes. So the GCPs were moved for one effective scattering height, chosen to maximise the agreement between per-track composites.
   - The agreement curve over −20 to 80 m peaks at 56.7 m (r = 0.44). A secondary local maximum at 16 m reaches r = 0.30, and the uncorrected value is r = 0.33.
   - Independent check: without correction, the descending composite is offset 11.5 px (114 m) along the ascending look direction from the ascending composite. This implies about 60 m.
   - Interpretation: this is an effective height above the ellipsoid. It combines terrain, geoid and the height of C-band scattering in the canopy (layover of the forest edge). It is not a terrain height. The implied value depends on the approximate annotation height used.
4. *Harmonisation.* Each scene and polarisation was scaled to the stack median AOI level (VV −8.6 dB, VH −14.8 dB). Adjustments ranged from −0.9 to +1.8 dB. The scenes were then averaged in linear power.
5. *Normalisation.* Local contrast normalisation, (x − local mean) / local SD with a Gaussian σ of 20 px (200 m), was applied to VH in dB.

**Contrast diagnostics.** Corridor pixels are pixel centres within 15 m of OSM power-line segments: the 330/110 kV and 35 kV ways, joining consecutive nodes inside the AOI box (1,104 px). Background pixels are at least 60 m from those lines and from any OSM tower or pole: the rest of the image (45,685 px), or a 60–200 m ring around the lines. The metric is the AUC, P(background > corridor). It is invariant to display stretch.

Observed AUC against the rest of the image:

| Product | AUC |
|---|---|
| Single VH scene nearest the Sentinel-2 date (2025-09-11) | 0.617 |
| 42-scene VH composite without height correction | 0.609 |
| Ascending-only composite (height-corrected) | 0.711 |
| Descending-only composite (height-corrected) | 0.710 |
| Harmonised, height-corrected VH composite | 0.744 |
| Same, after local contrast normalisation (display layer) | 0.763 |
| VV composite | 0.739 |
| Cross-ratio VH − VV | 0.481 (no separation) |

Against the provisional axis, the display layer scores 0.704; the ring scores are 0.801 (OSM) and 0.739 (axis).

Interpretation: most of the gain comes from temporal averaging and geometric harmonisation. Local normalisation adds a little to the score. In the images it mainly stops large dark fields competing with corridors.

The normalisation σ was chosen from a scan against the same OSM reference (5–30 px gave 0.705–0.763), so the display score is optimistic. The axis is largely the same corridor, so it is not independent validation. The background also contains corridor stretches between unlinked OSM towers, which lowers the scores.

**Map.** The bundle `runs/parnu-20261126-map.zip` was rebuilt (SHA-256 `d9d6432e…577a`).

- It adds "Imagery · Sentinel-1 VH local contrast (42 scenes, 2025-08-01 to 2025-09-30)", off by default, with an opacity slider.
- The layer is warped bilinearly onto the shared Web Mercator display grid and stretched from −2.05 to 1.76 local SD units (2nd–98th percentile). Corridors are dark.
- It also adds a legend line, an inventory entry with provenance and scores, and the Copernicus attribution in the map and `LICENCES.txt`.
- For GIS use it includes `sentinel1_products.tif`, a 4-band EPSG:3301 GeoTIFF with VH dB, VV dB, VH local contrast and VV+VH local contrast, plus `sentinel1_manifest.json` and `sentinel1_contrast.json`.
- The previous bundle is preserved as `runs/parnu-20261126-map-v2-power(.zip)` (SHA-256 `98ad553c…5e46`).

**Limitations.**

- A single effective height is used for the AOI.
- Steel towers and buildings are bright point scatterers, so a corridor is not uniformly dark.
- Local normalisation also darkens roads, ditches and field edges.
- Predicted orbits may add per-scene shifts; residual per-scene co-registration was not done.
- No independent control was used, so absolute alignment and corridor edges are not validated.

**Verification.**

- Unit tests passed: 9 tests, 6 of them new, covering selection, LUT interpolation, gamma0 with noise, the height-shift direction and magnitude, AUC and local contrast.
- ZIP integrity passed.
- A fresh extraction opened via `file://` in headless Chrome with external DNS blocked. The Sentinel-1 layer loaded (281 × 186 PNG) with the same bounds as the true-colour layer. The legend, inventory, opacity slider and attribution were present, with no external requests or console errors.
- A screenshot showed dark linear corridors under the OSM tower markers. This is a visual check only.
