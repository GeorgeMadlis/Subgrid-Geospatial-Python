# Subgrid Geospatial Python

Python execution companion to the [Second-Brain-Subgrid-Geospatial research vault](https://github.com/GeorgeMadlis/Second-Brain-Subgrid-Geospatial). Open this folder as a separate Obsidian vault if you want to browse task notes and run summaries. Use VS Code or a terminal for Python. See [[tasks/Task-template]] to prepare a task.

The research vault owns the problem formulation, AOI decisions and source evaluation. This repository owns executable tasks and their run instructions. Link each task to a specific source note and record the research commit when running a real task. Keep both checkouts as siblings if working with Codex across them.

## Start here

Requires Python 3.11 or later, with no third-party dependencies for acquisition. Run from the repository root.

```sh
python3 -m subgrid acquire --help
python3 -m subgrid acquire example-aoi /path/to/export.geojson \
  --name export.geojson --reference 'URL to source note or provider export page'
```

Replace the local path and reference with actual values. For a public direct download, pass an HTTPS asset URL as the second argument. For a provider requiring authentication, use the provider's approved export workflow and import the resulting file. Keep viewer links in the task note and use direct asset URLs for acquisition. Use URLs without credentials or signed query parameters for this starter.

The command writes the file and a `manifest.json` under `data/raw/<asset-id>/`, recording the source, reference, UTC acquisition time, byte count and SHA-256. Pass `--sha256` when an expected digest is available. Choose a new asset ID for a different raw input. The command verifies the transfer integrity when a digest is supplied. Product validity, CRS, coverage and acquisition dates are separate checks before analysis.

Keep raw data, processed data and full run outputs under the Git-ignored `data/` and `runs/` directories. Track Python code, task notes and concise shareable run summaries. Obsidian creates local settings when you open the folder.

On your Mac, clone the private GitHub repo once published, or unpack the starter and run `git init -b main`. From that directory, `gh repo create GeorgeMadlis/Subgrid-Geospatial-Python --private --source=. --remote=origin --push` can publish it after you commit the starter and authenticate GitHub CLI as GeorgeMadlis. If you already created the GitHub repo, use its existing remote instead.

## Pärnu corridor CLI

The experimental corridor workflow uses Python 3.11+, `numpy`, `requests`, `rasterio`, `pyproj`, `shapely` and `matplotlib`. Install these in a local virtual environment; GDAL network access must be enabled for remote Sentinel COG windows. See [task note](tasks/Parnu-Corridor.md) for the AOI, provenance, assumptions and limitations. From the repository root:

```sh
python3 -m subgrid.parnu acquire --run runs/parnu-20261126 --candidates 5
python3 -m subgrid.parnu analyse --run runs/parnu-20261126
python3 -m subgrid.parnu evaluate --run runs/parnu-20261126
python3 -m unittest discover -s tests -v
```

Use `--help` on each subcommand for parameters. `acquire` records the bounded Overpass query, scene candidates, provider failures and checksums. Reuse the same run to cache successful raw responses; pin a previously discovered Sentinel item with `--item ITEM_ID`. Set `--date-range` to an RFC 3339 interval. A selection compares the AOI clear fraction of up to `--candidates` scenes sorted by scene cloud cover; the search returns at most 100 scenes, so it is not an exhaustive search. Preserve the run to retain the exact OSM snapshot. The search window is leaf-on; no dated orthophoto has been established to optimise date matching.

To import an independent georeferenced orthophoto, pass `--orthophoto /path/to/image.tif --orthophoto-date YYYY-MM-DD` to `acquire`; omit the date if unknown. Ensure permission and supply real acquisition date, not retrieval date. To evaluate, copy `annotations_template.csv` outside the run, digitise independently, fill `signed_cross_track_m`, source, date and uncertainty, and run `evaluate --run RUN --labels /path/to/labels.csv`. Left is positive looking along the axis from its first vertex; right is negative. Leave missing edges blank. No reference labels means accuracy is pending. Models use the same nearest sampled B08 pixels and SCL support; fitted positions are hypotheses, not measurements of accuracy. Mask classes 4–7 are treated as clear, with class 7 uncertain. Quality flags require inspection. Alignment is based on local line direction at the nearest feature; a crossing can be nearby without being counted as following.

The run contains GeoJSON for the AOI, axis, OSM and predicted points, GeoTIFF band windows, PNG previews, CSV samples and annotation template, and JSON purpose, evaluation and manifest files when their inputs are available. They are intended for a downstream viewer such as Prompt 3; no viewer integration is asserted. Original and proposed AOI alternatives remain distinct. Generated data and outputs remain ignored, and licences and independent source terms must accompany redistribution. A single development corridor cannot establish geographic generalisation.

## Offline Pärnu inspection map

For the recorded run, build the portable map with `python3 -m subgrid.build_map --run runs/parnu-20261126 --output runs/parnu-20261126-map`. Open the resulting `index.html` directly, or run `python3 -m http.server 8000 --bind 127.0.0.1` in that directory. The builder currently accepts the recorded availability only: no run OSM snapshot, orthophoto or independent labels. To add OSM power towers and poles inside the AOI, first run `python3 -m subgrid.osm_power --aoi runs/parnu-20261126/aoi.geojson --out data/raw/osm-power-<area>-<date>`, then pass `--power` with that directory to `build_map`. The data are © OpenStreetMap contributors under ODbL. See the [task run summary](tasks/Parnu-Corridor.md#offline-inspection-map-26-november-2026) for limitations and validation.

To add a Sentinel-1 corridor-contrast layer, acquire calibrated GRD windows, build the composite, then pass `--s1` with the composite directory to `build_map`:

```sh
python3 -m subgrid.sentinel1 acquire --run runs/parnu-20261126 --out data/raw/s1-grd-<area>-<dates> [--date-range START/END]
python3 -m subgrid.sentinel1 composite --dir data/raw/s1-grd-<area>-<dates> --run runs/parnu-20261126 --power data/raw/osm-power-<area>-<date>
```

`acquire` keeps one product per pass covering the AOI and stores ellipsoid gamma0 VV/VH windows in radar geometry, with thermal noise removed, together with the annotation geolocation grid. `composite` geocodes each window onto the run's Sentinel-2 grid by thin-plate spline through height-corrected GCPs. It takes the effective scattering height from ascending/descending agreement, harmonises scene levels, averages over time and applies local contrast normalisation. It scores corridor contrast against OSM power lines and the provisional axis. The scores are diagnostics, not edge accuracy. See the [run summary](tasks/Parnu-Corridor.md#sentinel-1-corridor-contrast-layer-27-november-2026).

## Corridor detection with machine learning

`subgrid.corridor_data` acquires Sentinel-2 L2A (10 bands + SCL), ESA WorldCover 2021 and OSM power and transport layers on one EPSG:3301 10 m grid. It also selects comparable test AOIs along Estonian high-voltage lines. `subgrid.corridor_ml` (v1) and `subgrid.corridor_ml_v2` train a pixel classifier on weak OSM corridor labels, freeze the protocol, and assess it once on a held-out AOI. They need `scikit-learn` and `scipy`, for example in a `.venv` created with `--system-site-packages`. See the [task note](tasks/Corridor-Detection-ML.md) for commands, provenance and results. Labels come from OSM and are not verified corridor boundaries.

`subgrid.linear_v4_data` and `subgrid.linear_v4` (v4) widen the target to linear anthropogenic structures labelled from ETAK and OSM, add Hessian strip features, extract significance-tested lines (a-contrario NFA) from the pixel probabilities and classify segments. `subgrid.linear_v4_unet` is an optional U-Net comparison that needs `torch`. They also need `scikit-image`. Results are development cross-validation against mapped references.
