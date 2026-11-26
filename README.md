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
