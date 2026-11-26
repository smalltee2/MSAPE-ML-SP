# MSAPE-ML-SP: run-only package

MSAPE-ML-SP downscales daily temperature (mean, maximum, minimum) and rainfall from CMIP6 global climate models (GCMs)
to 0.1° over Mainland Southeast Asia. Physical operators compute the fine-scale fields from parameters set by a neural
network (the physics core), trained on the MERRA-2 reanalysis against AgERA5 (temperature) and CHIRPS (rain).

This folder holds only what is needed to run the model, from the data download to the downscaled projections, with
the settings of the paper's physics-core runs. It leaves out the development versions, diagnostics, benchmarks
(QDM, the CNN reference) and the paper build, which stay in `../PIML`. Every Python file is a copy of the file the
paper's runs used; the only edits are the data paths, which are read from `config/msape.env` (see `CHANGES.md`, and
`PROVENANCE.tsv` for the checksum of every file and its source).

## Layout

    config/msape.env      the one file to edit: data folders, Python environments, GCMs, scenarios, seeds, threads
    config/templates/     namelists; run/render_namelists.py fills them into config/generated/
    run/                  the stage scripts, run in order (run_all.sh runs them all)
    1_download/ … 6_apply/ the code of each stage; piml/ the library; tests/ unit and identifiability tests
    msapi.py, msape       entry point used by the stage scripts (train, evaluate, test)

## Environments

Two Python environments are used, because the TensorFlow build needs a newer NumPy than the regridding stack:
`PY_ML` (TensorFlow; training, evaluation, application) and `PY_PREP` (downloads, regridding, terrain inputs). The
packages are listed in `requirements.txt`. The paper used conda environments `piml` and `bc-np126`;
`build_tools/export_envs.sh` writes their exact versions.

Accounts: MERRA-2 needs an Earthdata login in `~/.netrc` (chmod 600); AgERA5 needs a Copernicus CDS key in
`~/.cdsapirc`; the GCM fields come from ESGF without a login.

Terrain: download the ETOPO 2022 15-arc-second surface elevation (the version cited in the paper) from NOAA NCEI
(https://www.ncei.noaa.gov/products/etopo-global-relief-model), cut it to a box that covers the model domain
(4.5–25° N, 92–110° E, set in the namelists) with a margin, and save it as `MSAPE_DEM` with the variable `elevation`.
Stage 3 warns if the DEM leaves more than 10 % of the grid uncovered.

## Running

1. Edit `config/msape.env` (data folders, the two Pythons, GCMs and scenarios).
2. `bash run/00_check.sh` — checks both environments and runs the tests (a few minutes).
3. Run the stages, or all of them with `bash run/run_all.sh`:

| Script | Stage | What it does |
|---|---|---|
| `run/01_download.sh` | 1 | MERRA-2 (hourly, built to daily at GCM scale), the GCMs' eight daily fields (ESGF), AgERA5, CHIRPS 1981–2014, surface heights of the drivers |
| `run/02_preprocess.sh` | 2 | regrid MERRA-2, the GCMs and the targets to 0.1°, audit every file |
| `run/03_inputs.sh` | 3 | terrain, terrain-forced vertical velocity, Kuo convective source, coarse-cell anomalies, driver surface heights |
| `run/04_train.sh` | 4 | train the physics core (one run per seed), score 2010–2014, fit the rain correction of each run |
| `run/05_apply.sh [gcm …]` | 5 | per GCM: input check, apply with stochastic rain, mean adjustment, quantile adjustment of the rain, validation 1981–2014, projected change against 1995–2014 |

Every stage records how its outputs were made and skips work already done, so after a stop the same command resumes.
Each step writes its log to `logs/`. With the paper's data folder, the stages find the existing runs and outputs and
skip them.

## Outputs

Under `MSAPE_RUNS`:

- `merra2_physics_strict_resid2_bg_v7i[_s<n>]/` — trained runs (weights, `run_stamp.json` with every setting).
- `merra2_physics_strict_resid2_bg_v7i_rd7[_s<n>]/` — the same runs with the corrected rain (the runs to apply).
- `downscaled/<gcm>_<scenario>_anchored_smooth/<run>/msape_<gcm>_<scenario>_<run>_<year>.nc` — the product: daily
  Tmean, Tmax, Tmin, deterministic rain `pr` and stochastic rain `pr_stoch`, mean-adjusted.
- `downscaled/<gcm>_<scenario>_anchored_smooth_qdm<store>/<run>/` — the corrected stochastic rain (`pr_stoch`) for each
  analysis window; validation and analysis read the rain through these stores.
- `downscaled/validate_<gcm>_historical[_anchored_smooth]_1981-2014_rd8/` — scores against AgERA5 and CHIRPS.
- `downscaled/projections_<gcm>_anchored_smooth_rd8/` — projected change by window (`summary.csv`, `timeseries.csv`).

Disk: about 62 GB per GCM for the mean-adjusted product of six runs (historical + SSP5-8.5), plus the unadjusted fields.
Time on one desktop CPU (as measured for the paper): about 12.5 h per training run and 15.4 h to apply, adjust, correct, validate
and analyse six runs of one GCM.

## Other GCMs or scenarios

Add the GCM to `GCMS` as `<source_id>:<variant>` and to the `GCM` table of `1_download/download_orog.py` (its surface
height). The input check of stage 5 stops if a GCM's fields differ from the training distribution by more than three
standard deviations, which usually means a unit or sign error. `SCENARIOS="ssp245 ssp585"` runs both scenarios.

## Reference

Amnuaylojaroen, T., Ptak, M., Limsakul, A. Physics-based downscaling with machine-learned parameters for daily temperature and
rainfall projections over Mainland Southeast Asia. Environmental Modelling & Software (submitted).
Contact: teerachai.am@up.ac.th

## Licence

MIT (see `LICENSE`).
