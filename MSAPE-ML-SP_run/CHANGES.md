# Changes against PIML/

Every Python file is a copy of the file in PIML/ that the paper's runs used. The only edits are the path constants
below, which now read an environment variable (set by config/msape.env) and fall back to the original path, and the
default namelists and help text of msapi.py. No computation is changed.

- `1_download/download_agera5_cds.py`
  - was: `OUT_ROOT = Path('inputs/ag_era5')`
  - now: `OUT_ROOT = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")) / "inputs" / "ag_era5"`
- `1_download/download_agera5_cds.py`
  - was: `TMP_DIR = Path('downloads_cds')`
  - now: `TMP_DIR = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")) / "downloads_cds"`
- `1_download/download_chirps.py`
  - was: `OUT = Path("/Volumes/Output_new/MSAPE-ML-SP/inputs/chirps_2015-2023")`
  - now: `OUT = Path(__import__("os").environ.get("MSAPE_CHIRPS", "/Volumes/Output_new/MSAPE-ML-SP/inputs/chirps_2015-2023"))`
- `1_download/download_cmip6_cds.py`
  - was: `OUT_ROOT = Path('/Volumes/Output_new/MSAPE-ML-SP/inputs/cmip6')`
  - now: `OUT_ROOT = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")) / "inputs" / "cmip6"`
- `1_download/download_cmip6_cds.py`
  - was: `TMP_DIR = Path('/Volumes/Output_new/MSAPE-ML-SP/downloads_cds')`
  - now: `TMP_DIR = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")) / "downloads_cds"`
- `1_download/download_esgf_day.py`
  - was: `OUT_ROOT = Path("/Volumes/Output_new/MSAPE-ML-SP/inputs/cmip6")`
  - now: `OUT_ROOT = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")) / "inputs" / "cmip6"`
- `1_download/download_esgf_day.py`
  - was: `STAGE = Path("/Volumes/Output_new/MSAPE-ML-SP/downloads_esgf")`
  - now: `STAGE = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")) / "downloads_esgf"`
- `1_download/download_merra2.py`
  - was: `ROOT = Path("/Volumes/Output_new/MSAPE-ML-SP")`
  - now: `ROOT = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP"))`
- `1_download/download_orog.py`
  - was: `OUT = Path("/Volumes/Output_new/MSAPE-ML-SP/inputs/orog")`
  - now: `OUT = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")) / "inputs" / "orog"`
- `2_preprocess/check_intermediates.py`
  - was: `DEF_INT = "/Volumes/Output_new/MSAPE-ML-SP/output_msape/intermediate"`
  - now: `DEF_INT = __import__("os").environ.get("MSAPE_INTERMEDIATE", "/Volumes/Output_new/MSAPE-ML-SP/output_msape/intermediate")`
- `2_preprocess/check_intermediates.py`
  - was: `DEF_RAW = "/Volumes/Output_new/MSAPE-ML-SP/inputs/cmip6"`
  - now: `DEF_RAW = __import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP") + "/inputs/cmip6"`
- `3_inputs/build_driver_orog.py`
  - was: `NAT = Path("/Volumes/Output_new/MSAPE-ML-SP/inputs/cmip6")`
  - now: `NAT = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")) / "inputs" / "cmip6"`
- `3_inputs/build_driver_orog.py`
  - was: `ORO = Path("/Volumes/Output_new/MSAPE-ML-SP/inputs/orog")`
  - now: `ORO = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")) / "inputs" / "orog"`
- `3_inputs/build_driver_orog.py`
  - was: `RAW_M2 = Path("/Volumes/Output_new/MSAPE-ML-SP/inputs/merra2_raw/merra2_hourly_1981.nc")`
  - now: `RAW_M2 = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")) / "inputs" / "merra2_raw" / "merra2_hourly_1981.nc"`
- `4_train/fit_raintail_qdm.py`
  - was: `RUNS = Path("/Volumes/Output_new/MSAPE-ML-SP/output_msape/piml_runs")`
  - now: `RUNS = Path(__import__("os").environ.get("MSAPE_RUNS", "/Volumes/Output_new/MSAPE-ML-SP/output_msape/piml_runs"))`
- `4_train/fit_raintail_qdm.py`
  - was: `CACHE = Path.home() / "msape_stage" / "raindist_cache"`
  - now: `CACHE = Path(__import__("os").environ.get("MSAPE_SCRATCH", str(Path.home() / "msape_stage"))) / "raindist_cache"`
- `4_train/fit_raintail_refq.py`
  - was: `RUNS = Path("/Volumes/Output_new/MSAPE-ML-SP/output_msape/piml_runs")`
  - now: `RUNS = Path(__import__("os").environ.get("MSAPE_RUNS", "/Volumes/Output_new/MSAPE-ML-SP/output_msape/piml_runs"))`
- `4_train/fit_raintail_refq.py`
  - was: `CACHE = Path.home() / "msape_stage" / "raindist_cache"`
  - now: `CACHE = Path(__import__("os").environ.get("MSAPE_SCRATCH", str(Path.home() / "msape_stage"))) / "raindist_cache"`
- `4_train/refit_raindist.py`
  - was: `RUNS = Path("/Volumes/Output_new/MSAPE-ML-SP/output_msape/piml_runs")`
  - now: `RUNS = Path(__import__("os").environ.get("MSAPE_RUNS", "/Volumes/Output_new/MSAPE-ML-SP/output_msape/piml_runs"))`
- `4_train/refit_raindist.py`
  - was: `OBS = Path.home() / "msape_stage" / "intermediate" / "obs_pr_regridded.nc"`
  - now: `OBS = Path(__import__("os").environ.get("MSAPE_INTERMEDIATE", str(Path.home() / "msape_stage" / "intermediate"))) / "obs_pr_regridded.nc"`
- `4_train/refit_raindist.py`
  - was: `CACHE = Path.home() / "msape_stage" / "raindist_cache"`
  - now: `CACHE = Path(__import__("os").environ.get("MSAPE_SCRATCH", str(Path.home() / "msape_stage"))) / "raindist_cache"`
- `6_apply/smooth_anchor.py`
  - was: `DS = Path("/Volumes/Output_new/MSAPE-ML-SP/output_msape/piml_runs/downscaled")`
  - now: `DS = Path(__import__("os").environ.get("MSAPE_RUNS", "/Volumes/Output_new/MSAPE-ML-SP/output_msape/piml_runs")) / "downscaled"`
- `msapi.py`
  - was: `ROOT / "2_preprocess" / "namelist_preprocess_piml.yaml"`
  - now: `ROOT / "config" / "generated" / "namelist_preprocess_gcm.yaml"`
- `msapi.py`
  - was: `ROOT / "4_train" / "namelist_piml.yaml"),
    "train"`
  - now: `ROOT / "config" / "generated" / "namelist_model.yaml"),
    "train"`
- `msapi.py`
  - was: `ROOT / "4_train" / "train_piml.py",
                   ROOT / "4_train" / "namelist_piml.yaml"`
  - now: `ROOT / "4_train" / "train_piml.py",
                   ROOT / "config" / "generated" / "namelist_model.yaml"`
- `msapi.py`
  - was: `ROOT / "4_train" / "sweep.py",
                   ROOT / "4_train" / "namelist_piml.yaml"),`
  - now: ``
- `msapi.py`
  - was: `"sweep":      (`
  - now: ``
- `msapi.py`
  - was: `ROOT / "5_evaluate" / "evaluate_piml.py",
                   ROOT / "4_train" / "namelist_piml.yaml"`
  - now: `ROOT / "5_evaluate" / "evaluate_piml.py",
                   ROOT / "config" / "generated" / "namelist_model.yaml"`
- `msapi.py`: help text rewritten for this package; the `sweep` command (development ablations) removed.
