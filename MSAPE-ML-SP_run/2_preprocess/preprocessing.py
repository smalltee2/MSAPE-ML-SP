"""
MSAPI-ML-SP Preprocessing Module
================================
Equivalent to WRF Preprocessing System (WPS)

This module handles all data preparation steps:
1. Load GCM spatial grids
2. Load observation grids (CHIRPS, ERA5)
3. Regrid to common resolution
4. Compute 3D spatial physics features
5. Save preprocessed data to intermediate files

Usage:
    python -m src.preprocessing --config config/namelist_preprocess.yaml

Output:
    intermediate/preprocessed_data.nc
    intermediate/physics_features.nc
    intermediate/metadata.json

Author: MSAPI-ML-SP Development Team
"""

import os
# HDF5's POSIX file locking is broken on exFAT/NTFS/network volumes and
# is the root cause of sporadic "NetCDF: HDF error" / "Permission denied"
# failures when parallel workers write to an external drive. Must be set
# BEFORE the HDF5 library initializes (i.e. before xarray/netCDF4 import).
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')

import numpy as np
import pandas as pd
import xarray as xr
import yaml
import json
import logging
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any
import gc
import warnings
from scipy.ndimage import uniform_filter

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('MSAPI-ML-SP.Preprocessing')


def _raise_fd_limit(target: int = 4096) -> None:
    """
    Raise the soft open-file-descriptor limit (macOS defaults to 256,
    which this pipeline can exhaust: many yearly NetCDFs + xarray's file
    cache). FD exhaustion surfaces as the cryptic "NetCDF: HDF error".
    """
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        new_soft = min(target, hard if hard > 0 else target)
        if soft < new_soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft, hard))
            logger.info(f"Raised open-file limit: {soft} -> {new_soft}")
    except Exception as e:
        logger.debug(f"Could not raise fd limit: {e}")


def _write_netcdf_with_retry(ds: xr.Dataset, path, retries: int = 2) -> None:
    """
    Write a Dataset robustly.

    Direct writes to external volumes fail sporadically under parallel
    load ("NetCDF: HDF error", "[Errno 13] Permission denied"): HDF5's
    locking does not work reliably on exFAT/NTFS/network filesystems, and
    several loky workers writing at once trip over each other. Retrying
    in place then hits the same wall, so after the in-place retries the
    file is written to LOCAL temporary storage - where HDF5 locking works
    - and moved to the destination in a single copy, which is safe on any
    filesystem.
    """
    # Compress everything written through here. The GCM-derived fields are
    # bilinear upsamples of ~11x9 source grids, so they are extremely
    # smooth and compress 5-20x; without this the 20 historical physics
    # files alone are ~700 GB and fill the destination drive.
    enc = {v: {'zlib': True, 'complevel': 1, 'dtype': 'float32'}
           for v in ds.data_vars
           if np.issubdtype(ds[v].dtype, np.floating)}
    last_err = None
    for attempt in range(retries + 1):
        try:
            ds.to_netcdf(path, mode='w', encoding=enc)
            return
        except Exception as e:
            last_err = e
            logger.warning(f"NetCDF write failed ({e}); freeing file "
                           f"handles and retrying ({attempt + 1}/{retries})")
            Path(path).unlink(missing_ok=True)
            try:
                # Flush xarray's file-handle cache (closes cached handles)
                from xarray.backends.file_manager import FILE_CACHE
                FILE_CACHE.clear()
            except Exception:
                pass
            gc.collect()

    # Fallback: local write + move
    import tempfile, shutil
    try:
        with tempfile.NamedTemporaryFile(
                suffix='.nc', delete=False) as tf:
            local_tmp = tf.name
        ds.to_netcdf(local_tmp, mode='w', encoding=enc)
        shutil.move(local_tmp, str(path))
        logger.info(f"Recovered via local-write-then-move: {Path(path).name}")
        return
    except Exception as e2:
        Path(local_tmp).unlink(missing_ok=True)
        raise RuntimeError(
            f"NetCDF write failed both directly ({last_err}) and via "
            f"local temp ({e2}). If the destination volume is full or "
            f"read-only this is unrecoverable; check `df -h` and mount "
            f"permissions.") from e2


def _normalize_time_config(config) -> None:
    """
    Reconcile day-precision dates with the year fields: if start_date /
    end_date are set, derive start_year / end_year from them (the yearly
    chunk loops still iterate whole years; _apply_time_filter then clips
    each chunk exactly).
    """
    try:
        if getattr(config, 'start_date', ''):
            config.start_year = pd.to_datetime(config.start_date).year
        if getattr(config, 'end_date', ''):
            config.end_year = pd.to_datetime(config.end_date).year
        # Validate future-scenario bounds (parse only; years derived where used)
        for attr in ('future_start_date', 'future_end_date'):
            if getattr(config, attr, ''):
                pd.to_datetime(getattr(config, attr))
        months = getattr(config, 'months', None) or []
        bad = [m for m in months if not 1 <= int(m) <= 12]
        if bad:
            raise ValueError(f"months must be 1-12, got {bad}")
        config.months = [int(m) for m in months]
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Invalid time settings "
                         f"(start_date/end_date/months): {e}")


def _apply_time_filter(da: xr.DataArray, config,
                       period: str = 'historical') -> Optional[xr.DataArray]:
    """
    Clip a (time, lat, lon) chunk to the configured period at day precision
    and, if requested, to the configured calendar months.
    period='historical' uses start_date/end_date (obs + historical GCM);
    period='future' uses future_start_date/future_end_date (ssp scenarios).
    Returns None if nothing remains.
    """
    if da is None or 'time' not in da.dims:
        return da
    if period == 'future':
        start = getattr(config, 'future_start_date', '') or None
        end = getattr(config, 'future_end_date', '') or None
    else:
        start = getattr(config, 'start_date', '') or None
        end = getattr(config, 'end_date', '') or None
    if start or end:
        da = da.sel(time=slice(start, end))
    months = getattr(config, 'months', None) or []
    if months and da.sizes.get('time', 0) > 0:
        da = da.sel(time=da['time.month'].isin(months))
    if da.sizes.get('time', 0) == 0:
        return None
    return da


def _combine_yearly_files(file_list, out_path):
    """Combine yearly temp NetCDF files into one — only 1 year in memory at a time.

    The output file is created from scratch with netCDF4 (time unlimited,
    explicit float32 chunked variables) and filled year by year. Building
    the file ourselves — rather than appending to an xarray-written
    template — avoids HDF5 layout/flush errors ("NetCDF: HDF error") seen
    when mixing writers on large multi-variable files, and keeps memory
    constant regardless of how many years are combined.

    Robustness: a variable missing from one yearly file is filled with NaN
    for that year (with a warning) instead of aborting; non-standard GCM
    calendars (cftime) are handled.
    """
    import shutil

    if not file_list:
        return
    if len(file_list) == 1:
        shutil.copy2(file_list[0], out_path)
        return

    try:
        import netCDF4 as nc4
    except ImportError:
        # Fallback (loads all into memory — only if netCDF4 missing)
        logger.warning("netCDF4 not available, falling back to in-memory concat")
        datasets = [xr.open_dataset(f) for f in file_list]
        combined = xr.concat(datasets, dim='time').sortby('time')
        combined.to_netcdf(out_path, mode='w')
        for ds in datasets:
            ds.close()
        del datasets, combined; gc.collect()
        return

    time_units = 'days since 1900-01-01 00:00:00'

    def _encode_times(values, calendar='standard'):
        """Encode a time coordinate as floats, handling cftime calendars."""
        try:
            py_dates = pd.DatetimeIndex(values).to_pydatetime()
            return nc4.date2num(py_dates, time_units, calendar), calendar
        except Exception:
            # cftime objects (noleap / 360_day / ...)
            cal = getattr(values[0], 'calendar', calendar)
            return nc4.date2num(list(values), time_units, cal), cal

    # ── Create the output from the first file's schema ──
    Path(out_path).unlink(missing_ok=True)
    ds0 = xr.open_dataset(file_list[0])
    var_schema = {}   # name -> (dims, attrs)
    static_vars = []  # vars without a time dimension (written once)
    with nc4.Dataset(out_path, 'w', format='NETCDF4') as out:
        # Dimensions: time unlimited; all others fixed
        out.createDimension('time', None)
        for dim, size in ds0.sizes.items():
            if dim != 'time':
                out.createDimension(dim, size)

        # Time coordinate
        tvar = out.createVariable('time', 'f8', ('time',))
        tvar.units = time_units
        enc, cal = _encode_times(ds0['time'].values)
        tvar.calendar = cal

        # Other coordinates (lat, lon, ...)
        for cname in ds0.coords:
            if cname == 'time' or cname not in ds0.dims:
                continue
            cvals = ds0[cname].values
            cvar = out.createVariable(cname, cvals.dtype, (cname,))
            cvar[:] = cvals
            for k, v in ds0[cname].attrs.items():
                try:
                    cvar.setncattr(k, v)
                except Exception:
                    pass

        # Data variables: float32, chunked along time for cheap growth
        for vname, da in ds0.data_vars.items():
            dims = tuple(da.dims)
            if 'time' in dims:
                chunks = tuple(min(31, ds0.sizes[d]) if d == 'time'
                               else ds0.sizes[d] for d in dims)
                v = out.createVariable(vname, 'f4', dims, zlib=True,
                                       complevel=1, chunksizes=chunks,
                                       fill_value=np.float32(np.nan))
            else:
                v = out.createVariable(vname, 'f4', dims, zlib=True,
                                       complevel=1)
                static_vars.append(vname)
                v[:] = da.values.astype('f4')  # static: write once
            for k, av in da.attrs.items():
                try:
                    v.setncattr(k, av)
                except Exception:
                    pass
            var_schema[vname] = dims
    ds0.close(); del ds0; gc.collect()

    # ── Fill year by year (constant memory) ──
    t_start = 0
    for fpath in file_list:
        ds = xr.open_dataset(fpath)
        t_count = ds.sizes['time']
        with nc4.Dataset(out_path, 'a') as out:
            enc, _ = _encode_times(ds['time'].values,
                                   getattr(out.variables['time'],
                                           'calendar', 'standard'))
            out.variables['time'][t_start:t_start + t_count] = enc

            for vname, dims in var_schema.items():
                if 'time' not in dims:
                    continue  # static, already written
                if vname in ds.variables:
                    out.variables[vname][t_start:t_start + t_count] = \
                        ds[vname].values.astype('f4')
                else:
                    shape = out.variables[vname].shape
                    out.variables[vname][t_start:t_start + t_count] = \
                        np.full((t_count,) + tuple(shape[1:]), np.nan, 'f4')
                    logger.warning(
                        f"  '{vname}' missing in {Path(fpath).name} - "
                        f"filled with NaN for that year")
        t_start += t_count
        ds.close(); del ds; gc.collect()


# =============================================================================
# Configuration Dataclass
# =============================================================================

@dataclass
class PreprocessConfig:
    """Configuration for preprocessing (like WPS namelist)."""

    # Domain settings
    lat_min: float = 4.0
    lat_max: float = 22.0
    lon_min: float = 94.0
    lon_max: float = 107.0
    domain_name: str = "Thailand"

    # Target resolution
    target_resolution: float = 0.1     # degrees
    # WRF-style alternative: specify in km (dx); overrides target_resolution
    # when set (converted at ~111 km/degree)
    target_resolution_km: float = 0.0

    # Time period
    start_year: int = 1999
    end_year: int = 2014
    # Optional day-precision period bounds (ISO dates, e.g. "1999-06-15").
    # When set, they override start_year/end_year and the data is clipped
    # exactly to [start_date, end_date].
    start_date: str = ""
    end_date: str = ""
    # Optional day-precision bounds for the FUTURE scenarios (ssp*).
    # start_date/end_date above apply to observations + historical only.
    # When set, future-scenario files are clipped to this window;
    # when empty, the full scenario time axis (e.g. 2015-2100) is kept.
    future_start_date: str = ""
    future_end_date: str = ""
    # Optional seasonal subset: keep only these calendar months (1-12),
    # e.g. [5, 6, 7, 8, 9, 10] for the SW-monsoon season. Empty = all.
    months: List[int] = field(default_factory=list)

    # GCM settings
    gcm_base_dir: str = ""
    gcm_models: List[str] = field(default_factory=lambda: ['ec-earth3-cc'])
    variables: List[str] = field(default_factory=lambda: ['tas', 'tasmax', 'tasmin', 'pr'])
    historical_scenario: str = "historical"
    future_scenarios: List[str] = field(default_factory=lambda: ['ssp245', 'ssp585'])
    # Variables that exist only on the GCM side (no observational
    # counterpart): regridded for use as predictors, never as targets. The
    # observation step skips them instead of failing 34 years x N workers
    # deep looking for an AgERA5 folder that does not exist.
    gcm_only_variables: List[str] = field(default_factory=list)

    # Observation settings
    chirps_dir: str = ""
    era5_dir: str = ""
    obs_source_precip: str = "chirps"
    obs_source_temp: str = "era5"
    era5_variables: Dict[str, str] = field(default_factory=lambda: {
        'tas': 'tmean', 'tasmax': 'tmax', 'tasmin': 'tmin', 'pr': 'prep'
    })

    # Physics settings
    physics_config_file: str = "config/config_physics_spatial.yaml"
    compute_physics: bool = True
    # GCM-side physics files (gcm_<model>_<var>_<scen>_physics.nc) are what
    # the model run consumes when physics_source='gcm' (the default), and
    # they are the ONLY way future scenarios can be predicted: observation-
    # derived features do not exist after the observed period.
    #
    # They are expensive - hours and tens-to-hundreds of GB for full-range
    # future scenarios - but turning them off restricts the run to a
    # perfect-predictor historical experiment (physics_source='obs'), which
    # the model run will then enforce explicitly.
    compute_gcm_physics: bool = True

    # Which GCMs to compute physics for (None/empty = all). The model run
    # uses a single member's engineered features to represent the ensemble
    # (averaging members would smooth the very gradients the features
    # capture), so computing physics for every member multiplies the disk
    # cost by the ensemble size for nothing. One member is sufficient.
    gcm_physics_models: Optional[List[str]] = None

    # Reuse outputs already present in output_dir instead of recomputing
    # them. Intended for incremental runs - e.g. adding GCM-side physics to
    # an intermediate directory whose observation and regridding products
    # are already complete and unchanged.
    skip_existing: bool = False
    # Advanced physics / multi-scale (uses src.spatial_physics + src.spatial_multiscale)
    enable_multiscale: bool = True        # Multi-scale decomposition
    # "gaussian" (pyramid only), "wavelet", "eof", or "both" (all methods)
    multiscale_method: str = "gaussian"
    wavelet_type: str = "db4"
    wavelet_levels: int = 2
    n_eof_modes: int = 5
    enable_advanced_physics: bool = True  # Moran's I; lapse-rate/orographic if DEM given
    dem_path: str = ""                    # NetCDF DEM for lapse-rate/orographic (optional)
    dem_variable: str = ""                # elevation var name in the DEM file (auto if blank)
    enable_gradients: bool = True
    enable_neighborhood: bool = True
    enable_topography: bool = True
    enable_correlation: bool = True
    neighborhood_kernel: int = 5

    # Output settings
    output_dir: str = "intermediate"
    save_format: str = "netcdf"  # "netcdf" or "zarr"
    compression: bool = True

    # Parallel processing: obs years and GCM model/var/scenario tasks are
    # independent and run across CPU cores (joblib/loky). 1 = serial.
    # Each worker holds ~1 year of one variable in memory (~1-2 GB peak
    # with physics), so 4-6 is a good setting for a 24 GB machine.
    n_workers: int = 1

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'PreprocessConfig':
        """Load configuration from YAML file."""
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)

        # Flatten nested structure if needed
        flat_config = {}
        for section, values in config_dict.items():
            if isinstance(values, dict):
                flat_config.update(values)
            else:
                flat_config[section] = values

        # Filter to only valid fields
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_config = {k: v for k, v in flat_config.items() if k in valid_fields}

        config = cls(**filtered_config)
        _normalize_time_config(config)
        # WRF-style dx in km wins over degrees when provided
        if getattr(config, 'target_resolution_km', 0):
            config.target_resolution = round(
                float(config.target_resolution_km) / 111.0, 6)
            logger.info(
                f"target_resolution_km={config.target_resolution_km} km "
                f"-> {config.target_resolution} deg")
        return config

    def to_yaml(self, yaml_path: str):
        """Save configuration to YAML file."""
        with open(yaml_path, 'w') as f:
            yaml.dump(asdict(self), f, default_flow_style=False)


# =============================================================================
# Data Loading Functions
# =============================================================================

def load_chirps_data(chirps_dir: str, lat_min: float, lat_max: float,
                     lon_min: float, lon_max: float,
                     start_year: int = None, end_year: int = None) -> xr.DataArray:
    """
    Load CHIRPS precipitation data for a spatial domain.

    Args:
        chirps_dir: Directory containing CHIRPS NetCDF files
        lat_min, lat_max, lon_min, lon_max: Bounding box
        start_year, end_year: Optional year range filter

    Returns:
        xarray DataArray with precipitation data (time, lat, lon)
    """
    chirps_path = Path(chirps_dir)

    if not chirps_path.exists():
        logger.error(f"CHIRPS directory does not exist: {chirps_dir}")
        return None

    nc_files = sorted(f for f in chirps_path.glob("*.nc") if not f.name.startswith('._'))
    logger.info(f"Found {len(nc_files)} total CHIRPS files in {chirps_dir}")

    if not nc_files:
        logger.error(f"No CHIRPS .nc files found in {chirps_dir}")
        return None

    # Filter by year if specified
    if start_year or end_year:
        filtered_files = []
        for f in nc_files:
            try:
                parts = f.stem.split('.')
                year = None
                for part in parts:
                    if part.isdigit() and len(part) == 4:
                        year = int(part)
                        break
                if year:
                    if start_year and year < start_year:
                        continue
                    if end_year and year > end_year:
                        continue
                filtered_files.append(f)
            except:
                filtered_files.append(f)
        nc_files = filtered_files

    if not nc_files:
        logger.error(f"No CHIRPS files match year filter ({start_year}-{end_year})")
        return None

    logger.info(f"Loading {len(nc_files)} CHIRPS files...")

    try:
        yearly_datasets = []

        for i, f in enumerate(nc_files):
            logger.info(f"  Loading file {i+1}/{len(nc_files)}: {f.name}...")

            try:
                ds = xr.open_dataset(f, engine='netcdf4')

                lat_coord = 'latitude' if 'latitude' in ds.coords else 'lat'
                lon_coord = 'longitude' if 'longitude' in ds.coords else 'lon'

                ds_subset = ds.sel(
                    **{lat_coord: slice(lat_min, lat_max),
                       lon_coord: slice(lon_min, lon_max)}
                )

                ds_loaded = ds_subset.load()
                ds.close()
                yearly_datasets.append(ds_loaded)
                gc.collect()

            except Exception as e:
                logger.warning(f"  Failed to load {f.name}: {e}")
                continue

        if not yearly_datasets:
            logger.error("No CHIRPS data could be loaded")
            return None

        logger.info(f"Combining {len(yearly_datasets)} CHIRPS datasets...")
        combined = xr.concat(yearly_datasets, dim='time')
        combined = combined.sortby('time')

        precip_var = 'precip' if 'precip' in combined else list(combined.data_vars)[0]
        precip_data = combined[precip_var]

        logger.info(f"Loaded CHIRPS: {precip_data.shape}")
        return precip_data

    except Exception as e:
        logger.error(f"Error loading CHIRPS: {e}")
        import traceback
        traceback.print_exc()
        return None


def load_era5_data(era5_dir: str, variable_subdir: str,
                   lat_min: float, lat_max: float,
                   lon_min: float, lon_max: float,
                   start_year: int = None, end_year: int = None) -> xr.DataArray:
    """
    Load ERA5/AgERA5 data for a spatial domain.

    Args:
        era5_dir: Base ERA5 directory
        variable_subdir: Subdirectory for variable (e.g., 'tmean', 'tmax', 'tmin')
        lat_min, lat_max, lon_min, lon_max: Bounding box
        start_year, end_year: Optional year range filter

    Returns:
        xarray DataArray with variable data (time, lat, lon)
    """
    import re

    era5_path = Path(era5_dir) / variable_subdir
    nc_files = sorted(f for f in era5_path.glob("*.nc") if not f.name.startswith('._'))

    if not nc_files:
        logger.error(f"No ERA5 files found in {era5_path}")
        return None

    # Group files by year
    files_by_year = {}
    for f in nc_files:
        try:
            match = re.search(r'(\d{8})', f.stem)
            if match:
                year = int(match.group(1)[:4])
                if start_year and year < start_year:
                    continue
                if end_year and year > end_year:
                    continue
                if year not in files_by_year:
                    files_by_year[year] = []
                files_by_year[year].append(f)
        except:
            if 'unknown' not in files_by_year:
                files_by_year['unknown'] = []
            files_by_year['unknown'].append(f)

    if not files_by_year:
        logger.error(f"No ERA5 files match year filter in {era5_path}")
        return None

    total_files = sum(len(files) for files in files_by_year.values())
    logger.info(f"Loading {total_files} ERA5 {variable_subdir} files from {len(files_by_year)} years...")

    try:
        yearly_datasets = []

        for year in sorted(files_by_year.keys()):
            year_files = files_by_year[year]
            logger.info(f"  Loading year {year}: {len(year_files)} files...")

            try:
                file_datasets = []
                for f in year_files:
                    ds = xr.open_dataset(f, engine='netcdf4')

                    lat_coord = 'lat' if 'lat' in ds.coords else 'latitude'
                    lon_coord = 'lon' if 'lon' in ds.coords else 'longitude'

                    if ds[lat_coord].values[0] > ds[lat_coord].values[-1]:
                        ds_subset = ds.sel(
                            **{lat_coord: slice(lat_max, lat_min),
                               lon_coord: slice(lon_min, lon_max)}
                        )
                    else:
                        ds_subset = ds.sel(
                            **{lat_coord: slice(lat_min, lat_max),
                               lon_coord: slice(lon_min, lon_max)}
                        )

                    file_datasets.append(ds_subset)
                    ds.close()

                if file_datasets:
                    year_loaded = xr.concat(file_datasets, dim='time')
                    yearly_datasets.append(year_loaded)

                gc.collect()

            except Exception as e:
                logger.warning(f"  Failed to load year {year}: {e}")
                continue

        if not yearly_datasets:
            logger.error("No ERA5 data could be loaded")
            return None

        logger.info(f"Combining {len(yearly_datasets)} yearly datasets...")
        ds = xr.concat(yearly_datasets, dim='time')
        ds = ds.sortby('time')

        data_vars = list(ds.data_vars)
        if data_vars:
            data = ds[data_vars[0]]
            logger.info(f"Loaded ERA5 {variable_subdir}: {data.shape}")
            return data

        return None

    except Exception as e:
        logger.error(f"Error loading ERA5 {variable_subdir}: {e}")
        import traceback
        traceback.print_exc()
        return None


def load_gcm_spatial(gcm_dir: str, model: str, variable: str, scenario: str,
                     lat_min: float, lat_max: float,
                     lon_min: float, lon_max: float) -> xr.DataArray:
    """
    Load GCM data for a spatial domain.

    Supports multiple directory structures:
    - gcm_dir/model/variable/*scenario*.nc
    - gcm_dir/model-prefixed/variable/*scenario*.nc

    Args:
        gcm_dir: Base GCM directory
        model: Model name (e.g., 'miroc6', 'ec-earth3-cc')
        variable: Variable name (e.g., 'tas', 'pr')
        scenario: Scenario (e.g., 'historical', 'ssp245')
        lat_min, lat_max, lon_min, lon_max: Bounding box

    Returns:
        xarray DataArray with GCM data (time, lat, lon)
    """
    nc_files = []
    base_path = Path(gcm_dir)

    # Try multiple path patterns
    path_patterns = [
        base_path / model / variable,
        base_path / model.lower() / variable,
        base_path / model / variable.upper(),
        base_path / variable,
    ]

    for gcm_path in path_patterns:
        if gcm_path.exists():
            nc_files = [f for f in gcm_path.glob(f"*{scenario}*.nc") if not f.name.startswith('._')]
            if not nc_files:
                nc_files = [f for f in gcm_path.glob(f"*{scenario.lower()}*.nc") if not f.name.startswith('._')]
            if not nc_files:
                nc_files = [f for f in gcm_path.glob(f"*{scenario.upper()}*.nc") if not f.name.startswith('._')]
            if nc_files:
                logger.info(f"Found GCM files in: {gcm_path}")
                break

    if not nc_files:
        logger.warning(f"No GCM files found for {model}/{variable}/{scenario}")
        return None

    logger.info(f"Loading GCM {model}/{variable}/{scenario} ({len(nc_files)} files)...")

    try:
        # Use simple open_dataset if single file, otherwise open_mfdataset
        # IMPORTANT: This lazy loading is key for memory optimization
        if len(nc_files) == 1:
            ds = xr.open_dataset(nc_files[0])
        else:
            ds = xr.open_mfdataset(nc_files, combine='by_coords')

        lat_coord = 'lat' if 'lat' in ds.coords else 'latitude'
        lon_coord = 'lon' if 'lon' in ds.coords else 'longitude'

        lat_values = ds[lat_coord].values
        lon_values = ds[lon_coord].values

        # Subset with a HALO of whole source cells around the target box.
        #
        # Cropping the source to exactly [lat_min, lat_max] leaves the
        # outermost source cell CENTRES inside the box, so the bilinear
        # interpolation in regrid_to_target has nothing to interpolate from
        # between the box edge and the first surviving centre and returns
        # NaN there. The width of that dead band is one source cell, so it
        # differs per model: ACCESS-CM2 at 1.25 deg lost 1.2 deg (12 rows of
        # the 0.1 deg target grid) and MPI-ESM1-2-LR at 1.865 deg lost more.
        # Measured effect before this fix: every gcm_*_regridded.nc was
        # missing 2,636-9,236 of 37,286 cells (up to 24.8%), which silently
        # thinned the BMA ensemble towards the domain edges.
        #
        # Two cells of halo is enough for bilinear and harmless otherwise -
        # the halo is consumed by the interpolation and never reaches the
        # output grid. .sel with a slice clamps at the source extent, so a
        # source that genuinely stops short is handled without error.
        def _halo(values, default=2.0):
            v = np.asarray(values, dtype=float)
            if v.size < 2:
                return default
            return float(2.0 * np.abs(np.diff(v)).max())

        pad_lat = _halo(lat_values)
        pad_lon = _halo(lon_values)

        if lat_values[0] > lat_values[-1]:
            lat_slice = slice(lat_max + pad_lat, lat_min - pad_lat)
        else:
            lat_slice = slice(lat_min - pad_lat, lat_max + pad_lat)

        ds_subset = ds.sel(
            **{lat_coord: lat_slice,
               lon_coord: slice(lon_min - pad_lon, lon_max + pad_lon)}
        )

        if variable in ds_subset:
            data = ds_subset[variable]
        else:
            # 'uas_mon' is stored as 'uas' inside the file (the _mon suffix
            # is this pipeline's name for the monthly table, not CMIP's).
            # Fall back to the stem, then to the first variable that is
            # actually a (time, lat, lon) field - NOT data_vars[0], which in
            # CMIP6 files is frequently time_bnds or lat_bnds.
            stem = variable.split('_')[0]
            if stem in ds_subset:
                data = ds_subset[stem]
            else:
                need = {'time', lat_coord, lon_coord}
                cands = [v for v in ds_subset.data_vars
                         if need <= set(ds_subset[v].dims)]
                if not cands:
                    raise ValueError(
                        f"{model}/{variable}/{scenario}: no (time, lat, lon) "
                        f"variable in file; data_vars = "
                        f"{list(ds_subset.data_vars)}")
                data = ds_subset[cands[0]]
                logger.info(f"  {model}/{variable}/{scenario}: using file "
                            f"variable '{cands[0]}'")

        # ---- Unit harmonization (obs are mm/day and Kelvin) ----
        units = str(data.attrs.get('units', '')).replace(' ', '').lower()
        if variable == 'pr':
            # CMIP6 pr is kg m-2 s-1; CHIRPS is mm/day. Without this the
            # GCM "rainfall" is ~1e-5 and the multiplicative delta blows up.
            if 'kg' in units or 's-1' in units or 's**-1' in units:
                attrs = data.attrs
                data = data * 86400.0
                data.attrs = {**attrs, 'units': 'mm/day',
                              'unit_conversion': 'kg m-2 s-1 -> mm/day (x86400)'}
                logger.info(f"  Units: converted {model}/pr/{scenario} "
                            f"kg m-2 s-1 -> mm/day (x86400)")
            elif not units:
                logger.warning(f"  Units: {model}/pr/{scenario} has no units "
                               f"attribute - verify it is mm/day, not "
                               f"kg m-2 s-1")
        elif variable in ('tas', 'tasmax', 'tasmin'):
            if units in ('degc', 'c', 'celsius', 'degreescelsius'):
                attrs = data.attrs
                data = data + 273.15
                data.attrs = {**attrs, 'units': 'K',
                              'unit_conversion': 'degC -> K (+273.15)'}
                logger.info(f"  Units: converted {model}/{variable}/"
                            f"{scenario} degC -> K")

        logger.info(f"Loaded GCM {model}/{variable}/{scenario}: {data.shape}")
        return data

    except Exception as e:
        logger.error(f"Error loading GCM {model}/{variable}/{scenario}: {e}")
        import traceback
        traceback.print_exc()
        return None


def regrid_to_target(data: xr.DataArray, target_resolution: float,
                     lat_min: float, lat_max: float,
                     lon_min: float, lon_max: float,
                     method: str = 'bilinear') -> xr.DataArray:
    """
    Regrid data to target resolution.

    Args:
        data: Input xarray DataArray
        target_resolution: Target resolution in degrees
        lat_min, lat_max, lon_min, lon_max: Target domain
        method: Interpolation method ('bilinear', 'nearest', 'conservative')

    Returns:
        Regridded xarray DataArray
    """
    target_lats = np.arange(lat_min, lat_max + target_resolution, target_resolution)
    target_lons = np.arange(lon_min, lon_max + target_resolution, target_resolution)

    lat_coord = [c for c in data.dims if 'lat' in c.lower()][0]
    lon_coord = [c for c in data.dims if 'lon' in c.lower()][0]

    try:
        regridded = data.interp(
            **{lat_coord: target_lats, lon_coord: target_lons},
            method='linear' if method == 'bilinear' else method
        )

        logger.info(f"Regridded from {data.shape} to {regridded.shape}")
        return regridded

    except Exception as e:
        logger.error(f"Error regridding: {e}")
        return data


# =============================================================================
# Physics Feature Computation
# =============================================================================

# Module-level caches (keyed by path) so parallel workers reuse loaded
# resources across tasks and pickled configs stay small.
_SP_CFG_CACHE = {}
_DEM_CACHE = {}


def _get_spatial_physics_config(config: 'PreprocessConfig'):
    """
    Load the WRF-style spatial-physics parameters (lapse rates, diffusion
    coefficients, orographic factors, correlation length scales, ...) from
    config.physics_config_file, cached on the config object. Falls back to
    SpatialPhysicsConfig defaults if the file is missing or unreadable.
    """
    cache_key = (getattr(config, 'physics_config_file', ''),
                 getattr(config, 'neighborhood_kernel', None))
    if cache_key in _SP_CFG_CACHE:
        return _SP_CFG_CACHE[cache_key]

    from src.spatial_physics import (SpatialPhysicsConfig,
                                     load_spatial_physics_config)
    sp_cfg = None
    path = getattr(config, 'physics_config_file', '')
    if path and Path(path).exists():
        try:
            sp_cfg = load_spatial_physics_config(path)
            try:
                from src.piml_ds_core import wrf_physics_summary
                banner = wrf_physics_summary(path)
                if banner:
                    for line in banner.splitlines():
                        logger.info(line)
            except Exception:
                pass
            logger.info(
                f"Loaded spatial-physics parameters from {path} "
                f"(lapse_rate={sp_cfg.default_lapse_rate}, "
                f"kernel={sp_cfg.kernel_size}, "
                f"length_scales T/P={sp_cfg.temp_length_scale}/"
                f"{sp_cfg.precip_length_scale} km, "
                f"orographic windward/leeward={sp_cfg.windward_boost}/"
                f"{sp_cfg.leeward_reduction})")
        except Exception as e:
            logger.warning(f"Could not load physics config '{path}': {e} "
                           f"- using built-in defaults")
    else:
        if path:
            logger.warning(f"physics_config_file '{path}' not found "
                           f"- using built-in defaults")
    if sp_cfg is None:
        sp_cfg = SpatialPhysicsConfig()

    # The namelist keeps authority over the on/off switches and the
    # neighborhood kernel; the physics file provides the parameter values.
    sp_cfg.enable_gradients = bool(getattr(config, 'enable_gradients', True))
    sp_cfg.enable_neighborhood = bool(getattr(config, 'enable_neighborhood', True))
    sp_cfg.enable_topography = bool(getattr(config, 'enable_topography', True))
    sp_cfg.enable_correlation = bool(getattr(config, 'enable_correlation', True))
    if getattr(config, 'neighborhood_kernel', None):
        sp_cfg.kernel_size = int(config.neighborhood_kernel)

    _SP_CFG_CACHE[cache_key] = sp_cfg
    return sp_cfg


def _get_domain_elevation(config: 'PreprocessConfig', template: xr.DataArray):
    """
    Load a DEM (config.dem_path) once and cache it on the config, regridded to
    the template grid. Returns a 2-D (lat, lon) np.ndarray or None if no DEM.
    """
    if not getattr(config, 'dem_path', ''):
        return None
    # NOTE: cache uses an explicit key-in-dict check - comparing a cached
    # DataArray against a sentinel triggers element-wise comparison and
    # "truth value of an array is ambiguous".
    if config.dem_path not in _DEM_CACHE:
        try:
            ds = xr.open_dataset(config.dem_path)
            var = config.dem_variable or list(ds.data_vars)[0]
            da = ds[var]
            # squeeze any singleton (e.g. time) dims
            da = da.squeeze(drop=True)
            # normalise coordinate names to lat/lon so interp_like aligns
            rename = {}
            for c in da.coords:
                cl = c.lower()
                if cl in ('latitude', 'y') and c != 'lat':
                    rename[c] = 'lat'
                elif cl in ('longitude', 'x') and c != 'lon':
                    rename[c] = 'lon'
            if rename:
                da = da.rename(rename)
            # Load into memory and close the file handle (the cached
            # DataArray must not keep an fd open for the whole run)
            _DEM_CACHE[config.dem_path] = da.load()
            ds.close()
            logger.info(f"Loaded DEM '{var}' from {config.dem_path}")
        except Exception as e:
            logger.warning(f"Could not load DEM {config.dem_path}: {e}")
            _DEM_CACHE[config.dem_path] = None
    raw = _DEM_CACHE[config.dem_path]
    if raw is None:
        return None
    try:
        tmpl = (template.isel(time=0) if 'time' in template.dims
                else template)
        # Match the DEM coord names to the template's (CHIRPS uses
        # latitude/longitude, AgERA5 uses lat/lon). With no shared dims,
        # interp_like silently returns the DEM UN-regridded, which then
        # breaks the physics Dataset with conflicting dimension sizes.
        lat_c = [c for c in tmpl.dims if 'lat' in c.lower()][0]
        lon_c = [c for c in tmpl.dims if 'lon' in c.lower()][0]
        rename = {}
        if 'lat' in raw.dims and lat_c != 'lat':
            rename['lat'] = lat_c
        if 'lon' in raw.dims and lon_c != 'lon':
            rename['lon'] = lon_c
        r = raw.rename(rename) if rename else raw
        elev = r.interp_like(tmpl, method='linear')
        if elev.shape != tmpl.shape:
            logger.warning(
                f"DEM regrid produced shape {elev.shape}, expected "
                f"{tmpl.shape} - skipping elevation features")
            return None
        return elev.values.astype(np.float32)
    except Exception as e:
        logger.warning(f"DEM regrid failed: {e}")
        return None


def add_multiscale_and_advanced_physics(features: Dict[str, np.ndarray],
                                        data: xr.DataArray, variable: str,
                                        config: 'PreprocessConfig') -> None:
    """
    Augment the inline physics features with the dedicated MSAPI modules:
      * src.spatial_multiscale.GaussianPyramid  -> synoptic/regional/mesoscale/local
        scale decomposition + detail bands (the multi-scale process).
      * src.spatial_physics  -> Moran's I spatial autocorrelation, and (if a DEM
        is supplied) temperature lapse-rate correction / precipitation orographic
        enhancement.
    All features are coerced to (time, lat, lon) float32 so they save and slice
    like the existing ones. Each block is independent and failure-tolerant.
    """
    vals = data.values.astype(np.float32)        # (time, lat, lon)
    nt = vals.shape[0] if vals.ndim == 3 else 1

    def _to_3d(arr):
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.broadcast_to(arr, (nt,) + arr.shape).copy()
        return arr

    # --- Multi-scale decomposition (Gaussian pyramid / wavelet / EOF) ---
    if getattr(config, 'enable_multiscale', True):
        method = getattr(config, 'multiscale_method', 'gaussian')
        try:
            from src.spatial_multiscale import GaussianPyramid
            # sigmas ascending so names map local->meso->regional->synoptic
            pyr = GaussianPyramid(sigmas=[0.0, 1.0, 3.0, 7.0])
            scales = pyr.decompose(vals)
            details = pyr.extract_details(vals)
            for name, arr in scales.items():
                features[f'{variable}_ms_{name}'] = _to_3d(arr)
            for name, arr in details.items():
                features[f'{variable}_ms_{name}'] = _to_3d(arr)
            logger.info(f"  Multi-scale: added {len(scales)+len(details)} scale features")
        except Exception as e:
            logger.warning(f"  Multi-scale features failed: {e}")

        # Optional wavelet detail bands (multiscale_method: "wavelet"/"both")
        if method in ('wavelet', 'both') and vals.ndim == 3:
            try:
                from src.spatial_multiscale import WaveletDecomposition
                wav = WaveletDecomposition(
                    wavelet=getattr(config, 'wavelet_type', 'db4'),
                    levels=getattr(config, 'wavelet_levels', 2))
                coeffs = wav.decompose_3d(vals)
                for name, arr in coeffs.items():
                    if np.asarray(arr).shape[-2:] == vals.shape[-2:]:
                        features[f'{variable}_wv_{name}'] = _to_3d(arr)
                logger.info("  Multi-scale: added wavelet detail bands")
            except Exception as e:
                logger.warning(f"  Wavelet decomposition failed: {e}")

        # Optional EOF large-scale reconstruction as a predictor
        # (multiscale_method: "eof"/"both"). NOTE: EOFs are fitted here on
        # the predictor field only (no observations), so there is no
        # train/test leakage concern.
        if method in ('eof', 'both') and vals.ndim == 3 and vals.shape[0] >= 30:
            try:
                from src.spatial_multiscale import SpatialEOF
                eof = SpatialEOF(n_modes=getattr(config, 'n_eof_modes', 5))
                flat_ok = np.isfinite(vals).all()
                if flat_ok:
                    eof.fit(vals)
                    recon = eof.reconstruct(vals)
                    features[f'{variable}_eof_largescale'] = _to_3d(recon)
                    features[f'{variable}_eof_residual'] = _to_3d(vals - recon)
                    logger.info("  Multi-scale: added EOF large-scale/residual")
                else:
                    logger.info("  EOF skipped (NaNs present in field)")
            except Exception as e:
                logger.warning(f"  EOF decomposition failed: {e}")

    if not getattr(config, 'enable_advanced_physics', True):
        return

    # --- Spatial physics engine pieces (src.spatial_physics) ---
    try:
        from src.spatial_physics import (SpatialGradients,
                                         TopographicPhysics, SpatialCorrelation)
        sp_cfg = _get_spatial_physics_config(config)
        elevation = _get_domain_elevation(config, data)

        # Moran's I (local spatial autocorrelation) on a representative field
        try:
            corr = SpatialCorrelation(sp_cfg)
            sample = data.isel(time=0) if 'time' in data.dims else data
            moran = corr.calculate_local_moran(sample)
            features[f'{variable}_local_moran'] = _to_3d(moran)
        except Exception as e:
            logger.warning(f"  Moran's I failed: {e}")

        if elevation is not None:
            if variable in ('tas', 'tasmax', 'tasmin'):
                grad = SpatialGradients(sp_cfg)
                # Correction relative to smoothed (GCM-scale) orography;
                # environmental lapse rate for all temperature variables.
                corrected = grad.apply_lapse_rate_correction(
                    vals, elevation, reference_elevation="smoothed",
                    use_moist=False)
                features[f'{variable}_elevation_corrected'] = _to_3d(corrected)
                logger.info("  Added lapse-rate-corrected temperature "
                            "(ref=smoothed orography)")
            if variable == 'pr':
                topo = TopographicPhysics(sp_cfg)
                oro = topo.calculate_orographic_enhancement(elevation)
                for k, arr in oro.items():
                    features[f'orographic_{k}'] = _to_3d(arr)
                logger.info(f"  Added {len(oro)} orographic features")
        else:
            logger.info("  No DEM (dem_path) -> skipping lapse-rate/orographic")
    except Exception as e:
        logger.warning(f"  Advanced physics failed: {e}")


def compute_spatial_physics(data: xr.DataArray, variable: str,
                           config: PreprocessConfig) -> Dict[str, np.ndarray]:
    """
    Compute 3D spatial physics features for a variable.

    Args:
        data: Input DataArray (time, lat, lon)
        variable: Variable name
        config: Preprocessing configuration

    Returns:
        Dictionary of physics features as numpy arrays
    """
    features = {}

    # Get coordinate info
    lat_coord = [c for c in data.dims if 'lat' in c.lower()][0]
    lon_coord = [c for c in data.dims if 'lon' in c.lower()][0]
    lats = data[lat_coord].values
    lons = data[lon_coord].values

    data_values = data.values.astype(np.float32)  # (time, lat, lon) — work in float32

    logger.info(f"Computing spatial physics for {variable}...")

    # 1. Spatial Gradients
    if config.enable_gradients:
        logger.info("  Computing gradients...")

        # Gradient in lat direction (y)
        dy = np.gradient(lats) * 111000  # Convert degrees to meters
        grad_y = (np.gradient(data_values, axis=1) / dy[np.newaxis, :, np.newaxis]).astype(np.float32)

        # Gradient in lon direction (x)
        dx = np.gradient(lons) * 111000 * np.cos(np.radians(lats.mean()))
        grad_x = (np.gradient(data_values, axis=2) / dx[np.newaxis, np.newaxis, :]).astype(np.float32)

        # Gradient magnitude
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)

        # Laplacian (second derivative)
        laplacian = (
            np.gradient(np.gradient(data_values, axis=1), axis=1) +
            np.gradient(np.gradient(data_values, axis=2), axis=2)
        ).astype(np.float32)

        features[f'{variable}_gradient_x'] = grad_x
        features[f'{variable}_gradient_y'] = grad_y
        features[f'{variable}_gradient_magnitude'] = grad_mag
        features[f'{variable}_laplacian'] = laplacian
        del grad_x, grad_y, grad_mag, laplacian

    # 2. Neighborhood Statistics
    if config.enable_neighborhood:
        logger.info("  Computing neighborhood statistics...")

        try:
            # Vectorized implementation for speed
            kernel_size = config.neighborhood_kernel
            # Use (1, kernel, kernel) block size to filter spatially for each timestep
            # efficiently without a python loop over time
            kernel_tuple = (1, kernel_size, kernel_size)

            # NaN-aware filtering (normalized convolution). Land-only obs
            # (AgERA5/CHIRPS) contain NaN over ocean; feeding NaNs to
            # uniform_filter poisons its running sums and returns all-NaN
            # fields. Instead: filter zero-filled data and a validity mask,
            # then divide by the local valid fraction.
            finite = np.isfinite(data_values)
            filled = np.where(finite, data_values, 0.0).astype(np.float32)
            valid_frac = uniform_filter(finite.astype(np.float32),
                                        size=kernel_tuple, mode='reflect')
            eps = 1e-6
            denom = np.maximum(valid_frac, eps)

            # Mean over the valid neighbors only
            local_mean = (uniform_filter(filled, size=kernel_tuple,
                                         mode='reflect') / denom).astype(np.float32)

            # Standard Deviation: Var = E[X^2] - (E[X])^2 over valid neighbors
            mean_sq = uniform_filter(filled**2, size=kernel_tuple,
                                     mode='reflect') / denom
            variance = mean_sq - local_mean**2
            del mean_sq
            local_std = np.sqrt(np.maximum(variance, 0)).astype(np.float32)
            del variance

            # Keep NaN where the source pixel itself is invalid
            local_mean[~finite] = np.nan
            local_std[~finite] = np.nan
            del valid_frac, denom, filled

            features[f'{variable}_local_mean'] = local_mean
            features[f'{variable}_local_std'] = local_std

            # Anomaly from local mean
            features[f'{variable}_local_anomaly'] = (data_values - local_mean).astype(np.float32)
            del local_mean, local_std, finite

        except ImportError:
            logger.warning("scipy not available for neighborhood statistics")

    # 3. Variable-specific physics
    if variable in ['tas', 'tasmax', 'tasmin']:
        # Temperature-specific: compute relative to climatology
        logger.info("  Computing temperature-specific features...")

        # Seasonal anomaly
        time_data = data.time.values
        try:
            # Handle both numpy datetime64 and cftime objects
            if hasattr(time_data[0], 'month'):
                months = np.array([t.month for t in time_data])
            else:
                months = pd.to_datetime(time_data).month.values
        except Exception:
            # Fallback for other formats
            months = np.array([pd.to_datetime(t).month for t in time_data])

        # Monthly climatology
        monthly_clim = np.zeros((12,) + data_values.shape[1:])
        for m in range(1, 13):
            mask = months == m
            if np.any(mask):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    monthly_clim[m-1] = np.nanmean(data_values[mask], axis=0)
            else:
                # No data for this month, use overall mean or 0
                logger.debug(f"  No data for month {m}, using fallback")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    monthly_clim[m-1] = np.nanmean(data_values, axis=0) if data_values.size > 0 else 0

        # Anomaly from climatology
        anomaly = np.zeros_like(data_values)
        for t in range(len(data_values)):
            m = months[t] - 1
            anomaly[t] = data_values[t] - monthly_clim[m]

        features[f'{variable}_seasonal_anomaly'] = anomaly.astype(np.float32)

    elif variable == 'pr':
        # Precipitation-specific
        logger.info("  Computing precipitation-specific features...")

        # Wet day indicator (NaN-preserving: ocean/missing pixels must not
        # silently become "dry days")
        wet_threshold = 1.0  # mm/day
        wet_indicator = (data_values > wet_threshold).astype(np.float32)
        wet_indicator[~np.isfinite(data_values)] = np.nan
        features['pr_wet_indicator'] = wet_indicator

        # Log transform (useful for precip)
        # Use log1p(x) which is log(1+x), safe for 0
        features['pr_log'] = np.log1p(np.maximum(data_values, 0)).astype(np.float32)

    # Augment with multi-scale decomposition + advanced spatial physics
    # (src.spatial_multiscale + src.spatial_physics)
    add_multiscale_and_advanced_physics(features, data, variable, config)

    logger.info(f"  Computed {len(features)} physics features for {variable}")
    return features


# =============================================================================
# Main Preprocessor Class
# =============================================================================

# =============================================================================
# Parallel worker functions (module-level so they pickle cleanly to loky)
# =============================================================================

def _load_obs_year(config: 'PreprocessConfig', var: str, year: int):
    """Load one year of observations for one variable (or None)."""
    if var == 'pr':
        if config.obs_source_precip == "chirps" and config.chirps_dir:
            return load_chirps_data(
                chirps_dir=config.chirps_dir,
                lat_min=config.lat_min, lat_max=config.lat_max,
                lon_min=config.lon_min, lon_max=config.lon_max,
                start_year=year, end_year=year)
    elif var in ('tas', 'tasmax', 'tasmin'):
        if config.era5_dir:
            subdir = config.era5_variables.get(var, var)
            return load_era5_data(
                era5_dir=config.era5_dir, variable_subdir=subdir,
                lat_min=config.lat_min, lat_max=config.lat_max,
                lon_min=config.lon_min, lon_max=config.lon_max,
                start_year=year, end_year=year)
    return None


INPUT_STAMP_ATTR = "msape_input_stamp"


def _input_stamp(config, coverage=None) -> str:
    """
    Fingerprint of the settings that change what a preprocessed file MEANS.

    skip_existing previously tested only that the file existed. That let an
    intermediate/ directory built under a narrower CDS download - and under
    the pre-halo subsetting - survive a config change untouched, so every
    downstream run trained on truncated GCM fields. Existence is not
    evidence of currency; this stamp is.

    `cover` is the decisive field: a regridded GCM field has no legitimate
    missing data, so anything below full coverage marks the file as built by
    the old cropping path.
    """
    parts = [
        f"domain={config.lat_min:.2f},{config.lat_max:.2f},"
        f"{config.lon_min:.2f},{config.lon_max:.2f}",
        f"res={config.target_resolution:.3f}",
        "halo=srccells2",
    ]
    if coverage is not None:
        parts.append(f"cover={coverage[0]}/{coverage[1]}")
    return ";".join(parts)


def _set_input_stamp(path, stamp: str) -> None:
    """Write the stamp as a global attribute, in place (header-only write)."""
    try:
        import netCDF4
        with netCDF4.Dataset(str(path), "a") as ds:
            ds.setncattr(INPUT_STAMP_ATTR, stamp)
    except Exception as e:
        logger.warning(f"could not stamp {path}: {e}")


def _read_input_stamp(path):
    try:
        ds = xr.open_dataset(str(path))
        try:
            return ds.attrs.get(INPUT_STAMP_ATTR)
        finally:
            ds.close()
    except Exception:
        return None


def _coverage_of(path, var=None):
    """(finite, total) on the first time step of a produced file."""
    try:
        ds = xr.open_dataset(str(path))
        try:
            v = ds[var] if var and var in ds.data_vars else ds[list(ds.data_vars)[0]]
            a = v.isel(time=0).values if "time" in v.dims else v.values
            a = np.asarray(a)
            return int(np.isfinite(a).sum()), int(a.size)
        finally:
            ds.close()
    except Exception:
        return None


def _stamp_is_current(path, config, require_full_coverage=True):
    """
    True when an existing file was produced by the CURRENT configuration and
    is spatially complete. Anything else must be recomputed.
    """
    stamp = _read_input_stamp(path)
    if stamp is None:
        logger.warning(f"  {Path(path).name}: predates input stamping - "
                       f"RECOMPUTING (it may have been built from a cropped "
                       f"source)")
        return False
    want = _input_stamp(config)
    got_head = ";".join(stamp.split(";")[:3])
    if got_head != want:
        logger.warning(f"  {Path(path).name}: built under a different "
                       f"configuration ({got_head} != {want}) - RECOMPUTING")
        return False
    if require_full_coverage:
        for piece in stamp.split(";"):
            if piece.startswith("cover="):
                fin, tot = piece[len("cover="):].split("/")
                if int(fin) < int(tot):
                    logger.warning(
                        f"  {Path(path).name}: only {fin}/{tot} cells - "
                        f"truncated source - RECOMPUTING")
                    return False
    return True


def _grid_from_file(path: str) -> dict:
    """
    Recover the grid metadata block from an existing regridded file, so a
    skip_existing run still records the same metadata a fresh run would.
    """
    ds = xr.open_dataset(path)
    try:
        lat_coord = [c for c in ds.dims if 'lat' in c.lower()][0]
        lon_coord = [c for c in ds.dims if 'lon' in c.lower()][0]
        lats = ds[lat_coord].values
        lons = ds[lon_coord].values
        return {'lat_coord': lat_coord, 'lon_coord': lon_coord,
                'n_lat': len(lats), 'n_lon': len(lons),
                'lats': lats.tolist(), 'lons': lons.tolist(),
                'resolution': float(np.abs(np.diff(lats[:2])[0]))}
    finally:
        ds.close()


def _obs_year_worker(config: 'PreprocessConfig', var: str,
                     year: int) -> dict:
    """
    Full obs pipeline for one variable-year: load -> time filter ->
    regrid -> physics -> write yearly temp files.
    Returns a result dict; never raises (errors are returned).
    """
    try:
        data = _load_obs_year(config, var, year)
        if data is None:
            return {'year': year, 'skip': True}
        data = _apply_time_filter(data, config)
        if data is None:
            return {'year': year, 'skip': True}

        regridded = regrid_to_target(
            data=data, target_resolution=config.target_resolution,
            lat_min=config.lat_min, lat_max=config.lat_max,
            lon_min=config.lon_min, lon_max=config.lon_max)
        del data

        lat_coord = [c for c in regridded.dims if 'lat' in c.lower()][0]
        lon_coord = [c for c in regridded.dims if 'lon' in c.lower()][0]
        grid = {
            'lat_coord': lat_coord, 'lon_coord': lon_coord,
            'n_lat': len(regridded[lat_coord]),
            'n_lon': len(regridded[lon_coord]),
            'lats': regridded[lat_coord].values.tolist(),
            'lons': regridded[lon_coord].values.tolist(),
            'resolution': float(np.abs(np.diff(
                regridded[lat_coord].values[:2])[0]))
        }

        out_dir = Path(config.output_dir)
        tmp_regrid = out_dir / f"_tmp_obs_{var}_regridded_{year}.nc"
        _write_netcdf_with_retry(regridded.to_dataset(name=var), tmp_regrid)
        result = {'year': year, 'regrid': str(tmp_regrid), 'grid': grid}

        if config.compute_physics:
            features = compute_spatial_physics(regridded, var, config)
            feat_ds = xr.Dataset(
                {k: ((regridded.dims), v) for k, v in features.items()},
                coords=regridded.coords)
            tmp_physics = out_dir / f"_tmp_obs_{var}_physics_{year}.nc"
            _write_netcdf_with_retry(feat_ds, tmp_physics)
            result['physics'] = str(tmp_physics)
            del features, feat_ds

        del regridded
        gc.collect()
        logger.info(f"  Processed obs {var} year {year}")
        return result
    except Exception as e:
        import traceback
        return {'year': year, 'error': f"{e}\n{traceback.format_exc()}"}


def _gcm_task_worker(config: 'PreprocessConfig', model: str, var: str,
                     scenario: str) -> dict:
    """
    Full GCM pipeline for one model/variable/scenario: lazy load ->
    yearly chunks (time filter -> regrid -> optional physics -> temp
    file) -> combine -> final NetCDF.
    Returns a result dict; never raises (errors are returned).
    """
    res = {'model': model, 'var': var, 'scenario': scenario}
    ds_lazy = None
    try:
        ds_lazy = load_gcm_spatial(
            gcm_dir=config.gcm_base_dir, model=model, variable=var,
            scenario=scenario,
            lat_min=config.lat_min, lat_max=config.lat_max,
            lon_min=config.lon_min, lon_max=config.lon_max)
        if ds_lazy is None:
            res['skip'] = True
            return res

        out_dir = Path(config.output_dir)
        out_regrid = out_dir / f"gcm_{model}_{var}_{scenario}_regridded.nc"
        out_physics = out_dir / f"gcm_{model}_{var}_{scenario}_physics.nc"

        # GCM-side physics: consumed by the model run when
        # physics_source='gcm', and the only predictor source that exists
        # for future scenarios. Restricted to gcm_physics_models when set -
        # one member is sufficient (the model run uses a single member's
        # features) and each member costs ~35 GB/variable uncompressed.
        phys_models = getattr(config, 'gcm_physics_models', None)
        gcm_physics_on = (config.compute_physics and
                          getattr(config, 'compute_gcm_physics', True) and
                          (not phys_models or model in phys_models))

        if getattr(config, 'skip_existing', False) and out_regrid.exists() \
                and (not gcm_physics_on or out_physics.exists()) \
                and _stamp_is_current(out_regrid, config) \
                and (not gcm_physics_on
                     or _stamp_is_current(out_physics, config,
                                          require_full_coverage=False)):
            res['skip'] = True
            res['reused'] = True
            return res

        if out_regrid.exists():
            out_regrid.unlink()
        if out_physics.exists():
            out_physics.unlink()

        # Determine years to chunk over (cftime or datetime64)
        if hasattr(ds_lazy.time.values[0], 'year'):
            years = sorted(set(t.year for t in ds_lazy.time.values))
        else:
            years = sorted(set(pd.to_datetime(ds_lazy.time.values).year))

        if scenario == config.historical_scenario:
            years = [y for y in years
                     if config.start_year <= y <= config.end_year]
            if not years:
                logger.warning(f"No GCM data for {model}/{var}/{scenario} "
                               f"in {config.start_year}-{config.end_year}")
                res['skip'] = True
                return res
        else:
            # Future scenarios: clip to time.future_start_date /
            # future_end_date (full axis kept when unset)
            f_start, f_end = config.future_start_date, config.future_end_date
            fy0 = pd.to_datetime(f_start).year if f_start else None
            fy1 = pd.to_datetime(f_end).year if f_end else None
            years = [y for y in years
                     if (fy0 is None or y >= fy0)
                     and (fy1 is None or y <= fy1)]
            if not years:
                logger.warning(f"No GCM data for {model}/{var}/{scenario} "
                               f"in future window "
                               f"{f_start or '...'} - {f_end or '...'}")
                res['skip'] = True
                return res

        logger.info(f"Processing {model}/{var}/{scenario} in {len(years)} "
                    f"yearly chunks (years {years[0]}-{years[-1]})...")

        yearly_regrid_files, yearly_physics_files = [], []
        for year in years:
            data_chunk = ds_lazy.sel(time=str(year))
            if data_chunk.size == 0:
                continue
            period = ('historical'
                      if scenario == config.historical_scenario
                      else 'future')
            data_chunk = _apply_time_filter(data_chunk, config,
                                            period=period)
            if data_chunk is None:
                continue

            regridded_chunk = regrid_to_target(
                data=data_chunk,
                target_resolution=config.target_resolution,
                lat_min=config.lat_min, lat_max=config.lat_max,
                lon_min=config.lon_min, lon_max=config.lon_max)
            del data_chunk

            tmp_regrid = out_dir / (f"_tmp_gcm_{model}_{var}_"
                                    f"{scenario}_{year}.nc")
            _write_netcdf_with_retry(
                regridded_chunk.to_dataset(name=var), tmp_regrid)
            yearly_regrid_files.append(str(tmp_regrid))

            if gcm_physics_on:
                features_chunk = compute_spatial_physics(
                    regridded_chunk, var, config)
                feat_ds_chunk = xr.Dataset(
                    {k: ((regridded_chunk.dims), v)
                     for k, v in features_chunk.items()},
                    coords=regridded_chunk.coords)
                tmp_physics = out_dir / (f"_tmp_gcm_{model}_{var}_"
                                         f"{scenario}_phys_{year}.nc")
                _write_netcdf_with_retry(feat_ds_chunk, tmp_physics)
                yearly_physics_files.append(str(tmp_physics))
                del features_chunk, feat_ds_chunk

            del regridded_chunk
            gc.collect()

        # Release source file handles BEFORE the combine step (fd
        # exhaustion surfaces as the generic "NetCDF: HDF error")
        try:
            ds_lazy.close()
        except Exception:
            pass
        ds_lazy = None
        gc.collect()

        if yearly_regrid_files:
            _combine_yearly_files(yearly_regrid_files, str(out_regrid))
            for f in yearly_regrid_files:
                Path(f).unlink(missing_ok=True)
            res['regrid'] = str(out_regrid)
            cov = _coverage_of(out_regrid, var)
            _set_input_stamp(out_regrid, _input_stamp(config, cov))
            if cov and cov[0] < cov[1]:
                logger.warning(
                    f"  {out_regrid.name}: {cov[0]}/{cov[1]} cells finite - a "
                    f"regridded GCM field should be complete; check the "
                    f"source extent")
            res['coverage'] = cov
        else:
            res['skip'] = True

        if yearly_physics_files:
            _combine_yearly_files(yearly_physics_files, str(out_physics))
            for f in yearly_physics_files:
                Path(f).unlink(missing_ok=True)
            res['physics'] = str(out_physics)
            _set_input_stamp(out_physics,
                             _input_stamp(config, res.get('coverage')))

        gc.collect()
        logger.info(f"Finished processing {model}/{var}/{scenario}")
        return res

    except Exception as e:
        import traceback
        try:
            if ds_lazy is not None:
                ds_lazy.close()
        except Exception:
            pass
        res['error'] = f"{e}\n{traceback.format_exc()}"
        return res


class Preprocessor:
    """Handles spatial preprocessing workflow."""

    def __init__(self, config: PreprocessConfig):
        self.config = config
        self.data = {}  # Store loaded/processed data paths
        self.metadata = {}
        self.errors = []   # (what, message) for the final summary

    def run(self) -> bool:
        """
        Run complete preprocessing pipeline.

        Returns:
            True if successful, False otherwise
        """
        _raise_fd_limit()  # macOS's 256-fd default is too low for this pipeline

        logger.info("=" * 70)
        logger.info("MSAPI-ML-SP PREPROCESSING (Phase 1)")
        logger.info("=" * 70)
        logger.info(f"Domain: {self.config.domain_name}")
        logger.info(f"Bounds: {self.config.lat_min}-{self.config.lat_max}°N, "
                   f"{self.config.lon_min}-{self.config.lon_max}°E")
        logger.info(f"Target resolution: {self.config.target_resolution}°")
        logger.info(f"Period: {self.config.start_year}-{self.config.end_year}")
        logger.info("=" * 70)

        # Ensure output directory exists
        out_dir = Path(self.config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Junk from crashed/interrupted runs (there is no resume logic,
        # so leftover yearly temp files are never useful)
        self._cleanup_tmp_files(out_dir, when="from a previous run")

        try:
            # Initialize metadata structure
            self.data['gcm'] = {} # Stores paths now, not data
            self.data['obs'] = {} 
            self.data['gcm_regridded'] = {}
            self.data['physics'] = {}

            # Step 1: Process Observations (Load -> Regrid -> Physics -> Save)
            self._process_observations()

            # Step 2: Process GCM Data (Load -> Regrid -> Physics -> Save)
            self._process_gcm_data()

            # Step 3: Save Metadata
            self._save_metadata()

            # Step 4: Clear temp files left by failed items (successful
            # items already delete their temps after the combine step)
            self._cleanup_tmp_files(out_dir, when="left by failed items")

            logger.info("=" * 70)
            if self.errors:
                logger.warning(f"PREPROCESSING FINISHED WITH "
                               f"{len(self.errors)} ERROR(S):")
                for what, msg in self.errors:
                    logger.warning(f"  FAILED {what}: {msg}")
                logger.warning("These outputs are missing or incomplete - "
                               "re-run after fixing the cause (an 'HDF "
                               "error' on an external drive usually means "
                               "the disk is full; check with: df -h). "
                               "Leftover _tmp_*.nc files in the output "
                               "directory can be deleted.")
            else:
                logger.info("PREPROCESSING COMPLETE")
            logger.info("=" * 70)

            return not self.errors

        except Exception as e:
            logger.error(f"Preprocessing failed: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _cleanup_tmp_files(self, out_dir: Path, when: str = ""):
        """
        Delete leftover _tmp_*.nc yearly chunk files in the output
        directory. Safe: temps of successful items are deleted right after
        the combine step, and a re-run always regenerates temps from
        scratch, so anything still matching _tmp_*.nc is junk.
        """
        try:
            leftovers = list(out_dir.glob("_tmp_*.nc"))
            if not leftovers:
                return
            freed = sum(f.stat().st_size for f in leftovers) / 1e6
            for f in leftovers:
                f.unlink(missing_ok=True)
            logger.info(f"Cleaned {len(leftovers)} leftover temp file(s) "
                        f"{when} ({freed:.0f} MB freed)")
        except Exception as e:
            logger.debug(f"Temp cleanup skipped: {e}")

    def _process_observations(self):
        """Process observation data — one year per task, saved to disk
        immediately; years run in parallel when n_workers > 1."""
        logger.info("\n" + "-" * 50)
        logger.info("STEP 1: Processing Observations")
        logger.info("-" * 50)

        years = list(range(self.config.start_year, self.config.end_year + 1))
        n_workers = max(1, int(getattr(self.config, 'n_workers', 1)))
        logger.info(f"Processing observations for {len(years)} years "
                    f"({self.config.start_year}-{self.config.end_year})"
                    + (f" [PARALLEL, {n_workers} workers]"
                       if n_workers > 1 else ""))

        out_dir = Path(self.config.output_dir)

        gcm_only = set(getattr(self.config, 'gcm_only_variables', []) or [])
        for var in self.config.variables:
            if var in gcm_only:
                logger.info(f"obs {var}: GCM-only predictor, no observation "
                            f"step")
                continue
            try:
                # Reuse completed outputs. Adding GCM-side physics to an
                # existing intermediate directory must not force the whole
                # observation pipeline to be recomputed - it is unchanged and
                # costs hours.
                if getattr(self.config, 'skip_existing', False):
                    done = out_dir / f"obs_{var}_regridded.nc"
                    done_phys = out_dir / f"obs_{var}_physics.nc"
                    if done.exists() and (not self.config.compute_physics
                                          or done_phys.exists()):
                        self.data['obs'][var] = str(done)
                        if done_phys.exists():
                            self.data['physics'][f"obs_{var}"] = str(done_phys)
                        if 'grid' not in self.metadata:
                            self.metadata['grid'] = _grid_from_file(str(done))
                        logger.info(f"obs {var}: outputs already present - "
                                    f"skipped (skip_existing)")
                        continue

                if n_workers > 1:
                    from joblib import Parallel, delayed
                    results = Parallel(n_jobs=n_workers, backend='loky')(
                        delayed(_obs_year_worker)(self.config, var, y)
                        for y in years)
                else:
                    results = [_obs_year_worker(self.config, var, y)
                               for y in years]

                yearly_regrid_files = []
                yearly_physics_files = []
                for r in sorted(results, key=lambda r: r['year']):
                    if r.get('error'):
                        raise RuntimeError(
                            f"year {r['year']}: {r['error']}")
                    if r.get('skip'):
                        continue
                    if 'grid' not in self.metadata and r.get('grid'):
                        self.metadata['grid'] = r['grid']
                    yearly_regrid_files.append(r['regrid'])
                    if r.get('physics'):
                        yearly_physics_files.append(r['physics'])

                # ── Combine yearly files and write final output ──
                if yearly_regrid_files:
                    out_path = out_dir / f"obs_{var}_regridded.nc"
                    _combine_yearly_files(yearly_regrid_files, str(out_path))
                    self.data['obs'][var] = str(out_path)
                    logger.info(f"Saved regridded obs {var} to {out_path}")
                    for f in yearly_regrid_files:
                        Path(f).unlink(missing_ok=True)

                if yearly_physics_files:
                    feat_path = out_dir / f"obs_{var}_physics.nc"
                    _combine_yearly_files(yearly_physics_files, str(feat_path))
                    self.data['physics'][f"obs_{var}"] = str(feat_path)
                    logger.info(f"Saved physics features for obs {var} to {feat_path}")
                    for f in yearly_physics_files:
                        Path(f).unlink(missing_ok=True)

                gc.collect()

            except Exception as e:
                logger.error(f"Error processing observation {var}: {e}")
                self.errors.append((f"obs/{var}", str(e)))
                import traceback; traceback.print_exc()
                continue

    def _process_gcm_data(self):
        """Process GCM data with temporal chunking; model/var/scenario
        tasks run in parallel when n_workers > 1."""
        logger.info("\n" + "-" * 50)
        logger.info("STEP 2: Processing GCM Data")
        logger.info("-" * 50)

        all_scenarios = ([self.config.historical_scenario]
                         + self.config.future_scenarios)
        tasks = [(m, v, s)
                 for m in self.config.gcm_models
                 for v in self.config.variables
                 for s in all_scenarios]
        n_workers = max(1, int(getattr(self.config, 'n_workers', 1)))
        logger.info(f"{len(tasks)} model/variable/scenario tasks"
                    + (f" [PARALLEL, {n_workers} workers]"
                       if n_workers > 1 else ""))

        if n_workers > 1:
            from joblib import Parallel, delayed
            results = Parallel(n_jobs=n_workers, backend='loky')(
                delayed(_gcm_task_worker)(self.config, m, v, s)
                for (m, v, s) in tasks)
        else:
            results = [_gcm_task_worker(self.config, m, v, s)
                       for (m, v, s) in tasks]

        for r in results:
            m, v, s = r['model'], r['var'], r['scenario']
            if r.get('error'):
                logger.error(f"Error processing GCM {m}/{v}/{s}: "
                             f"{r['error']}")
                self.errors.append((f"gcm/{m}/{v}/{s}", r['error']))
                continue
            if r.get('skip'):
                continue
            self.data['gcm_regridded'].setdefault(m, {}).setdefault(
                v, {})[s] = r['regrid']
            if r.get('physics'):
                self.data['physics'].setdefault(m, {}).setdefault(
                    v, {})[s] = r['physics']

    def _save_metadata(self):
        """Save metadata json."""
        meta_path = Path(self.config.output_dir) / "metadata.json"
        
        # Serialize data dictionary which now contains paths
        output_meta = {
            'grid': self.metadata.get('grid', {}),
            'files': self.data
        }
        
        with open(meta_path, 'w') as f:
            json.dump(output_meta, f, indent=2)
        logger.info(f"Saved metadata to {meta_path}")

    def _save_preprocessed_data(self):
        """Save all preprocessed data to files."""
        # Unused legacy method, kept for reference if needed but logic is now inline
        pass

# =============================================================================
# Command Line Interface
# =============================================================================

def main():
    """Main entry point for preprocessing."""
    import argparse

    parser = argparse.ArgumentParser(
        description='MSAPI-ML-SP Preprocessing (like WPS)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python -m src.preprocessing --config config/namelist_preprocess.yaml
    python -m src.preprocessing --gcm-dir inputs/gcm_data --chirps-dir inputs/chirps
        """
    )

    parser.add_argument('--config', type=str,
                        default='config/namelist_preprocess.yaml',
                        help='Configuration YAML (default: '
                             'config/namelist_preprocess.yaml)')
    parser.add_argument('--gcm-dir', type=str, help='GCM data directory')
    parser.add_argument('--chirps-dir', type=str, help='CHIRPS data directory')
    parser.add_argument('--era5-dir', type=str, help='ERA5 data directory')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Output directory for preprocessed data '
                            '(default: from the namelist, else "intermediate")')
    parser.add_argument('--resolution', type=float, default=None,
                       help='Target resolution in degrees '
                            '(default: from the namelist)')
    parser.add_argument('--start-year', type=int, help='Start year')
    parser.add_argument('--end-year', type=int, help='End year')
    parser.add_argument('--no-physics', action='store_true',
                       help='Skip physics feature computation')

    args = parser.parse_args()

    # Load configuration
    if args.config and Path(args.config).exists():
        config = PreprocessConfig.from_yaml(args.config)
        if config.compute_physics or getattr(config, 'compute_gcm_physics', False):
            # The physics-as-features path (spatial_physics, spatial_multiscale,
            # piml_ds_core) was archived on 2026-09-23: the physics now lives in
            # the network (src/piml/physics_core.py). Fail here, with the
            # reason, rather than 900 lines later on a missing import.
            raise SystemExit(
                "compute_physics / compute_gcm_physics are no longer supported "
                "in this tree (physics-as-features is archived under "
                "unusable/). Set both to false - see "
                "config/namelist_preprocess_piml.yaml.")
    else:
        config = PreprocessConfig()

    # Override with command line arguments
    if args.gcm_dir:
        config.gcm_base_dir = args.gcm_dir
    if args.chirps_dir:
        config.chirps_dir = args.chirps_dir
    if args.era5_dir:
        config.era5_dir = args.era5_dir
    if args.output_dir:
        config.output_dir = args.output_dir
    if args.resolution:
        config.target_resolution = args.resolution
    if args.start_year:
        config.start_year = args.start_year
        config.start_date = ""   # CLI year override wins over YAML date
    if args.end_year:
        config.end_year = args.end_year
        config.end_date = ""
    if args.no_physics:
        config.compute_physics = False
    _normalize_time_config(config)

    # Run preprocessing
    preprocessor = Preprocessor(config)
    success = preprocessor.run()

    return 0 if success else 1


if __name__ == "__main__":
    exit(main())
