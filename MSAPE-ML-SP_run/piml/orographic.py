"""
Orographic forcing - the time-varying physics channel.

The static terrain fields say what the surface looks like; they cannot say
whether today's flow is being lifted by it. The quantity that does is the
terrain-forced vertical velocity at the surface,

    w = u . grad(h) = u * dh/dx + v * dh/dy          [m s-1]

with u eastward, v northward and grad(h) the terrain gradient in m per m.
w > 0 means the flow is climbing the slope (ascent, condensation, rainfall
enhancement on the windward side); w < 0 means descent (drying in the lee).
This is the lowest-order term of the same balance WRF solves explicitly, and
it is what makes a windward cell and a leeward cell inside ONE GCM box
receive different rainfall. Feeding the network the wind SPEED alone cannot
express it: speed is a scalar, and the sign of the forcing lives entirely in
the direction.

Why the wind vector is reconstructed rather than read
-----------------------------------------------------
CDS holds no daily uas/vas for this ensemble (verified against
`cds_constraints.json`; see HANDOFF, Sep 22). What it does hold is daily
sfcWind (the scalar magnitude) and MONTHLY uas/vas. Over Mainland Southeast
Asia the monsoon sets a flow direction that turns on a seasonal timescale
while the speed varies day to day, so

    (u, v)_day = sfcWind_day * (uas, vas)_month / |(uas, vas)_month|

keeps the daily variability where it actually lives and borrows only the
slowly-varying part from the monthly field. This is "Route A". It is an
approximation, and the module does not hide how good it is on any given
month: `steadiness` below is the diagnostic, returned alongside w.

Steadiness
----------
    s = |monthly VECTOR mean wind| / (monthly mean of the daily SPEED)

s is 1 when every day of the month blew the same way and 0 when the month's
winds cancelled. At s ~ 1 the reconstruction is nearly exact. At low s the
monthly direction is an average of directions that disagree, so dividing by
a small |V| inflates near-noise up to the full daily speed - the direction
is then close to meaningless. Monsoon-transition months (April-May,
October) are where this bites. s is emitted as its own channel so the
network can learn to discount w when the direction is poorly determined,
and `damp=True` applies that discount directly (w * s) for runs where a
hard-wired physical prior is preferred over a learned one.

Nothing here is fitted. Given the inputs, w is computed, not estimated.
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import xarray as xr

logger = logging.getLogger("MSAPE-ML-SP.PIML.orographic")

# |V_month| below this (m/s) leaves the direction numerically undefined; the
# division is masked rather than allowed to produce a unit vector from noise.
MIN_VECTOR_MAG = 1e-3


def _normalise_time(da: xr.DataArray) -> xr.DataArray:
    """Floor the time axis to midnight and convert cftime to datetime64.

    The same normalisation FieldSources._load performs. A 12:00-stamped GCM
    axis and a 00:00-stamped obs axis have bitten this pipeline twice; the
    monthly files are stamped on the 16th at 12:00, so they need it too.
    """
    idx = da.indexes.get("time")
    if idx is None:
        return da
    if isinstance(idx, xr.CFTimeIndex):
        da = da.convert_calendar("standard", align_on="date", use_cftime=False)
        idx = da.indexes["time"]
    return da.assign_coords(
        time=pd.DatetimeIndex(pd.to_datetime(idx)).normalize())


def _month_index(times) -> pd.PeriodIndex:
    return pd.PeriodIndex(pd.DatetimeIndex(pd.to_datetime(times)), freq="M")


def _broadcast_monthly(monthly: np.ndarray, mon_times, day_times) -> np.ndarray:
    """
    Map each day onto its own calendar month.

    Deliberately an exact lookup, not `sel(..., method='nearest')`: a missing
    month must stop the run, because nearest-matching would silently hand
    January's monsoon direction to a February day and the result would still
    look like a plausible field.
    """
    pos = _month_index(mon_times).get_indexer(_month_index(day_times))
    if (pos < 0).any():
        missing = sorted(set(_month_index(day_times)[pos < 0].astype(str)))
        raise ValueError(
            f"monthly wind file does not cover {len(missing)} month(s) needed "
            f"by the daily axis: {missing[:6]}{' ...' if len(missing) > 6 else ''}")
    return monthly[pos]


def _direction_and_steadiness(spd: np.ndarray, day_t: pd.DatetimeIndex,
                              um: np.ndarray, vm: np.ndarray,
                              mon_t: pd.DatetimeIndex):
    """
    Per-day unit direction (ux, vy) and steadiness s for ONE block of days.

    `spd` is (T, lat, lon) for those days only. The monthly mean SCALAR speed
    that the steadiness ratio divides by is taken from the days present in
    this block, so callers must hand over whole months (the yearly chunks
    used below do).
    """
    vmag = np.hypot(um, vm)
    mon_key = _month_index(day_t)
    uniq = pd.PeriodIndex(sorted(set(mon_key)), freq="M")
    smean = np.empty((len(uniq),) + spd.shape[1:], dtype="float32")
    for i, per in enumerate(uniq):
        block = spd[mon_key == per]
        cnt = np.isfinite(block).sum(axis=0)
        # Explicit rather than np.nanmean: a cell with no finite wind all
        # month (sea, or a gap in the source) has no mean speed, and saying
        # so as NaN is the answer. nanmean returns the same value but warns
        # about it, and a warning is not a way to carry information.
        smean[i] = np.where(cnt > 0,
                            np.nansum(block, axis=0) / np.maximum(cnt, 1),
                            np.nan)
    vmag_on_uniq = _broadcast_monthly(vmag, mon_t, uniq.to_timestamp())
    with np.errstate(invalid="ignore", divide="ignore"):
        s_mon = np.where(smean > MIN_VECTOR_MAG, vmag_on_uniq / smean, np.nan)
        s_mon = np.clip(s_mon, 0.0, 1.0)
        ux = np.where(vmag > MIN_VECTOR_MAG, um / vmag, np.nan)
        vy = np.where(vmag > MIN_VECTOR_MAG, vm / vmag, np.nan)
    ux_d = _broadcast_monthly(ux, mon_t, day_t)
    vy_d = _broadcast_monthly(vy, mon_t, day_t)
    s_d = _broadcast_monthly(s_mon, uniq.to_timestamp(), day_t)
    return ux_d, vy_d, s_d


def wind_vector(speed: xr.DataArray, uas_mon: xr.DataArray,
                vas_mon: xr.DataArray) -> Tuple[np.ndarray, np.ndarray,
                                                np.ndarray]:
    """
    Daily (u, v) on the daily grid, plus the per-day steadiness s.

    Returns three (T, lat, lon) arrays. Cells where the monthly vector is
    degenerate carry NaN in u and v - they are masked, never zero-filled,
    because a zero wind is a physical statement (no forcing) and would be
    learned as one.

    Whole-array version, for tests and short series. `build_orographic`
    below does the same arithmetic year by year: on the real axes the
    whole-array form needs ~65 GB for one SSP member (31 411 days x 37 286
    cells x float64 x six live arrays) against 24 GB on the machine.
    """
    speed = _normalise_time(speed)
    uas_mon = _normalise_time(uas_mon)
    vas_mon = _normalise_time(vas_mon)
    day_t = pd.DatetimeIndex(pd.to_datetime(speed["time"].values))
    mon_t = pd.DatetimeIndex(pd.to_datetime(uas_mon["time"].values))
    spd = np.asarray(speed.values, dtype="float32")
    um = np.asarray(uas_mon.values, dtype="float32")
    vm = np.asarray(vas_mon.values, dtype="float32")
    ux_d, vy_d, s_d = _direction_and_steadiness(spd, day_t, um, vm, mon_t)
    return spd * ux_d, spd * vy_d, s_d


def build_orographic_daily(uas: xr.DataArray, vas: xr.DataArray,
                           terrain: xr.Dataset,
                           out_path: Optional[str] = None) -> xr.Dataset:
    """
    The orographic channel from a DAILY wind vector (ERA5, or any source that
    has daily uas/vas). No reconstruction: w = u.grad(h) directly, and
    steadiness is 1 by definition - the direction is not an approximation.
    Same output layout as build_orographic so the training pipeline cannot
    tell which path produced the file, except through the attributes.
    """
    import netCDF4
    from pathlib import Path
    for c in ("dhdx", "dhdy"):
        if c not in terrain:
            raise KeyError(f"terrain has no '{c}'; rebuild it")
    dhdx = np.asarray(terrain["dhdx"].values, dtype="float32")
    dhdy = np.asarray(terrain["dhdy"].values, dtype="float32")
    uas = _normalise_time(uas); vas = _normalise_time(vas)
    if uas.shape[1:] != dhdx.shape:
        raise ValueError(f"terrain grid {dhdx.shape} != wind grid {uas.shape[1:]}")
    t_u = pd.DatetimeIndex(pd.to_datetime(uas["time"].values))
    t_v = pd.DatetimeIndex(pd.to_datetime(vas["time"].values))
    if not t_u.equals(t_v):
        raise ValueError("uas and vas time axes differ")
    lat = np.asarray(terrain["lat"].values); lon = np.asarray(terrain["lon"].values)
    years = sorted(set(t_u.year))
    attrs = {"definition": "w_oro = u.grad(h), u from DAILY uas/vas (no reconstruction)",
             "units": "m s-1", "steadiness": "1 by definition (daily vector wind)",
             "sign": "positive = upslope flow (ascent)"}
    if out_path is None:
        u = np.asarray(uas.values, "float32"); v = np.asarray(vas.values, "float32")
        w = u * dhdx[None] + v * dhdy[None]
        return xr.Dataset({"w_oro": (("time", "lat", "lon"), w),
                           "steadiness": (("time", "lat", "lon"), np.ones_like(w))},
                          coords={"time": t_u, "lat": lat, "lon": lon}, attrs=attrs)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_path) + ".partial"
    n_fin = n_tot = 0; t0 = 0
    with netCDF4.Dataset(tmp, "w", format="NETCDF4") as nc:
        nc.createDimension("time", None); nc.createDimension("lat", len(lat)); nc.createDimension("lon", len(lon))
        vlat = nc.createVariable("lat", "f8", ("lat",)); vlat[:] = lat; vlat.units = "degrees_north"
        vlon = nc.createVariable("lon", "f8", ("lon",)); vlon[:] = lon; vlon.units = "degrees_east"
        vt = nc.createVariable("time", "f8", ("time",)); vt.units = "days since 1900-01-01 00:00:00"; vt.calendar = "standard"
        ch = (32, len(lat), len(lon))
        vw = nc.createVariable("w_oro", "f4", ("time", "lat", "lon"), zlib=True, complevel=4, chunksizes=ch, fill_value=np.float32(np.nan))
        vs = nc.createVariable("steadiness", "f4", ("time", "lat", "lon"), zlib=True, complevel=4, chunksizes=ch, fill_value=np.float32(np.nan))
        vw.units = "m s-1"; vw.long_name = "terrain-forced vertical velocity u.grad(h)"
        vs.long_name = "directional steadiness (1: daily vector wind)"
        for k, val in attrs.items():
            setattr(nc, k, val)
        for y in years:
            sel = np.where(t_u.year == y)[0]
            u = np.asarray(uas.isel(time=sel).values, "float32")
            v = np.asarray(vas.isel(time=sel).values, "float32")
            w = u * dhdx[None] + v * dhdy[None]
            n = len(sel)
            vt[t0:t0 + n] = netCDF4.date2num(t_u[sel].to_pydatetime(), vt.units, vt.calendar)
            vw[t0:t0 + n] = w
            vs[t0:t0 + n] = np.where(np.isfinite(w), 1.0, np.nan).astype("float32")
            t0 += n; fin = np.isfinite(w); n_fin += int(fin.sum()); n_tot += int(fin.size)
            logger.info("  orographic (daily wind) %d: %d days written", y, n)
    Path(tmp).replace(out_path)
    logger.info("orographic channel (daily wind): %d days, w finite on %.1f%% of cells -> %s",
                t0, 100 * n_fin / max(n_tot, 1), out_path)
    return xr.open_dataset(out_path)


def orographic_uplift(u: np.ndarray, v: np.ndarray,
                      dhdx: np.ndarray, dhdy: np.ndarray) -> np.ndarray:
    """w = u.grad(h), broadcasting a static (lat, lon) gradient over time."""
    return u * dhdx[None] + v * dhdy[None]


def build_orographic(speed: xr.DataArray, uas_mon: xr.DataArray,
                     vas_mon: xr.DataArray, terrain: xr.Dataset,
                     damp: bool = False,
                     out_path: Optional[str] = None) -> xr.Dataset:
    """
    The orographic channel for one ensemble member and one experiment.

    Computed and written ONE YEAR AT A TIME. The daily axis of an SSP run is
    31 411 days; at 37 286 cells that is 4.7 GB per float32 field, and the
    whole-array path held six of them in float64. The yearly loop keeps the
    live set under ~1 GB and appends each year to the output as it is done,
    so a drive dropout loses one year, not the file.

    `terrain` must carry `dhdx`/`dhdy` on the SAME grid as `speed`; both are
    checked, because a silent broadcast against a mismatched grid is exactly
    the class of error that produced truncated GCM inputs earlier in this
    project.
    """
    import netCDF4
    from pathlib import Path

    for c in ("dhdx", "dhdy"):
        if c not in terrain:
            raise KeyError(
                f"terrain dataset has no '{c}' - rebuild it with the current "
                "build_terrain(); versions before the orographic channel did "
                "not store the gradient components")
    dhdx = np.asarray(terrain["dhdx"].values, dtype="float32")
    dhdy = np.asarray(terrain["dhdy"].values, dtype="float32")
    if dhdx.shape != speed.shape[1:]:
        raise ValueError(
            f"terrain grid {dhdx.shape} does not match wind grid "
            f"{speed.shape[1:]}; regrid before building the channel")

    speed = _normalise_time(speed)
    uas_mon = _normalise_time(uas_mon)
    vas_mon = _normalise_time(vas_mon)
    mon_t = pd.DatetimeIndex(pd.to_datetime(uas_mon["time"].values))
    um = np.asarray(uas_mon.values, dtype="float32")
    vm = np.asarray(vas_mon.values, dtype="float32")
    all_t = pd.DatetimeIndex(pd.to_datetime(speed["time"].values))
    years = sorted(set(all_t.year))
    lat = np.asarray(terrain["lat"].values); lon = np.asarray(terrain["lon"].values)

    attrs = {
        "definition": "w_oro = u.grad(h), u from Route A "
                      "(daily sfcWind magnitude x monthly uas/vas direction)",
        "units": "m s-1",
        "steadiness": "|monthly vector-mean wind| / monthly mean scalar "
                      "speed; 1 = steady direction, 0 = direction "
                      "undetermined",
        "damped": str(bool(damp)),
        "sign": "positive = upslope flow (ascent)",
    }

    # Running diagnostics without holding the field: sums for the means and a
    # fixed subsample for the median.
    n_fin = n_tot = 0
    s_sum = 0.0; s_cnt = 0
    w_sample = []
    rng = np.random.default_rng(0)

    def _year(y):
        sel = all_t.year == y
        spd = np.asarray(speed.isel(time=np.where(sel)[0]).values, dtype="float32")
        day_t = all_t[sel]
        ux, vy, sd = _direction_and_steadiness(spd, day_t, um, vm, mon_t)
        w = (spd * ux) * dhdx[None] + (spd * vy) * dhdy[None]
        if damp:
            w = w * sd
        return day_t, w.astype("float32"), sd.astype("float32")

    if out_path is None:
        # in-memory (tests / short series)
        parts = [_year(y) for y in years]
        times = pd.DatetimeIndex(np.concatenate([p[0].values for p in parts]))
        w = np.concatenate([p[1] for p in parts]); sd = np.concatenate([p[2] for p in parts])
        return xr.Dataset({"w_oro": (("time", "lat", "lon"), w),
                           "steadiness": (("time", "lat", "lon"), sd)},
                          coords={"time": times, "lat": lat, "lon": lon},
                          attrs=attrs)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_path) + ".partial"
    with netCDF4.Dataset(tmp, "w", format="NETCDF4") as nc:
        nc.createDimension("time", None)
        nc.createDimension("lat", len(lat)); nc.createDimension("lon", len(lon))
        vlat = nc.createVariable("lat", "f8", ("lat",)); vlat[:] = lat
        vlon = nc.createVariable("lon", "f8", ("lon",)); vlon[:] = lon
        vlat.units = "degrees_north"; vlon.units = "degrees_east"
        vt = nc.createVariable("time", "f8", ("time",))
        vt.units = "days since 1900-01-01 00:00:00"; vt.calendar = "standard"
        chunks = (32, len(lat), len(lon))
        vw = nc.createVariable("w_oro", "f4", ("time", "lat", "lon"),
                               zlib=True, complevel=4, chunksizes=chunks,
                               fill_value=np.float32(np.nan))
        vs = nc.createVariable("steadiness", "f4", ("time", "lat", "lon"),
                               zlib=True, complevel=4, chunksizes=chunks,
                               fill_value=np.float32(np.nan))
        vw.units = "m s-1"; vw.long_name = "terrain-forced vertical velocity u.grad(h)"
        vs.long_name = "directional steadiness of the monthly wind"
        for k, v in attrs.items():
            setattr(nc, k, v)
        t0 = 0
        for y in years:
            day_t, w, sd = _year(y)
            n = len(day_t)
            vt[t0:t0 + n] = netCDF4.date2num(day_t.to_pydatetime(), vt.units,
                                             vt.calendar)
            vw[t0:t0 + n] = w
            vs[t0:t0 + n] = sd
            t0 += n
            fin = np.isfinite(w)
            n_fin += int(fin.sum()); n_tot += int(fin.size)
            sf = np.isfinite(sd); s_sum += float(np.nansum(sd)); s_cnt += int(sf.sum())
            pick = rng.choice(w.size, size=min(20000, w.size), replace=False)
            w_sample.append(np.abs(w.ravel()[pick]))
            logger.info("  orographic %d: %d days written", y, n)
    Path(tmp).replace(out_path)

    s_mean = s_sum / max(s_cnt, 1)
    med = float(np.nanmedian(np.concatenate(w_sample))) if w_sample else float("nan")
    logger.info("orographic channel: %d days, w finite on %.1f%% of cells, "
                "median |w| = %.4f m/s (subsampled), mean steadiness = %.2f",
                t0, 100 * n_fin / max(n_tot, 1), med, s_mean)
    if s_mean < 0.3:
        logger.warning(
            "mean directional steadiness %.2f is low: the monthly direction "
            "is an average of disagreeing days over much of this period, so "
            "w is weakly constrained. Consider damp=True or treat the "
            "orographic channel as advisory for these months.", s_mean)
    logger.info("orographic channel written to %s", out_path)
    return xr.open_dataset(out_path)
