#!/usr/bin/env python3
"""
MERRA-2 for PERFECT-PROGNOSIS training of the physics core.

Why MERRA-2 (decision, Sep 23): the CDS queue for ERA5 daily statistics held
>2 000 requests ahead of ours; NASA GES DISC serves MERRA-2 over OPeNDAP with
server-side subsetting and no queue, so only the MSEA box crosses the
network. MERRA-2 is also independent of AgERA5 (ERA5-derived), which removes
the temperature circularity the review raised.

    python download_merra2.py check              # login, catalogue, one day
    python download_merra2.py fetch              # hourly box -> raw/, resumable
    python download_merra2.py build              # local-day stats -> inputs/cmip6/merra2/

    python download_merra2.py fetch --set upper  # 850-hPa level + column water (Sep 30)
    python download_merra2.py build --set upper

The "upper" set (same collection M2T1NXSLV, separate raw files) gives the
physics core a second level: T850 Q850 U850 V850 H850 and TQV, written as
ta850 hus850 ua850 va850 zg850 prw (CMIP names; MRI-ESM2-0 has the daily
850-hPa ta/hus/ua/va/zg on ESGF). Uses: the daily lapse rate from the real
profile (temperature), and 850-hPa moisture-flux convergence and flow for
the Kuo and Smith-Barstad closures (rain).

Collections (hourly, 0.5 x 0.625 deg):
    M2T1NXSLV  tavg1_2d_slv_Nx   T2M U10M V10M QV2M SLP
    M2T1NXFLX  tavg1_2d_flx_Nx   PRECTOTCORR  (observation-corrected precipitation)

`fetch` stores the hourly box, one netCDF per year (~0.45 GB), with a per-day
done flag so an interrupted year resumes. `build` shifts to the LOCAL day
(UTC+07, matching AgERA5's day), forms tas/tasmax/tasmin from hourly T2M,
daily means of the rest, sfcWind as the daily mean of hourly |V| (a true
speed), pr = mean rate x 86 400, coarsens 2x2 to 1.0 x 1.25 deg (GCM scale)
and writes the CMIP layout the preprocessor already reads:

    inputs/cmip6/merra2/<var>/<var>_day_MERRA2_historical_<year>.nc

Setup (once): free Earthdata Login at https://urs.earthdata.nasa.gov, approve
"NASA GESDISC DATA ARCHIVE" under Applications -> Authorized Apps, and
    machine urs.earthdata.nasa.gov login <user> password <pass>
in ~/.netrc (chmod 600).  pip install earthaccess h5netcdf

Granule URLs are discovered in the CMR catalogue, never hard-coded: the old
goldsmr hosts were retired (HTTP 410) when GES DISC moved to Earthdata Cloud.

Cite: Gelaro et al. (2017), MERRA-2, J. Climate 30, 5419-5454.
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import numpy as np

YEARS = range(1981, 2015)
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 2.0, 28.0, 89.0, 113.0    # domain + halo
TZ_HOURS = 7                                                   # local day, UTC+07
ROOT = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP"))
RAW = ROOT / "inputs" / "merra2_raw"
OUT = ROOT / "inputs" / "cmip6" / "merra2"
COARSEN = 2

SLV = ("M2T1NXSLV", "tavg1_2d_slv_Nx", ["T2M", "U10M", "V10M", "QV2M", "SLP"])
FLX = ("M2T1NXFLX", "tavg1_2d_flx_Nx", ["PRECTOTCORR"])
HOURLY = SLV[2] + FLX[2]
SLV_UP = ("M2T1NXSLV", "tavg1_2d_slv_Nx", ["T850", "Q850", "U850", "V850", "H850", "TQV"])
# name -> (collections, raw-file prefix, hourly variables)
SETS = {"surface": ((SLV, FLX), "merra2_hourly", HOURLY),
        "upper": ((SLV_UP,), "merra2_upper", tuple(SLV_UP[2]))}

# MERRA-2 grid is fixed: lat -90..90 step 0.5 (361), lon -180..179.375 step 0.625 (576)
LAT0, DLAT, NLAT = -90.0, 0.5, 361
LON0, DLON, NLON = -180.0, 0.625, 576


def _gi(v, o, s, n):
    return int(min(max(round((v - o) / s), 0), n - 1))


I0, I1 = _gi(LAT_MIN, LAT0, DLAT, NLAT), _gi(LAT_MAX, LAT0, DLAT, NLAT)
J0, J1 = _gi(LON_MIN, LON0, DLON, NLON), _gi(LON_MAX, LON0, DLON, NLON)
LAT = LAT0 + DLAT * np.arange(I0, I1 + 1)
LON = LON0 + DLON * np.arange(J0, J1 + 1)


def constraint(variables) -> str:
    """DAP4 constraint: only our box, only the variables we need."""
    parts = [f"/{v}[0:1:23][{I0}:1:{I1}][{J0}:1:{J1}]" for v in variables]
    parts += ["/time", f"/lat[{I0}:1:{I1}]", f"/lon[{J0}:1:{J1}]"]
    return ";".join(parts)


# ---------------------------------------------------------------------------
def login(attempts: int = 4):
    """Earthdata Login through ~/.netrc; returns an authenticated requests session.
    The login host sometimes exceeds earthaccess's timeout; retry, don't fail."""
    import earthaccess
    for attempt in range(1, attempts + 1):
        try:
            earthaccess.login(strategy="netrc", persist=False)
            return earthaccess.get_requests_https_session()
        except Exception as err:                       # noqa: BLE001
            if attempt == attempts:
                raise SystemExit(
                    f"could not reach urs.earthdata.nasa.gov after {attempts} attempts "
                    f"({str(err)[:120]}); usually a busy connection, not credentials")
            wait = 15 * attempt
            print(f"login attempt {attempt} failed ({str(err)[:80]}); retry in {wait}s", flush=True)
            time.sleep(wait)


def opendap_urls(short_name: str, year: int) -> dict:
    """{date -> OPeNDAP base url} for one collection and year, from the catalogue."""
    import earthaccess
    results = earthaccess.search_data(
        short_name=short_name, temporal=(f"{year}-01-01", f"{year}-12-31"),
        bounding_box=(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX))
    urls = {}
    for g in results:
        link = None
        for u in g["umm"].get("RelatedUrls", []):
            text = f"{u.get('Description', '')} {u.get('URL', '')}".upper()
            if "OPENDAP" in text and u.get("URL", "").endswith(".nc4"):
                link = u["URL"]
                break
        if not link:
            continue
        stamp = link.rsplit(".", 2)[-2]                  # ...tavg1_2d_slv_Nx.20100615.nc4
        if len(stamp) == 8 and stamp.isdigit():
            urls[date(int(stamp[:4]), int(stamp[4:6]), int(stamp[6:]))] = link
    return urls


RETRY_WAIT = (10, 30, 90, 180)      # s; GES DISC OPeNDAP returns bursts of 502/503/504 (Oct 14)


def fetch_day(session, url: str, variables, timeout: int = 180):
    """One day of one collection, subset server-side, as an in-memory dataset.
    Transient server errors (HTTP 5xx, 429, timeouts) are retried with backoff."""
    import requests
    import xarray as xr
    for k, wait in enumerate((0,) + RETRY_WAIT):
        if wait:
            time.sleep(wait)
        try:
            r = session.get(f"{url}.dap.nc4", params={"dap4.ce": constraint(variables)},
                            headers={"Accept-Encoding": "identity"}, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504) and k < len(RETRY_WAIT):
                continue
            r.raise_for_status()
            return xr.open_dataset(io.BytesIO(r.content), engine="h5netcdf").load()
        except (requests.ConnectionError, requests.Timeout):
            if k == len(RETRY_WAIT):
                raise


# ---------------------------------------------------------------------------
def _year_file(y: int, prefix: str = "merra2_hourly") -> Path:
    return RAW / f"{prefix}_{y}.nc"


def _init_year_file(f: Path, y: int, hourly=HOURLY) -> None:
    import netCDF4
    ndays = (date(y + 1, 1, 1) - date(y, 1, 1)).days
    with netCDF4.Dataset(f, "w", format="NETCDF4") as nc:
        nc.createDimension("time", ndays * 24); nc.createDimension("day", ndays)
        nc.createDimension("lat", len(LAT)); nc.createDimension("lon", len(LON))
        nc.createVariable("lat", "f8", ("lat",))[:] = LAT
        nc.createVariable("lon", "f8", ("lon",))[:] = LON
        vt = nc.createVariable("time", "f8", ("time",))
        vt.units = f"hours since {y}-01-01 00:30:00"; vt.calendar = "standard"
        vt[:] = np.arange(ndays * 24, dtype="float64")          # MERRA-2 tavg1 stamps at HH:30 UTC
        nc.createVariable("done", "i1", ("day",))[:] = 0
        for v in hourly:
            nc.createVariable(v, "f4", ("time", "lat", "lon"), zlib=True, complevel=4,
                                  chunksizes=(24, len(LAT), len(LON)), fill_value=np.float32(np.nan))
        nc.time_zone_of_stamps = "UTC"; nc.source = "MERRA-2 GES DISC OPeNDAP subset"


def fetch(years, workers: int, which: str = "surface") -> int:
    import netCDF4
    colls, prefix, hourly = SETS[which]
    RAW.mkdir(parents=True, exist_ok=True)
    session = login()
    n_fail_total = 0
    for y in years:
        f = _year_file(y, prefix)
        if not f.exists():
            _init_year_file(f, y, hourly)
        with netCDF4.Dataset(f) as nc:
            done = np.asarray(nc.variables["done"][:]) > 0
        todo_idx = [i for i in range(len(done)) if not done[i]]
        if not todo_idx:
            print(f"SKIP {y} (complete)", flush=True); continue
        urls = {c[0]: opendap_urls(c[0], y) for c in colls}
        print(f"YEAR {y} [{which}]: {len(todo_idx)} day(s) to fetch; catalogue "
              + " ".join(f"{k}={len(u)}" for k, u in urls.items()) + " granules", flush=True)
        t0 = time.time(); n_ok = n_fail = 0

        def one(i):
            d = date(y, 1, 1) + timedelta(i)
            out = {}
            for c in colls:
                if d not in urls[c[0]]:
                    raise FileNotFoundError(f"{d}: {c[0]} granule missing from catalogue")
                ds = fetch_day(session, urls[c[0]][d], c[2])
                out |= {v: np.asarray(ds[v].values, "float32") for v in c[2]}
            return i, out

        with ThreadPoolExecutor(workers) as pool, netCDF4.Dataset(f, "a") as nc:
            futs = [pool.submit(one, i) for i in todo_idx]
            for k, fut in enumerate(as_completed(futs), 1):
                try:
                    i, arrs = fut.result()
                except Exception as err:                   # noqa: BLE001
                    n_fail += 1; print(f"FAIL {y} day {k}: {str(err)[:120]}", flush=True); continue
                for v in hourly:
                    a = arrs[v]
                    if a.shape[0] != 24:
                        n_fail += 1; print(f"FAIL {y} day-index {i}: {v} has {a.shape[0]} steps", flush=True); break
                    nc.variables[v][i * 24:(i + 1) * 24] = a
                else:
                    nc.variables["done"][i] = 1; n_ok += 1
                if k % 30 == 0:
                    nc.sync()
                    print(f"  {y}: {k}/{len(todo_idx)} days, {n_ok / (time.time() - t0) * 3600:.0f} days/h", flush=True)
        print(f"OK   {y}: {n_ok} days written, {n_fail} failed -> {f.name}", flush=True)
        n_fail_total += n_fail
    print("=" * 60)
    print("fetch: complete" if not n_fail_total else f"fetch: {n_fail_total} failed day(s) - rerun to resume")
    return 1 if n_fail_total else 0


# ---------------------------------------------------------------------------
VARS = ("tas", "tasmax", "tasmin", "pr", "huss", "psl", "uas", "vas", "sfcWind")
UNITS = {"tas": "K", "tasmax": "K", "tasmin": "K", "pr": "mm/day", "huss": "kg/kg",
         "psl": "Pa", "uas": "m s-1", "vas": "m s-1", "sfcWind": "m s-1"}


def build(years, overwrite: bool) -> int:
    """Local-day statistics, coarsened to GCM scale, CMIP layout.

    The first TZ_HOURS hours of a local day come from the previous UTC day; the
    previous year's file supplies them for 1 January when it exists, otherwise
    that first local day is formed from the hours available (flagged in attrs).
    """
    import pandas as pd
    import xarray as xr
    n_ok = n_miss = 0
    for y in years:
        f = _year_file(y)
        if not f.exists():
            print(f"MISS {y}: not fetched"); n_miss += 1; continue
        with xr.open_dataset(f) as ds:
            if int((ds["done"] > 0).sum()) < ds.sizes["day"]:
                print(f"MISS {y}: {int((ds['done']>0).sum())}/{ds.sizes['day']} days fetched"); n_miss += 1; continue
            hr = ds[list(HOURLY)].load()
        prev = _year_file(y - 1)
        if prev.exists():
            with xr.open_dataset(prev) as dp:
                if int((dp["done"] > 0).sum()) == dp.sizes["day"]:
                    tail = dp[list(HOURLY)].isel(time=slice(-TZ_HOURS, None)).load()
                    hr = xr.concat([tail, hr], dim="time")
        local = hr.assign_coords(time=hr["time"] + pd.Timedelta(hours=TZ_HOURS)).sel(time=str(y))
        t2m = local["T2M"]
        spd = np.hypot(local["U10M"], local["V10M"])
        daily = {
            "tas": t2m.resample(time="1D").mean(),
            "tasmax": t2m.resample(time="1D").max(),
            "tasmin": t2m.resample(time="1D").min(),
            "pr": (local["PRECTOTCORR"].resample(time="1D").mean() * 86400.0).clip(min=0.0),
            "huss": local["QV2M"].resample(time="1D").mean(),
            "psl": local["SLP"].resample(time="1D").mean(),
            "uas": local["U10M"].resample(time="1D").mean(),
            "vas": local["V10M"].resample(time="1D").mean(),
            "sfcWind": spd.resample(time="1D").mean(),
        }
        for v, da in daily.items():
            dest = OUT / v / f"{v}_day_MERRA2_historical_{y}.nc"
            if dest.exists() and not overwrite:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            da = da.sortby("lat", ascending=False).coarsen(lat=COARSEN, lon=COARSEN, boundary="trim").mean()
            da = da.astype("float32"); da.name = v
            da.attrs = {"units": UNITS[v], "time_zone": f"UTC+{TZ_HOURS:02d} local day",
                        "source": f"MERRA-2 {SLV[0]}/{FLX[0]} hourly, aggregated locally, "
                                  f"coarsened {COARSEN}x{COARSEN} to 1.0 x 1.25 deg",
                        "first_day_partial": str(not prev.exists())}
            o = da.to_dataset(); o["lat"].attrs = {"units": "degrees_north"}; o["lon"].attrs = {"units": "degrees_east"}
            o.to_netcdf(dest, encoding={v: {"zlib": True, "complevel": 4}})
        print(f"OK   {y}: 9 variables, {daily['tas'].sizes['time']} local days, 1.0 x 1.25 deg", flush=True)
        n_ok += 1
    print("=" * 60); print(f"build: {n_ok} years, {n_miss} missing")
    return 1 if n_miss else 0


UPPER = {"ta850": ("T850", "K"), "hus850": ("Q850", "kg/kg"), "ua850": ("U850", "m s-1"),
         "va850": ("V850", "m s-1"), "zg850": ("H850", "m"), "prw": ("TQV", "kg m-2")}


def build_upper(years, overwrite: bool) -> int:
    """Local-day MEANS of the 850-hPa fields and column water vapour, same
    local day (UTC+07), coarsening and CMIP layout as build(). MERRA-2 fills
    850 hPa where it lies below the surface (high terrain) with a flag value
    (~1e15); those hours become NaN before averaging, so a daily mean there
    uses the valid hours only and is NaN if there are none."""
    import pandas as pd
    import xarray as xr
    _, prefix, hourly = SETS["upper"]
    n_ok = n_miss = 0
    for y in years:
        f = _year_file(y, prefix)
        if not f.exists():
            print(f"MISS {y}: upper set not fetched"); n_miss += 1; continue
        with xr.open_dataset(f) as ds:
            if int((ds["done"] > 0).sum()) < ds.sizes["day"]:
                print(f"MISS {y}: {int((ds['done']>0).sum())}/{ds.sizes['day']} days fetched"); n_miss += 1; continue
            hr = ds[list(hourly)].load()
        prev = _year_file(y - 1, prefix)
        if prev.exists():
            with xr.open_dataset(prev) as dp:
                if int((dp["done"] > 0).sum()) == dp.sizes["day"]:
                    hr = xr.concat([dp[list(hourly)].isel(time=slice(-TZ_HOURS, None)).load(), hr], dim="time")
        hr = hr.where(np.abs(hr) < 1e10)
        local = hr.assign_coords(time=hr["time"] + pd.Timedelta(hours=TZ_HOURS)).sel(time=str(y))
        n_below = 0
        for v, (src, units) in UPPER.items():
            dest = OUT / v / f"{v}_day_MERRA2_historical_{y}.nc"
            if dest.exists() and not overwrite:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            da = local[src].resample(time="1D").mean()
            n_below += int(np.isnan(da.values).sum())
            da = da.sortby("lat", ascending=False).coarsen(lat=COARSEN, lon=COARSEN, boundary="trim").mean()
            da = da.astype("float32"); da.name = v
            da.attrs = {"units": units, "time_zone": f"UTC+{TZ_HOURS:02d} local day",
                        "source": f"MERRA-2 {SLV_UP[0]} {src} hourly, local-day mean, "
                                  f"coarsened {COARSEN}x{COARSEN} to 1.0 x 1.25 deg",
                        "first_day_partial": str(not prev.exists())}
            o = da.to_dataset(); o["lat"].attrs = {"units": "degrees_north"}; o["lon"].attrs = {"units": "degrees_east"}
            o.to_netcdf(dest, encoding={v: {"zlib": True, "complevel": 4}})
        print(f"OK   {y}: {len(UPPER)} upper variables, {local.sizes['time'] // 24} local days"
              + (f"; {n_below} below-ground cell-days set NaN" if n_below else ""), flush=True)
        n_ok += 1
    print("=" * 60); print(f"build --set upper: {n_ok} years, {n_miss} missing")
    return 1 if n_miss else 0


# ---------------------------------------------------------------------------
def check() -> int:
    netrc = Path.home() / ".netrc"
    print("~/.netrc:", "found" if netrc.exists() else "MISSING - add your Earthdata login")
    for mod in ("earthaccess", "h5netcdf", "netCDF4"):
        try:
            __import__(mod); print(f"{mod}: installed")
        except ImportError:
            raise SystemExit(f"{mod} missing:  pip install {mod}")
    print(f"domain -> lat index {I0}-{I1}, lon index {J0}-{J1} ({len(LAT)} x {len(LON)} cells); "
          f"lat {LAT[0]}..{LAT[-1]}, lon {LON[0]}..{LON[-1]}")
    session = login(); print("Earthdata login ok")
    for short_name, short, variables in (SLV, FLX, SLV_UP):
        urls = opendap_urls(short_name, 2010)
        if not urls:
            raise SystemExit(f"{short_name}: no granules found in the catalogue")
        d = sorted(urls)[180]
        print(f"{short_name}: {len(urls)} granules for 2010; testing {urls[d]}")
        ds = fetch_day(session, urls[d], variables)
        print(f"  ok: {list(ds.data_vars)}, dims {dict(ds.sizes)}, "
              f"lat {float(ds.lat.min()):.2f}..{float(ds.lat.max()):.2f} lon {float(ds.lon.min()):.3f}..{float(ds.lon.max()):.3f}")
        for v in variables:
            a = ds[v].values; print(f"    {v:12s} mean {np.nanmean(a):12.5f}  [{np.nanmin(a):.4f}, {np.nanmax(a):.4f}]")
    print("MERRA-2 access works; run `fetch`")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("check", "fetch", "build"))
    ap.add_argument("--year", type=int); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--set", dest="which", choices=tuple(SETS), default="surface",
                    help="surface: the original 6 hourly fields; upper: 850-hPa T, Q, U, V, "
                         "H and column water vapour (separate raw files merra2_upper_<y>.nc)")
    a = ap.parse_args()
    years = [a.year] if a.year else list(YEARS)
    if a.phase == "check":
        return check()
    if a.phase == "fetch":
        return fetch(years, a.workers, a.which)
    return build_upper(years, a.overwrite) if a.which == "upper" else build(years, a.overwrite)


if __name__ == "__main__":
    sys.exit(main())
