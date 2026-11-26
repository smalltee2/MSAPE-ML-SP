#!/usr/bin/env python3
"""
CHIRPS v2.0 daily rainfall, 0.05 deg, for the INDEPENDENT TEST years (Oct 14).

The 1981-2014 CHIRPS archive on the "My Passport" drive is not touched. This
script fetches the global yearly files from the UCSB Climate Hazards Center,

    https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_daily/netcdf/p05/
        chirps-v2.0.<year>.days_p05.nc

cuts each to the MSEA box with a margin (2-28 N, 89-113 E, the MERRA-2 box),
writes   inputs/chirps_2015-2023/chirps-v2.0.<year>.days_p05.msea.nc
and deletes the global file. The preprocessor reads every *.nc in the folder
and takes the year from the first 4-digit dot-separated token, as before.

    python 1_download/download_chirps.py                 # 2015-2023
    python 1_download/download_chirps.py --years 2015    # one year
Resumable: a year whose subset file exists and opens is skipped.
Cite: Funk et al. (2015), Sci. Data 2, 150066.
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_daily/netcdf/p05/chirps-v2.0.{y}.days_p05.nc"
OUT = Path(__import__("os").environ.get("MSAPE_CHIRPS", "/Volumes/Output_new/MSAPE-ML-SP/inputs/chirps_2015-2023"))
BOX = dict(lat=(2.0, 28.0), lon=(89.0, 113.0))


def ok_subset(p: Path, y: int) -> bool:
    if not p.exists():
        return False
    try:
        import xarray as xr
        with xr.open_dataset(p) as ds:
            n = ds.sizes["time"]
            return n >= 365 and int(ds["time"].dt.year.min()) == y == int(ds["time"].dt.year.max())
    except Exception:
        return False


def download(url: str, part: Path, tries: int = 8) -> bool:
    """Resumable download: on a dropped connection (BrokenPipe, reset, timeout)
    reconnect with an HTTP Range request and continue from the bytes on disk."""
    t0 = time.time(); size = None
    for k in range(tries):
        have = part.stat().st_size if part.exists() else 0
        if size and have == size:
            break
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                if have and r.status != 206:          # server ignored the range: start again
                    have = 0; part.unlink(missing_ok=True)
                n = int(r.headers.get("Content-Length", 0))
                size = have + n if n else None
                print(f"GET  {part.name[8:]} from byte {have}" + (f" of {size}" if size else ""), flush=True)
                with open(part, "ab") as fh:
                    while True:
                        b = r.read(1 << 22)
                        if not b:
                            break
                        fh.write(b)
        except (OSError, urllib.error.URLError) as e:   # BrokenPipe, ConnectionReset, timeouts
            wait = min(600, 30 * 2 ** k)
            print(f"     connection lost ({type(e).__name__}: {str(e)[:80]}); retry {k+1}/{tries} in {wait}s", flush=True)
            time.sleep(wait); continue
        got = part.stat().st_size
        if size is None or got == size:
            print(f"     {got/1e9:.2f} GB in {time.time()-t0:.0f}s", flush=True)
            return True
    got = part.stat().st_size if part.exists() else 0
    if size and got == size:
        return True
    print(f"FAIL {url}: {got} of {size} bytes after {tries} attempts (rerun to resume)")
    return False


def fetch(y: int) -> bool:
    import xarray as xr
    dest = OUT / f"chirps-v2.0.{y}.days_p05.msea.nc"
    if ok_subset(dest, y):
        print(f"SKIP {y} (subset exists)"); return True
    glob_f = OUT / f"_global_chirps-v2.0.{y}.days_p05.nc"
    part = glob_f.with_suffix(".part")
    if not glob_f.exists():
        if not download(URL.format(y=y), part):
            return False
        part.rename(glob_f)
    with xr.open_dataset(glob_f) as ds:
        lat = "latitude" if "latitude" in ds.coords else "lat"
        lon = "longitude" if "longitude" in ds.coords else "lon"
        la = ds[lat].values
        sl = slice(*BOX["lat"]) if la[0] < la[-1] else slice(BOX["lat"][1], BOX["lat"][0])
        sub = ds.sel({lat: sl, lon: slice(*BOX["lon"])}).load()
    sub.attrs["msape_subset"] = f"cut from {URL.format(y=y)} to lat {BOX['lat']} lon {BOX['lon']}"
    tmp = dest.with_suffix(".tmp.nc")
    sub.to_netcdf(tmp, encoding={v: {"zlib": True, "complevel": 4} for v in sub.data_vars})
    tmp.rename(dest)
    glob_f.unlink()
    print(f"OK   {y}: {dict(sub.sizes)} -> {dest.name}", flush=True)
    return ok_subset(dest, y)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="*", type=int, default=list(range(2015, 2024)))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    bad = [y for y in a.years if not fetch(y)]
    print("chirps: complete" if not bad else f"chirps: FAILED {bad} - rerun to resume")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
