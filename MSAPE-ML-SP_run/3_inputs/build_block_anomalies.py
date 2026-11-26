#!/usr/bin/env python3
"""
Daily block anomalies of the driver, for the v7c weather-dependent block correction (Oct 20, option C).

For each driver field v in tas, tasmax, tasmin, pr, huss, psl, uas, vas:
    x_b(t)   = 1-degree block mean of the regridded driver field (pr: of log1p(pr))
    clim_b(t)= centred 31-day running mean of x_b over the same driver series (>= 16 days at the ends)
    a_v(t)   = (x_b(t) - clim_b(t)) / SCALE[v]
written block-constant on the 0.1-deg grid (cells beyond the last whole block take the nearest block, as the
Kuo source), as <intermediate>/piml/anom_<member>_<scenario>.nc with variables a_tas ... a_vas.

Why: a correction computed from these anomalies can follow the day's weather (fronts, cold surges, rain
spells: the driver's daily block errors that v5's state-dependent correction partly removed) but is blind to
the level of the climate: adding any constant (or slowly varying, > ~1 month) shift to a field leaves its
anomalies unchanged, so the correction cannot absorb a warming signal. SCALE are fixed physical constants
(the same for every driver), not fitted per driver, so the meaning of an anomaly is the same in MERRA-2 and
in a GCM.

    python 3_inputs/build_block_anomalies.py --config 4_train/namelist_piml_v7c.yaml --member merra2 --scenario historical
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

VARS = ("tas", "tasmax", "tasmin", "pr", "huss", "psl", "uas", "vas")
# fixed scales: K, log1p(mm/day), kg/kg, Pa, m/s  (typical daily block anomaly sizes, round numbers)
SCALE = {"tas": 2.0, "tasmax": 2.0, "tasmin": 2.0, "pr": 1.0, "huss": 0.002, "psl": 300.0, "uas": 2.0, "vas": 2.0}
WINDOW, MINP = 31, 16


def block_means(x, f):                      # (T, H, W) -> (T, H//f, W//f), nanmean over each block
    T, H, W = x.shape
    hb, wb = H // f, W // f
    with np.errstate(invalid="ignore"):
        return np.nanmean(x[:, :hb * f, :wb * f].reshape(T, hb, f, wb, f), axis=(2, 4))


def expand(b, f, H, W):                     # (T, hb, wb) -> (T, H, W); cells past the last block take the nearest
    e = np.repeat(np.repeat(b, f, 1), f, 2)
    return np.pad(e, ((0, 0), (0, H - e.shape[1]), (0, W - e.shape[2])), mode="edge")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--member", required=True)
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--intermediate", default=None, help="default: namelist intermediate_dir")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    import netCDF4
    import pandas as pd
    import yaml
    from piml.patches import FieldSources
    pc = yaml.safe_load(open(a.config))["piml"]
    inter = Path(a.intermediate or pc["intermediate_dir"]); f = int(pc.get("coarse_factor", 10))
    out = inter / "piml" / f"anom_{a.member}_{a.scenario}.nc"
    if out.exists() and not a.overwrite:
        print(f"{out} exists (use --overwrite)"); return 0
    files = {v: inter / f"gcm_{a.member}_{v}_{a.scenario}_regridded.nc" for v in VARS}
    miss = [str(p) for p in files.values() if not p.exists()]
    if miss:
        raise SystemExit("missing input(s):\n  " + "\n  ".join(miss))
    da = {v: FieldSources._load(str(p), v) for v, p in files.items()}
    t = None
    for x in da.values():
        ti = pd.DatetimeIndex(x["time"].values)
        t = ti if t is None else t.intersection(ti)
    lat, lon = da["tas"]["lat"].values, da["tas"]["lon"].values
    H, W = len(lat), len(lon)
    t0 = time.time()
    # pass 1: block means of the whole series (small: T x 20 x 18 per variable)
    B = {}
    for v in VARS:
        parts = []
        for y in sorted(set(t.year)):
            x = da[v].sel(time=t[t.year == y]).values.astype("float64")
            if v == "pr":
                x = np.log1p(np.clip(x, 0, None))
            parts.append(block_means(x, f))
        B[v] = np.concatenate(parts)
        if not np.isfinite(B[v]).all():
            raise SystemExit(f"{v}: non-finite block means ({int((~np.isfinite(B[v])).sum())}); the driver field "
                             "must be defined everywhere")
        print(f"  {v}: block means {B[v].shape} ({time.time() - t0:.0f}s)", flush=True)
    # running climatology and anomaly, per block
    A = {}
    for v in VARS:
        T_, hb, wb = B[v].shape
        s = pd.DataFrame(B[v].reshape(T_, hb * wb), index=t)
        rm = s.rolling(WINDOW, center=True, min_periods=MINP).mean().values.reshape(T_, hb, wb)
        A[v] = ((B[v] - rm) / SCALE[v]).astype("float32")
        print(f"  {v}: anomaly sd {float(A[v].std()):.2f} (scaled), |max| {float(np.abs(A[v]).max()):.1f}", flush=True)
    # pass 2: write block-constant at 0.1 deg, year by year
    tmp = out.with_suffix(".nc.part")
    nc = netCDF4.Dataset(tmp, "w")
    nc.createDimension("time", None); nc.createDimension("lat", H); nc.createDimension("lon", W)
    vt = nc.createVariable("time", "f8", ("time",)); vt.units = "days since 1970-01-01"; vt.calendar = "standard"
    nc.createVariable("lat", "f8", ("lat",))[:] = lat
    nc.createVariable("lon", "f8", ("lon",))[:] = lon
    out_v = {}
    for v in VARS:
        o = nc.createVariable(f"a_{v}", "f4", ("time", "lat", "lon"), zlib=True, complevel=1, chunksizes=(32, H, W))
        o.units = "1"; o.setncattr("anomaly_scale", SCALE[v])
        o.long_name = (f"1-deg block anomaly of {'log1p(pr)' if v == 'pr' else v} from its centred {WINDOW}-day "
                       f"running mean, divided by {SCALE[v]}")
        out_v[v] = o
    nc.source = f"3_inputs/build_block_anomalies.py from gcm_{a.member}_{{{','.join(VARS)}}}_{a.scenario}_regridded.nc"
    nc.coarse_factor = f; nc.window_days = WINDOW; nc.min_periods = MINP
    n = 0
    for y in sorted(set(t.year)):
        sel = np.where(t.year == y)[0]
        vt[n:n + len(sel)] = (t[sel] - pd.Timestamp("1970-01-01")).days.values
        for v in VARS:
            out_v[v][n:n + len(sel)] = expand(A[v][sel], f, H, W)
        n += len(sel)
    nc.close()
    tmp.rename(out)
    print(f"wrote {out} ({n} days, {time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
