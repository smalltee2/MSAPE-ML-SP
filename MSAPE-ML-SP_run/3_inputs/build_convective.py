#!/usr/bin/env python3
"""
Build the Kuo convective rain source (piml/convective.py) for one driver.

    python 3_inputs/build_convective.py --config 4_train/namelist_piml.yaml
    python 3_inputs/build_convective.py --config ... --member mri-esm2-0 --scenario ssp585

Reads the driver's daily uas, vas, huss, tas, psl on the 0.1-deg grid
(<intermediate>/gcm_<member>_<var>_<scenario>_regridded.nc), computes the
source on the 1-deg block grid and writes it block-constant at 0.1 deg:

    <intermediate>/piml/conv_<member>_<scenario>.nc     variable S_kuo [mm/day]

Streamed year by year, so a 2015-2100 scenario never sits in memory.
Needs DAILY vector winds: for MRI-ESM2-0 only monthly uas/vas are held so
far; the daily ones are on ESGF (day table, r1i1p1f1, all three experiments).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from piml.convective import block_kuo  # noqa: E402

VARS = ("uas", "vas", "huss", "tas", "psl")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--member", default=None, help="default: namelist train.member")
    ap.add_argument("--scenario", default=None, help="default: namelist train.scenario")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--surface-pressure", action="store_true",
                    help="v7h: density and RH at the driver's surface pressure (zdrv_<member>.nc) -> conv_<m>_<s>_ps.nc")
    a = ap.parse_args()
    import netCDF4
    import pandas as pd
    import yaml
    from piml.patches import FieldSources
    pc = yaml.safe_load(open(a.config))["piml"]
    inter = Path(pc["intermediate_dir"]); pdir = inter / "piml"
    member = a.member or pc["train"].get("member", pc["models"][0])
    scen = a.scenario or pc["train"]["scenario"]
    f = int(pc.get("coarse_factor", 10))
    out = pdir / f"conv_{member}_{scen}{'_ps' if a.surface_pressure else ''}.nc"
    zdrv = None
    if a.surface_pressure:
        import xarray as xr
        zf = pdir / f"zdrv_{member}.nc"
        if not zf.exists():
            raise SystemExit(f"{zf} missing: run 3_inputs/build_driver_orog.py first")
        zdrv = xr.open_dataset(zf)["z_drv"].values
    if out.exists() and not a.overwrite:
        print(f"{out} exists (use --overwrite)"); return 0
    files = {v: inter / f"gcm_{member}_{v}_{scen}_regridded.nc" for v in VARS}
    miss = [str(p) for p in files.values() if not p.exists()]
    if miss:
        raise SystemExit("missing daily input(s):\n  " + "\n  ".join(miss)
                         + "\n(MRI-ESM2-0: daily uas/vas must be downloaded from ESGF first)")
    da = {v: FieldSources._load(str(p), v) for v, p in files.items()}
    t = None
    for x in da.values():
        ti = pd.DatetimeIndex(x["time"].values)
        t = ti if t is None else t.intersection(ti)
    lat, lon = da["tas"]["lat"].values, da["tas"]["lon"].values
    H, W = len(lat), len(lon)
    tmp = out.with_suffix(".nc.part")
    nc = netCDF4.Dataset(tmp, "w")
    nc.createDimension("time", None); nc.createDimension("lat", H); nc.createDimension("lon", W)
    vt = nc.createVariable("time", "f8", ("time",)); vt.units = "days since 1970-01-01"; vt.calendar = "standard"
    nc.createVariable("lat", "f8", ("lat",))[:] = lat
    nc.createVariable("lon", "f8", ("lon",))[:] = lon
    vs = nc.createVariable("S_kuo", "f4", ("time", "lat", "lon"), zlib=True, complevel=1,
                           chunksizes=(32, H, W))
    vs.units = "mm/day"
    vs.long_name = "Kuo-type convective rain source rho*H*max(-div(qV),0)*g(RH), 1-deg blocks"
    nc.source = (f"piml/convective.py from gcm_{member}_{{uas,vas,huss,tas,psl}}_{scen}_regridded.nc"
                 + (f"; pressure = psl reduced to the driver surface height (zdrv_{member}.nc)" if zdrv is not None else ""))
    nc.coarse_factor = f
    t0 = time.time(); n = 0
    for y in sorted(set(t.year)):
        d = t[t.year == y]
        u, v, q, T, p = (da[k].sel(time=d).values.astype("float32") for k in VARS)
        if zdrv is not None and zdrv.shape != (H, W):
            raise SystemExit(f"zdrv {zdrv.shape} != driver grid {(H, W)}")
        S = block_kuo(u, v, q, T, p, lat, lon, f, z=zdrv)
        vt[n:n + len(d)] = (d - pd.Timestamp("1970-01-01")).days.values
        vs[n:n + len(d)] = S
        n += len(d)
        print(f"  {y}: mean S {float(S.mean()):.2f} mm/day, >0 on {100 * float((S > 0).mean()):.0f}% "
              f"({time.time() - t0:.0f}s)", flush=True)
    nc.close()
    tmp.rename(out)
    print(f"wrote {out} ({n} days, {time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
