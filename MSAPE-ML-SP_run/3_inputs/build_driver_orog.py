#!/usr/bin/env python3
"""
Driver surface height z_drv on the 0.1-deg grid (Oct 25 audit, v7h): the height each driver's near-surface fields are
valid at, regridded EXACTLY like the driver fields themselves, so that driver tas and z_drv belong together cell by cell.

  merra2      PHIS / g of MERRA-2 (inputs/orog/MERRA2_101.const_2d_asm_Nx.00000000.nc4) cropped to the raw download
              grid, coarsened 2x2 like 1_download/download_merra2.py (-> 1.0 x 1.25 deg), then bilinear to 0.1 deg
  <gcm>       CMIP6 fx orog of the daily member/grid (inputs/orog/orog_fx_*), on the stored daily grid, bilinear to 0.1

Check before writing: the same procedure applied to the model's stored native tas (first day of the historical file)
must reproduce intermediate/gcm_<model>_tas_historical_regridded.nc (max |diff| < 1e-3 K); otherwise stop.

Writes <intermediate>/piml/zdrv_<model>.nc (z_drv [m], lat x lon of the regridded files).
Usage (bc-np126):  python 3_inputs/build_driver_orog.py --intermediate <dir> [--models merra2 mri-esm2-0 ...]
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import xarray as xr

NAT = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")) / "inputs" / "cmip6"
ORO = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")) / "inputs" / "orog"
RAW_M2 = Path(__import__("os").environ.get("MSAPE_DATA", "/Volumes/Output_new/MSAPE-ML-SP")) / "inputs" / "merra2_raw" / "merra2_hourly_1981.nc"
G = 9.80665
FX = {"mri-esm2-0": "orog_fx_MRI-ESM2-0_historical_r1i1p1f1_gn.nc", "ec-earth3": "orog_fx_EC-Earth3_historical_r1i1p1f1_gr.nc",
      "access-cm2": "orog_fx_ACCESS-CM2_historical_r1i1p1f1_gn.nc", "cnrm-cm6-1": "orog_fx_CNRM-CM6-1_historical_r1i1p1f2_gr.nc"}


def native_tas(model):
    f = sorted(glob.glob(str(NAT / model / "tas" / ("tas_day_MERRA2_historical_1981.nc" if model == "merra2" else "*historical*.nc"))))[0]
    return xr.open_dataset(f)["tas"].isel(time=0).load()


def coarse_height(model, tas_nat):
    if model == "merra2":
        raw = xr.open_dataset(RAW_M2)
        ph = xr.open_dataset(ORO / "MERRA2_101.const_2d_asm_Nx.00000000.nc4")["PHIS"].isel(time=0)
        ph = ph.sel(lat=raw.lat, lon=raw.lon, method="nearest")
        assert np.allclose(ph.lat, raw.lat) and np.allclose(ph.lon, raw.lon), "PHIS grid != raw MERRA-2 grid"
        z = (ph / G).sortby("lat", ascending=False).coarsen(lat=2, lon=2, boundary="trim").mean()
    else:
        z = xr.open_dataset(ORO / FX[model])["orog"]
        z = z.sel(lat=tas_nat.lat, lon=tas_nat.lon, method="nearest")
    if not (np.allclose(z.lat, tas_nat.lat) and np.allclose(z.lon, tas_nat.lon)):
        raise SystemExit(f"{model}: orography grid does not match the stored daily grid")
    return z.assign_coords(lat=tas_nat.lat, lon=tas_nat.lon)


def to_target(x, ref):
    return x.sortby("lat").interp(lat=ref.lat, lon=ref.lon, method="linear")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intermediate", required=True)
    ap.add_argument("--models", nargs="+", default=["merra2", "mri-esm2-0", "ec-earth3", "access-cm2", "cnrm-cm6-1"])
    a = ap.parse_args()
    inter = Path(a.intermediate)
    for m in a.models:
        ref = xr.open_dataset(inter / f"gcm_{m}_tas_historical_regridded.nc")
        latn = "lat" if "lat" in ref.dims else "latitude"; lonn = "lon" if "lon" in ref.dims else "longitude"
        ref = ref.rename({latn: "lat", lonn: "lon"})
        tn = native_tas(m)
        chk = to_target(tn, ref).values
        d = float(np.nanmax(np.abs(chk - ref["tas"].isel(time=0).values)))
        if not d < 1e-3:
            raise SystemExit(f"{m}: own-procedure tas differs from the regridded file by {d:.3g} K - stop")
        z = to_target(coarse_height(m, tn), ref)
        out = inter / "piml" / f"zdrv_{m}.nc"
        xr.Dataset({"z_drv": (("lat", "lon"), z.values.astype("float32"),
                              {"units": "m", "long_name": f"surface height of the {m} driver, regridded like its fields"})},
                   coords={"lat": ref.lat.values, "lon": ref.lon.values},
                   attrs={"script": "3_inputs/build_driver_orog.py", "regrid_check_max_abs_K": d}).to_netcdf(out)
        print(f"{m}: regrid check {d:.2e} K; z_drv {np.nanmin(z):.0f}..{np.nanmax(z):.0f} m -> {out}")


if __name__ == "__main__":
    raise SystemExit(main())
