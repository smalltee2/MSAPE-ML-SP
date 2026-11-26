#!/usr/bin/env python
"""
Add SMOOTH terrain statics to terrain.nc (Oct 23, v7e: maps without a 1-degree grid signature, Tum).

`elev_anom` and `elev_subgrid_std` in terrain.nc are computed per 1-degree block (piml/terrain.py), so the network's
static inputs carry a block grid and can print it into the output. This adds, next to them:

    elev_ref_s          Gaussian-smoothed elevation over land (sigma cells, nearest-land fill under the sea so the
                        coast is not pulled towards 0 m): a smoothly varying reference surface at ~block scale
    elev_anom_s         elev - elev_ref_s            (same role as elev_anom, no block edges)
    elev_subgrid_std_s  sqrt(G(elev_anom_s^2))        (same role as elev_subgrid_std, no block edges)

Existing variables are left untouched, so every earlier run still finds its channels. The run that uses them lists
them in namelist train.static_channels (recorded in run_stamp.json).

Usage:  python 3_inputs/add_smooth_statics.py --terrain <path/terrain.nc> [--sigma 5]
(backs up to terrain.nc.bak_<date> first; run for the drive copy, the SSD copy and intermediate_test2015/piml)
"""
from __future__ import annotations

import argparse
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.ndimage import distance_transform_edt, gaussian_filter


def smooth_land(x, land, sigma):
    """Gaussian smoothing of a land field: sea cells take the nearest land value first (no zero-pull at coasts),
    then the filter runs over the full grid; returned everywhere (callers mask)."""
    idx = distance_transform_edt(~land, return_distances=False, return_indices=True)
    filled = x[tuple(idx)]
    return gaussian_filter(filled, sigma=sigma, mode="nearest")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--terrain", required=True)
    ap.add_argument("--sigma", type=float, default=5.0, help="cells (0.1 deg); 5 = half a block")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    p = Path(a.terrain)
    ds = xr.open_dataset(p); ds.load(); ds.close()
    if "elev_anom_s" in ds and not a.overwrite:
        print(f"{p}: elev_anom_s already present (use --overwrite)"); return 0
    elev = ds["elev"].values.astype("float64")
    land = np.isfinite(elev) & (ds["land_frac"].values > 0)
    z = np.where(land, elev, 0.0)
    ref = smooth_land(z, land, a.sigma)
    anom = np.where(land, elev - ref, np.nan)
    std = np.sqrt(np.maximum(smooth_land(np.where(land, anom, 0.0) ** 2, land, a.sigma), 0.0))
    std = np.where(land, std, np.nan)
    ref = np.where(land, ref, np.nan)
    bak = p.with_name(p.name + f".bak_{date.today():%Y%m%d}")
    if not bak.exists():
        shutil.copy2(p, bak)
    attrs = {"smooth_statics": f"elev_ref_s = Gaussian(sigma={a.sigma:g} cells) of the land elevation (nearest-land "
                               f"fill under the sea); elev_anom_s = elev - elev_ref_s; elev_subgrid_std_s = "
                               f"sqrt(G(elev_anom_s^2)); 3_inputs/add_smooth_statics.py, {date.today()}"}
    ds["elev_ref_s"] = (("lat", "lon"), ref.astype("float32"), {"units": "m", "long_name": "smooth reference elevation"})
    ds["elev_anom_s"] = (("lat", "lon"), anom.astype("float32"), {"units": "m", "long_name": "elevation anomaly from the smooth reference"})
    ds["elev_subgrid_std_s"] = (("lat", "lon"), std.astype("float32"), {"units": "m", "long_name": "smooth sub-grid elevation spread"})
    ds.attrs.update(attrs)
    tmp = p.with_suffix(".tmp.nc"); ds.to_netcdf(tmp); tmp.rename(p)
    old = ds["elev_anom"].values
    m = land & np.isfinite(old)
    print(f"{p}: added elev_ref_s, elev_anom_s, elev_subgrid_std_s (sigma {a.sigma:g}); "
          f"anom std old {np.nanstd(old[m]):.1f} m, new {np.nanstd(anom[m]):.1f} m; corr {np.corrcoef(old[m], anom[m])[0, 1]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
