#!/usr/bin/env python
"""
Smooth anchoring (Oct 22, Tum: option 1 against the 1-degree block edges in the maps).

The anchoring (6_apply/anchor_blocks.py) adds one temperature shift and multiplies by one rain factor per 1-degree
block and calendar month, constant inside the block, so neighbouring blocks step against each other (block-edge
ratio of the 1981-2014 mean rain 3.55 for the v7c hybrid and 2.02 for the CNN, vs 1.05 in CHIRPS; diag_blockiness).
Here the SAME block x month factors are interpolated smoothly between block centres (bilinear; rain factor in log
space; cells beyond the outer centres take the nearest centre's value; blocks without land are filled from the
nearest land block first, so the sea does not pull coastal values to zero). Each anchored file is converted
without the raw fields, which were deleted after validation:

    T_smooth  = T_anchored  - shift_block + shift_smooth        (tas, tasmax, tasmin, each its own shift)
    P_smooth  = P_anchored  / ratio_block * ratio_smooth        (pr, pr_stoch)

which is exact for rain and for temperature except on the cell-days where anchor_blocks re-imposed the ordering
(reported in each file's anchoring_ordering_clipped_frac; ordering is re-imposed again here). Block means of the
factors change slightly (reported per run as the rms difference of block means, smooth vs block).

Usage (PIML folder, piml env):
  python 6_apply/smooth_anchor.py --model mri-esm2-0 --runs <run ...> [--scenarios historical ssp245 ssp585] [--workers 6]
Writes <downscaled>/<model>_<scenario>_anchored_smooth/<run>/ (same file names) and
<downscaled>/anchor_smooth_<model>_<run>.nc (the smooth factor fields, for the record).
"""
from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

log = logging.getLogger("smooth_anchor")
DS = Path(__import__("os").environ.get("MSAPE_RUNS", "/Volumes/Output_new/MSAPE-ML-SP/output_msape/piml_runs")) / "downscaled"
TVARS = ("tas", "tasmax", "tasmin")
F = 10


def fill_nearest(a, valid):
    from scipy.ndimage import distance_transform_edt
    if valid.all():
        return a
    idx = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def smooth_field(block, valid, blat, blon, lat, lon, log_space=False, sigma=0.0):
    """(nb_lat, nb_lon) block values -> (H, W) bilinear between block centres, nearest beyond the outer centres."""
    from scipy.interpolate import RegularGridInterpolator
    b = np.log(block) if log_space else block
    b = fill_nearest(b, valid)
    it = RegularGridInterpolator((blat, blon), b, method="linear")
    la = np.clip(lat, blat.min(), blat.max()); lo = np.clip(lon, blon.min(), blon.max())
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    out = it(np.stack([LA.ravel(), LO.ravel()], -1)).reshape(len(lat), len(lon))
    if sigma > 0:                           # v7e (Oct 23): Gaussian blur removes the bilinear kinks at block centres
        from scipy.ndimage import gaussian_filter
        out = gaussian_filter(out, sigma=sigma, mode="nearest")
    return np.exp(out) if log_space else out


def expand(b):
    return np.repeat(np.repeat(b, F, 0), F, 1)


def one(job):
    import netCDF4
    import xarray as xr
    model, run, scen = job
    src_dir = DS / f"{model}_{scen}_anchored" / run
    out_dir = DS / f"{model}_{scen}_anchored_smooth" / run
    out_dir.mkdir(parents=True, exist_ok=True)
    with xr.open_dataset(DS / f"anchor_{model}_{run}.nc") as d:
        blat, blon = d.blat.values, d.blon.values
        dT = {v: d[f"shift_{v}"].values.astype("float64") for v in TVARS}
        rP = d["ratio_pr"].values.astype("float64")
        cl = d[f"clim_merra2_tas"].values
    files = sorted(p for p in src_dir.glob("*.nc") if not p.name.startswith("._") and not p.name.endswith(".tmp.nc"))
    with netCDF4.Dataset(files[0]) as s0:
        lat, lon = s0["lat"][:], s0["lon"][:]
    valid = np.isfinite(cl).all(0) & (np.nanmax(np.abs(cl), 0) > 0)       # blocks with land data
    sm = {v: np.stack([smooth_field(dT[v][k], valid, blat, blon, lat, lon) for k in range(12)]) for v in TVARS}
    smr = np.stack([smooth_field(rP[k], valid, blat, blon, lat, lon, log_space=True) for k in range(12)])
    # block means of the smooth factors vs the block factors (land blocks)
    bm = lambda x: x.reshape(12, len(blat), F, len(blon), F).mean((2, 4))
    rms_T = float(np.sqrt(np.mean((bm(sm["tas"]) - dT["tas"])[:, valid] ** 2)))
    rms_P = float(np.sqrt(np.mean((np.log(bm(smr)) - np.log(rP))[:, valid] ** 2)))
    n_clip = n_land = 0; done = 0
    for p in files:
        out = out_dir / p.name
        if out.exists():
            continue
        with netCDF4.Dataset(p) as src:
            src.set_auto_mask(False)
            month = np.array([t.month for t in netCDF4.num2date(src["time"][:], src["time"].units,
                                                                getattr(src["time"], "calendar", "standard"))]) - 1
            tmp = out.with_suffix(".tmp.nc")
            with netCDF4.Dataset(tmp, "w") as dst:
                for name, dim in src.dimensions.items():
                    dst.createDimension(name, None if dim.isunlimited() else len(dim))
                for name in ("time", "lat", "lon"):
                    v = src[name]; o = dst.createVariable(name, v.dtype, v.dimensions)
                    o.setncatts({k: v.getncattr(k) for k in v.ncattrs()}); o[:] = v[:]
                fields = {k: np.array(src[k][:], dtype="float64") for k in src.variables if k not in ("time", "lat", "lon")}
                for v in TVARS:
                    fields[v] = fields[v] - np.stack([expand(dT[v][m]) for m in month]) + sm[v][month]
                fac = smr[month] / np.stack([expand(rP[m]) for m in month])
                for v in ("pr", "pr_stoch"):
                    if v in fields:
                        fields[v] = fields[v] * fac
                land = np.isfinite(fields["tas"])
                hi = land & (fields["tasmax"] < fields["tas"]); lo = land & (fields["tasmin"] > fields["tas"])
                n_clip += int(hi.sum() + lo.sum()); n_land += int(land.sum())
                fields["tasmax"] = np.where(hi, fields["tas"], fields["tasmax"])
                fields["tasmin"] = np.where(lo, fields["tas"], fields["tasmin"])
                for k, arr in fields.items():
                    v = src[k]
                    o = dst.createVariable(k, "f4", v.dimensions, zlib=True, complevel=4,
                                           chunksizes=v.chunking() if v.chunking() != "contiguous" else None,
                                           fill_value=np.float32(np.nan))
                    o.setncatts({kk: v.getncattr(kk) for kk in v.ncattrs() if kk != "_FillValue"})
                    o[:] = arr.astype("float32")
                dst.setncatts({k: src.getncattr(k) for k in src.ncattrs()})
                dst.setncatts({"anchoring": src.getncattr("anchoring") + "; then SMOOTHED: block factors interpolated "
                               "bilinearly between block centres (rain in log space), 6_apply/smooth_anchor.py",
                               "smooth_anchor_ordering_clipped_frac": float(hi.sum() + lo.sum()) / max(int(land.sum()), 1)})
            tmp.rename(out); done += 1
    return model, run, scen, done, rms_T, rms_P, n_clip / max(n_land, 1), sm, smr, blat, blon, lat, lon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--scenarios", nargs="+", default=["historical", "ssp245", "ssp585"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import xarray as xr
    t0 = time.time()
    jobs = [(a.model, r, s) for r in a.runs for s in a.scenarios]
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(one, j) for j in jobs]):
            model, run, scen, done, rT, rP, clip, sm, smr, blat, blon, lat, lon = f.result()
            log.info("%s %s %s: %d file(s); block-mean rms change of the factors: tas %.3f K, pr %.1f %%; "
                     "ordering re-clipped on %.4f %% of land cell-days (%.0fs)",
                     run, scen, model, done, rT, 100 * (np.exp(rP) - 1), 100 * clip, time.time() - t0)
            fn = DS / f"anchor_smooth_{model}_{run}.nc"
            if not fn.exists():
                xr.Dataset({**{f"shift_{v}": (("month", "lat", "lon"), sm[v].astype("float32")) for v in TVARS},
                            "ratio_pr": (("month", "lat", "lon"), smr.astype("float32"))},
                           coords={"month": np.arange(1, 13), "lat": lat, "lon": lon},
                           attrs={"description": f"smooth anchoring factors of run {run} (6_apply/smooth_anchor.py)"}
                           ).to_netcdf(fn)
    log.info("done (%.0fs)", time.time() - t0)


if __name__ == "__main__":
    main()
