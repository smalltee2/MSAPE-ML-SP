#!/usr/bin/env python3
"""
Anchor a downscaled GCM's 1-deg block climatology to the model's own
MERRA-2-driven climatology (block-scale delta method).

WHY. The runs were trained in perfect prognosis on MERRA-2: their block-scale
corrections (b_T, b_P and the CNN's equivalent) undo MERRA-2's biases. Driven
by a GCM with different biases they over- or under-correct - MRI-ESM2-0
historical came out 0.6-0.7 K cold and 7-11 % wet (6_apply/validate_gcm.py,
Oct 6) although its sub-grid structure and rain distribution were right.
The GCM's bias lives at the scale of its own grid, so it is removed there and
only there: for every 1-deg block and calendar month

    T_anchored = T + [ clim_MERRA2-driven(block, month) - clim_GCM-driven,hist(block, month) ]
    P_anchored = P *   clim_MERRA2-driven(block, month) / clim_GCM-driven,hist(block, month)

(tas, tasmax, tasmin additive, each with its own shift; pr and pr_stoch
multiplicative, ratio clipped to [1/max_ratio, max_ratio]). The two
climatologies are the SAME trained run applied to the two drivers over the
same years, so the shift is exactly "what this run says about MERRA-2 minus
what it says about the GCM" - the GCM's day-to-day and year-to-year
variability, the sub-grid pattern and the daily rain distribution are
untouched. Applied with the HISTORICAL shift to every scenario it is the
delta / change-factor construction (piml.network.delta_block_targets): the
GCM's climate-change signal in the block means is preserved exactly.
Ordering tasmin <= tas <= tasmax is re-imposed after the shifts (the three
shifts differ by a few tenths of a kelvin; the fraction of cell-days clipped
is reported and written to the file attributes).

    python 6_apply/anchor_blocks.py --config 4_train/namelist_piml.yaml --model mri-esm2-0 --scenario historical
    python 6_apply/anchor_blocks.py --config ... --model mri-esm2-0 --scenario ssp585     # same historical shift

Needs <downscaled>/merra2_historical/<run>/ (apply_piml.py --model merra2)
and <downscaled>/<model>_historical/<run>/. Writes
<downscaled>/<model>_<scenario>_anchored/<run>/msape_<model>_<scenario>_<run>_<year>.nc
and the shift fields to <downscaled>/anchor_<model>_<run>.nc.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
log = logging.getLogger("anchor_blocks")
TVARS = ("tas", "tasmax", "tasmin")
MIN_P = 0.1          # mm/day floor on the ratio's denominator / numerator


def _nc(d):
    """*.nc files of a folder, ignoring macOS AppleDouble sidecars (._*) and partial .tmp.nc writes."""
    return sorted(p for p in d.glob("*.nc") if not p.name.startswith("._") and not p.name.endswith(".tmp.nc"))



def block_sum(x, m, f):
    """(T,H,W) daily fields -> per-block sums over valid land cells and counts."""
    H, W = x.shape[-2:]
    ok = m[None] & np.isfinite(x)
    xs = np.where(ok, x, 0.0).astype(np.float64).reshape(x.shape[0], H // f, f, W // f, f).sum((0, 2, 4))
    n = ok.reshape(x.shape[0], H // f, f, W // f, f).sum((0, 2, 4))
    return xs, n


def expand(b, f):
    return np.repeat(np.repeat(b, f, 0), f, 1)


def climatology(files, mask, f, years, model, scen, run):
    """Monthly block climatology (12, h, w) of tas, tasmax, tasmin, pr over `years`."""
    import pandas as pd
    import xarray as xr
    H, W = mask.shape
    h, w = H // f, W // f
    S = {v: np.zeros((12, h, w)) for v in TVARS + ("pr",)}
    N = {v: np.zeros((12, h, w)) for v in TVARS + ("pr",)}
    for yr in years:
        with xr.open_dataset(files(yr)) as ds:
            month = pd.DatetimeIndex(ds["time"].values).month.values - 1
            for v in S:
                x = ds[v].values[..., :H, :W]
                for mm in np.unique(month):
                    s, n = block_sum(x[month == mm], mask, f)
                    S[v][mm] += s; N[v][mm] += n
    with np.errstate(invalid="ignore", divide="ignore"):
        return {v: np.where(N[v] > 0, S[v] / np.maximum(N[v], 1), np.nan) for v in S}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--scenario", default="historical")
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--clim-years", nargs=2, type=int, default=(1981, 2014), metavar=("FIRST", "LAST"),
                    help="years of the two historical climatologies the shift is built from")
    ap.add_argument("--max-ratio", type=float, default=3.0)
    ap.add_argument("--out-dir", default=None, help="default <output_dir>/downscaled")
    ap.add_argument("--ref-model", default="merra2", help="driver the runs were trained on")
    ap.add_argument("--ref-suffix", default="",
                    help="reference folder <ref-model>_historical<suffix>, e.g. _mspr2 (apply_piml.py --map-sigma-pr 2 "
                         "--out-suffix _mspr2); its map_sigma_pr attribute must equal the GCM run's (Oct 30)")
    ap.add_argument("--smooth-sigma", type=float, default=0.0,
                    help="with --smooth: Gaussian blur (cells) of the interpolated factors (v7e: 3)")
    ap.add_argument("--smooth", action="store_true",
                    help="interpolate the block factors smoothly between block centres (Oct 22); output "
                         "<model>_<scenario>[_variant]_anchored_smooth")
    ap.add_argument("--variant", default="", help="product variant, e.g. 'frozen' (apply_piml.py --frozen): "
                    "reads <model>_<scenario>_<variant>/ and <model>_historical_<variant>/, writes "
                    "<model>_<scenario>_<variant>_anchored/; the reference stays <ref-model>_historical/")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import netCDF4
    import xarray as xr
    import yaml
    from piml.patches import FieldSources

    pc = yaml.safe_load(open(a.config))["piml"]
    inter = Path(pc["intermediate_dir"]); f = int(pc.get("coarse_factor", 10))
    root = Path(a.out_dir) if a.out_dir else Path(pc["output_dir"]) / "downscaled"
    vs = f"_{a.variant}" if a.variant else ""
    ref_dir, hist_dir, src_dir = (root / f"{a.ref_model}_historical{a.ref_suffix}", root / f"{a.model}_historical{vs}",
                                  root / f"{a.model}_{a.scenario}{vs}")
    out_dir = root / f"{a.model}_{a.scenario}{vs}_anchored{'_smooth' if a.smooth else ''}"
    runs = sorted(d.name for d in src_dir.iterdir() if d.is_dir() and _nc(d))
    if a.arms:
        runs = [r for r in runs if r in a.arms]
    for r in runs:
        if (root / f"anchor_{a.model}{vs}_{r}.nc").exists():
            continue                        # shift cached: the climatology files are not needed
        for d in (ref_dir / r, hist_dir / r):
            if not _nc(d):
                log.error("no files in %s (apply_piml.py first)", d); return 1
    terrain = xr.open_dataset(inter / "piml" / "terrain.nc")
    obs = FieldSources(target_files={v: str(inter / f"obs_{v}_regridded.nc") for v in TVARS + ("pr",)},
                       predictor_files={}, terrain=terrain).open()
    lat, lon = terrain["lat"].values, terrain["lon"].values
    H, W = (len(lat) // f) * f, (len(lon) // f) * f
    mask = ((terrain["land_frac"].values > 0) & obs.target_mask())[:H, :W]
    cy = list(range(a.clim_years[0], a.clim_years[1] + 1))
    t0 = time.time()

    def shift_id(r):
        """Oct 25 (audit): what a cached shift was built from - the run's training stamp, the reference model, the
        climatology years and the ratio cap. A cached shift or an anchored file with another id is stale."""
        import json
        stp = Path(pc["output_dir"]) / f"merra2_{r}" / "run_stamp.json"
        created = json.load(open(stp)).get("created", "?") if stp.exists() else "?"
        return (f"{r}|stamp {created}|ref {a.ref_model}|clim {cy[0]}-{cy[-1]}|cap {a.max_ratio:g}"
                + (f"|ref dir {a.ref_model}_historical{a.ref_suffix}" if a.ref_suffix else ""))
    for r in runs:
        ref_f = lambda y, r=r: ref_dir / r / f"msape_{a.ref_model}_historical_{r}_{y}.nc"
        hist_f = lambda y, r=r: hist_dir / r / f"msape_{a.model}_historical_{r}_{y}.nc"
        shift_file = root / f"anchor_{a.model}{vs}_{r}.nc"
        miss = [str(p) for p in [ref_f(y) for y in cy] + [hist_f(y) for y in cy] if not p.exists()]
        if miss and not shift_file.exists():
            log.error("%s: %d climatology file(s) missing, first %s", r, len(miss), miss[0]); return 1
        sid = shift_id(r)
        # Oct 30: reference and GCM run must use the same rain-table blur (map_sigma_pr), else the shift mixes two models
        msp = {}
        for lab, fp in (("reference", ref_f(cy[0])), ("GCM historical", hist_f(cy[0])), ("GCM " + a.scenario, None)):
            fp = fp or next(iter(sorted((src_dir / r).glob(f"msape_{a.model}_{a.scenario}_{r}_*.nc"))), None)
            if fp is not None and fp.exists():
                with xr.open_dataset(fp) as ds:
                    msp[lab] = ds.attrs.get("map_sigma_pr", "none")
        if len(set(msp.values())) > 1:
            log.error("%s: map_sigma_pr differs between inputs %s - re-apply with one setting", r, msp); return 1
        if shift_file.exists():
            with xr.open_dataset(shift_file) as ds:
                dT = {v: ds[f"shift_{v}"].values for v in TVARS}
                rP = ds["ratio_pr"].values
                old = ds.attrs.get("shift_id")
            if old is not None and old != sid:
                log.error("%s: cached %s was built from [%s], this call needs [%s] - stale; remove it to rebuild",
                          r, shift_file.name, old, sid); return 1
            if old is None:
                log.warning("%s: cached %s predates the shift_id check (Oct 25) - cannot verify it is current", r, shift_file.name)
            log.info("%s: shift fields cached (%s)", r, shift_file.name)
        else:
            log.info("%s: climatologies %d-%d from %s and %s", r, cy[0], cy[-1], ref_dir.name, hist_dir.name)
            cref = climatology(ref_f, mask, f, cy, a.ref_model, "historical", r)
            chist = climatology(hist_f, mask, f, cy, a.model, "historical", r)
            dT = {v: np.nan_to_num(cref[v] - chist[v], nan=0.0) for v in TVARS}
            with np.errstate(invalid="ignore", divide="ignore"):
                rP = np.maximum(cref["pr"], MIN_P) / np.maximum(chist["pr"], MIN_P)
            rP = np.clip(np.nan_to_num(rP, nan=1.0), 1.0 / a.max_ratio, a.max_ratio)
            xr.Dataset({**{f"shift_{v}": (("month", "blat", "blon"), dT[v].astype("float32")) for v in TVARS},
                        "ratio_pr": (("month", "blat", "blon"), rP.astype("float32")),
                        **{f"clim_{a.ref_model}_{v}": (("month", "blat", "blon"), cref[v].astype("float32")) for v in cref},
                        **{f"clim_{a.model}_hist_{v}": (("month", "blat", "blon"), chist[v].astype("float32")) for v in chist}},
                       coords={"month": np.arange(1, 13), "blat": lat[:H].reshape(-1, f).mean(1), "blon": lon[:W].reshape(-1, f).mean(1)},
                       attrs={"shift_id": sid,
                              "description": f"block-scale delta of run {r}: {a.ref_model}-driven minus {a.model}-driven "
                                             f"historical monthly climatology, {cy[0]}-{cy[-1]}; T additive, pr ratio "
                                             f"clipped to [1/{a.max_ratio}, {a.max_ratio}]"}).to_netcdf(shift_file)
            lm = mask.reshape(H // f, f, W // f, f).any((1, 3))
            log.info("   shift tas %+.2f K (p5 %+.2f, p95 %+.2f), tasmax %+.2f, tasmin %+.2f; pr ratio median %.2f "
                     "(p5 %.2f, p95 %.2f), %.1f%% of block-months at the cap",
                     np.nanmean(dT["tas"][:, lm]), *np.nanpercentile(dT["tas"][:, lm], [5, 95]),
                     np.nanmean(dT["tasmax"][:, lm]), np.nanmean(dT["tasmin"][:, lm]),
                     np.nanmedian(rP[:, lm]), *np.nanpercentile(rP[:, lm], [5, 95]),
                     100 * np.mean((rP[:, lm] <= 1 / a.max_ratio + 1e-6) | (rP[:, lm] >= a.max_ratio - 1e-6)))
        if a.smooth:
            # Oct 22 (Tum, option 1): the same block x month factors, interpolated bilinearly between block centres
            # (rain in log space; land blocks only; 6_apply/smooth_anchor.py) instead of constant per block
            sys.path.insert(0, str(ROOT / "6_apply"))
            from smooth_anchor import smooth_field
            blat_c = lat[:H].reshape(-1, f).mean(1); blon_c = lon[:W].reshape(-1, f).mean(1)
            valid_b = mask.reshape(H // f, f, W // f, f).any((1, 3))
            dTs = {v: np.stack([smooth_field(dT[v][k], valid_b, blat_c, blon_c, lat[:H], lon[:W], sigma=a.smooth_sigma)
                                for k in range(12)]) for v in TVARS}
            rPs = np.stack([smooth_field(rP[k], valid_b, blat_c, blon_c, lat[:H], lon[:W], log_space=True,
                                         sigma=a.smooth_sigma) for k in range(12)])
        # ---- apply to every year of the scenario
        files = _nc(src_dir / r)
        oid = f"{sid}|smooth {bool(a.smooth)} sigma {a.smooth_sigma:g}" if a.smooth else sid   # identity of an anchored file
        (out_dir / r).mkdir(parents=True, exist_ok=True)
        n_clip = n_land = 0
        for p in files:
            out = out_dir / r / p.name
            if out.exists():
                with netCDF4.Dataset(out) as o_:
                    old = getattr(o_, "anchor_shift_id", None)
                if old is not None and old != oid:
                    log.error("%s exists but was anchored with [%s], not [%s] - stale; remove it", out, old, oid); return 1
                continue
            with netCDF4.Dataset(p) as src:
                src.set_auto_mask(False)                 # NaN is the fill value; keep it as NaN
                month = np.array([d.month for d in netCDF4.num2date(src["time"][:], src["time"].units,
                                                                     getattr(src["time"], "calendar", "standard"))]) - 1
                tmp = out.with_suffix(".tmp.nc")
                with netCDF4.Dataset(tmp, "w") as dst:
                    for name, dim in src.dimensions.items():
                        dst.createDimension(name, None if dim.isunlimited() else len(dim))
                    for name in ("time", "lat", "lon"):
                        v = src[name]; o = dst.createVariable(name, v.dtype, v.dimensions)
                        o.setncatts({k: v.getncattr(k) for k in v.ncattrs()}); o[:] = v[:]
                    fields = {k: np.array(src[k][:], dtype="float32") for k in src.variables
                              if k not in ("time", "lat", "lon")}
                    for v in TVARS:
                        add = dTs[v][month] if a.smooth else np.stack([expand(dT[v][mm], f) for mm in month])
                        fields[v] = fields[v] + add.astype("float32")
                    ratio = rPs[month] if a.smooth else np.stack([expand(rP[mm], f) for mm in month])
                    for v in ("pr", "pr_stoch"):
                        if v in fields:
                            fields[v] = fields[v] * ratio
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
                        o[:] = arr
                    dst.setncatts({k: src.getncattr(k) for k in src.ncattrs()})
                    dst.setncatts({"anchoring": f"block-scale delta to the {a.ref_model}-driven climatology "
                                                f"{cy[0]}-{cy[-1]} ({shift_file.name}); T additive, pr multiplicative "
                                                f"(ratio clipped [1/{a.max_ratio}, {a.max_ratio}]); ordering re-imposed"
                                                + ("; factors interpolated bilinearly between block centres "
                                                   "(smooth anchoring, rain in log space"
                                                   + (f", Gaussian sigma {a.smooth_sigma:g} cells" if a.smooth_sigma else "") + ")"
                                                   if a.smooth else ""),
                                   "anchoring_ordering_clipped_frac": float(n_clip / max(n_land, 1)),
                                   "anchor_shift_id": oid})
                tmp.rename(out)
        log.info("%s: %d file(s) -> %s; ordering clipped on %.4f%% of land cell-days (%.0fs)",
                 r, len(files), out_dir / r, 100 * n_clip / max(n_land, 1), time.time() - t0)
    log.info("done: %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
