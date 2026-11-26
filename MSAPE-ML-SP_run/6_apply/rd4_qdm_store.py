"""
Rain-tail task, Gate B (Nov 5): apply rd4's wet-day amount QDM (piml/raintail.py, factors raintail_qdm.npz fitted on
MERRA-2 1981-2009, unchanged, no retuning on the GCM) to the ANCHORED stochastic rain of a GCM, one analysis window at a
time, and write the adjusted draw to the store read by piml/stochqdm.py:

    <downscaled>/<model>_<scen>_<variant>_qdm<store>/<run>/pr_stoch_<model>_<scen>_<run>_<year>.nc

Windows (Tum, Nov 5):
    val   historical 1981-2014 (one window; historical validation)
    proj  historical 1995-2014 (reference), ssp585 2041-2060 and 2081-2100, ssp245 2081-2100 (Tables 8, 10 periods)
Within a window each wet draw (>= 1 mm) takes its non-exceedance among the window's wet draws of its cell and 3-month
season; the period mean of the adjusted draw per cell x month equals that of the anchored deterministic rain pr (as in
5_evaluate/evaluate_piml.py on MERRA-2). Cells: the factor cells of the run plus the scored land cells (land_frac > 0
and CHIRPS/AgERA5 mask, as validate_gcm.py); scored cells without factors get f = 1 (mean constraint only), as in the
MERRA-2 evaluation. Other cells keep the anchored draw.
Checks per run and window (logged, the script stops if one fails): wet-day occurrence unchanged; cell x month mean equal
to the anchored pr to 1e-3 relative where attainable,
1e-2 land mean overall (Nov 6; see the check).
Resumable: a year file is skipped if it exists and carries the same source run_created / anchor_shift_id / window.
Nov 15 (A8 = rd8, quantile anchoring; piml/quantanchor.py): with --qanchor the run's quantile anchor g
(<downscaled>/qanchor_<model>_<run><tag>.npz, 6_apply/fit_quantile_anchor.py) is added to the QDM log factor and the
store is named <store>_qa<tag> (rd7's stores are not touched). Stores splita / splitb = historical 1981-1997 / 1998-2014
for the split-sample test of the anchor.
Env piml.  python 6_apply/rd4_qdm_store.py --config 4_train/namelist_piml.yaml --model mri-esm2-0 --store val --workers 3
"""
from __future__ import annotations

import argparse
import gc
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
log = logging.getLogger("rd4_qdm_store")
WINDOWS = {"val": [("historical", 1981, 2014)],
           "proj": [("historical", 1995, 2014), ("ssp585", 2041, 2060), ("ssp585", 2081, 2100), ("ssp245", 2081, 2100)],
           "splita": [("historical", 1981, 1997)], "splitb": [("historical", 1998, 2014)],
           # Nov 16 (Stage 3, GCMs without SSP2-4.5): the windows of projections_<gcm>_anchored_smooth_v7i
           "proj585": [("historical", 1995, 2014), ("ssp585", 2021, 2040), ("ssp585", 2041, 2060), ("ssp585", 2081, 2100)]}


def job(j):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import netCDF4
    import xarray as xr
    from piml.raintail import apply_wet_qdm
    from piml.stochqdm import StochQDM
    run, scen, y0, y1 = j["run"], j["scen"], j["y0"], j["y1"]
    src = Path(j["src"]) / run
    q = StochQDM(j["root"], j["runs_root"], j["store"])
    yrs = list(range(y0, y1 + 1))
    files = [src / f"msape_{j['model']}_{scen}_{run}_{y}.nc" for y in yrs]
    miss = [str(f) for f in files if not f.exists()]
    if miss:
        raise SystemExit(f"!! {run} {scen}: {len(miss)} anchored file(s) missing, first {miss[0]}")
    win = f"{scen} {y0}-{y1}"
    with xr.open_dataset(files[0]) as ds:
        ident = {k: str(ds.attrs.get(k, "")) for k in ("run_created", "anchor_shift_id")}
    outs = [q.path(j["model"], scen, j["variant"], run, y) for y in yrs]
    qa_id = ""
    if j.get("qanchor"):
        qa = np.load(Path(j["root"]) / j["qanchor"])
        hist = Path(j["root"]) / f"{j['model']}_historical_{j['variant']}" / run / f"msape_{j['model']}_historical_{run}_1981.nc"
        with netCDF4.Dataset(hist) as d:        # the anchor must come from this run's current anchored historical files
            for k in ("run_created", "anchor_shift_id"):
                if str(qa[f"source_{k}"]) != str(getattr(d, k, "")):
                    raise SystemExit(f"!! {j['qanchor']}: fitted on {k} [{qa[f'source_{k}']}], historical files have [{getattr(d, k, '')}]")
        if str(qa["source_run_created"]) != ident["run_created"]:
            raise SystemExit(f"!! {j['qanchor']}: run_created differs from the {scen} files")
        qa_id = f"{j['qanchor']} created {qa['created']} fit {int(qa['fit_years'][0])}-{int(qa['fit_years'][1])}"
    done = 0
    for o in outs:
        if o.exists():
            with netCDF4.Dataset(o) as d:
                if (all(str(getattr(d, f"source_{k}", "")) == v for k, v in ident.items()) and getattr(d, "qdm_window", "") == win
                        and str(getattr(d, "qanchor", "")) == qa_id):
                    done += 1
    if done == len(outs):
        return {"run": run, "window": win, "skipped": True}
    t0 = time.time()
    z = np.load(Path(j["runs_root"]) / f"merra2_{run}" / "raintail_qdm.npz")
    H, W = (int(g) for g in z["grid"])
    cells = np.union1d(z["idx"], np.load(j["mask_file"]))
    pos = np.searchsorted(z["idx"], cells)
    have = (pos < z["idx"].size) & (z["idx"][np.minimum(pos, z["idx"].size - 1)] == cells)
    zlf = z["lf"]
    if j.get("qanchor"):
        if not np.array_equal(qa["idx"], z["idx"]) or qa["g"].shape != zlf.shape:
            raise SystemExit(f"!! {j['qanchor']}: cells differ from raintail_qdm.npz")
        zlf = zlf + qa["g"]
    lf = np.zeros((12, zlf.shape[1], cells.size), "float32"); lf[:, :, have] = zlf[:, :, pos[have]]
    del z, zlf
    S, P, M, nT = [], [], [], []
    for f in files:
        with netCDF4.Dataset(f) as d:
            d.set_auto_mask(False)
            t = d["time"]
            mo = np.array([x.month for x in netCDF4.num2date(t[:], t.units, getattr(t, "calendar", "standard"))]) - 1
            for v, L in (("pr_stoch", S), ("pr", P)):
                a = np.asarray(d[v][:, :H, :W], dtype="float32")
                L.append(a.reshape(a.shape[0], -1)[:, cells]); del a
        M.append(mo); nT.append(mo.size)
    S = np.concatenate(S); P = np.concatenate(P); M = np.concatenate(M)
    X = apply_wet_qdm(S, P, M, lf)
    # checks: occurrence unchanged; cell x month window mean = anchored deterministic mean
    okS = np.isfinite(S)
    if not np.array_equal(okS & (S >= 1.0), np.isfinite(X) & (X >= 1.0)):
        raise SystemExit(f"!! {run} {win}: wet-day occurrence changed by the QDM")
    # Nov 6: where the sub-1-mm part of the draw alone exceeds the pr total (or no wet draw), the occurrence-preserving
    # scale cannot reach the mean (apply_wet_qdm clips s at 0; first seen MRI rd4 January, 2108 cells, land mean +2.9e-3).
    # Attainable cells must match to 1e-3; the unattainable rest is reported and only stops the run above 1e-2 land mean.
    worst = worst_att = 0.0; n_unatt = 0
    for m in range(12):
        s = M == m
        ok = okS[s] & np.isfinite(P[s])
        xs = np.where(ok, X[s], 0); ps = np.where(ok, P[s], 0)
        low = np.where(ok, np.minimum(X[s], 1.0), 0).sum(0)
        att = ((ok & (S[s] >= 1.0)).sum(0) > 0) & (ps.sum(0) >= low)
        worst = max(worst, abs(xs.sum() / ps.sum() - 1))
        if ps[:, att].sum() > 0:
            worst_att = max(worst_att, abs(xs[:, att].sum() / ps[:, att].sum() - 1))
        n_unatt = max(n_unatt, int(((ps.sum(0) > 0) & ~att).sum()))
    if worst_att > 1e-3:
        raise SystemExit(f"!! {run} {win}: adjusted draw differs from pr by {worst_att:.2e} where the mean is attainable")
    if worst > 1e-2:
        raise SystemExit(f"!! {run} {win}: land mean of adjusted draw differs from pr by {worst:.2e} (unattainable cells)")
    n_s = float(np.nanmean(np.where(okS & (S >= 1), S, np.nan))); n_x = float(np.nanmean(np.where(okS & (X >= 1), X, np.nan)))
    del S, P; gc.collect()
    i0 = 0
    for y, f, o, n in zip(yrs, files, outs, nT):
        o.parent.mkdir(parents=True, exist_ok=True)
        with xr.open_dataset(f) as ds:
            full = np.asarray(ds["pr_stoch"].values, dtype="float32")
            coords = {"time": ds["time"].values, "lat": ds["lat"].values, "lon": ds["lon"].values}
            at = dict(ds["pr_stoch"].attrs)
        sub = full[:, :H, :W].reshape(n, -1)
        sub[:, cells] = X[i0:i0 + n]
        full[:, :H, :W] = sub.reshape(n, H, W)
        i0 += n
        tmp = o.with_suffix(".tmp.nc")
        xr.Dataset({"pr_stoch": (("time", "lat", "lon"), full, at)}, coords=coords,
                   attrs={"qdm_window": win, "qdm_store": j["store"], "qdm_file": f"merra2_{run}/raintail_qdm.npz",
                          "qdm_module": "piml/raintail.py apply_wet_qdm", "script": "6_apply/rd4_qdm_store.py",
                          "source_file": f.name, "qanchor": qa_id, **{f"source_{k}": v for k, v in ident.items()},
                          "note": "rd4 wet-day amount QDM of the anchored draw over the window; window mean = anchored pr"}
                   ).to_netcdf(tmp, encoding={"pr_stoch": {"zlib": True, "complevel": 4, "dtype": "float32",
                                                           "chunksizes": (1, full.shape[1], full.shape[2])}})
        os.replace(tmp, o)
    return {"run": run, "window": win, "skipped": False, "cells": int(cells.size), "with_factor": int(have.sum()),
            "wet_mean_before": n_s, "wet_mean_after": n_x, "max_month_mean_dev": worst, "max_month_mean_dev_attainable": worst_att, "max_unattainable_cells": n_unatt, "seconds": time.time() - t0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--store", required=True, choices=sorted(WINDOWS))
    ap.add_argument("--variant", default="anchored_smooth")
    ap.add_argument("--runs", nargs="*", default=[f"physics_strict_resid2_bg_v7i_rd4{s}" for s in ("", "_s1", "_s2", "_s3", "_s4", "_s5")])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--qanchor", action="store_true", help="Nov 15 (rd8): add the run's quantile anchor; store <store>_qa<tag>")
    ap.add_argument("--qanchor-tag", default="", help="anchor file suffix (split-sample fits), e.g. _f8197")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import xarray as xr
    import yaml
    from piml.patches import FieldSources
    pc = yaml.safe_load(open(a.config))["piml"]
    inter = Path(pc["intermediate_dir"]); f = int(pc.get("coarse_factor", 10))
    root = Path(pc["output_dir"]) / "downscaled"; runs_root = Path(pc["output_dir"])
    terrain = xr.open_dataset(inter / "piml" / "terrain.nc")
    obs = FieldSources(target_files={v: str(inter / f"obs_{v}_regridded.nc") for v in ("tas", "tasmax", "tasmin", "pr")},
                       predictor_files={}, terrain=terrain).open()
    H, W = (terrain.sizes["lat"] // f) * f, (terrain.sizes["lon"] // f) * f
    mask = ((terrain["land_frac"].values > 0) & obs.target_mask())[:H, :W]
    mask_file = root / f".rd4_qdm_mask_{a.model}_{H}x{W}.npy"
    np.save(mask_file, np.flatnonzero(mask.ravel()))
    vs = f"_{a.variant}" if a.variant else ""
    store = a.store + (f"_qa{a.qanchor_tag}" if a.qanchor else "")
    if a.qanchor_tag and not a.qanchor:
        raise SystemExit("!! --qanchor-tag needs --qanchor")
    for r in (a.runs if a.qanchor else []):
        if not (root / f"qanchor_{a.model}_{r}{a.qanchor_tag}.npz").exists():
            raise SystemExit(f"!! qanchor_{a.model}_{r}{a.qanchor_tag}.npz missing (6_apply/fit_quantile_anchor.py)")
    jobs = [{"run": r, "scen": s, "y0": y0, "y1": y1, "model": a.model, "variant": a.variant, "store": store,
             "qanchor": f"qanchor_{a.model}_{r}{a.qanchor_tag}.npz" if a.qanchor else None,
             "src": str(root / f"{a.model}_{s}{vs}"), "root": str(root), "runs_root": str(runs_root), "mask_file": str(mask_file)}
            for r in a.runs for (s, y0, y1) in WINDOWS[a.store]]
    log.info("%d jobs (%d runs x %d windows), store %s, %d workers, %d scored land cells", len(jobs), len(a.runs),
             len(WINDOWS[a.store]), store, a.workers, int(mask.sum()))
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(job, jobs):
            log.info("%s", r)
    log.info("ALL DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
