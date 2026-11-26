"""
Rain-tail task A8 (rd8, Nov 15): fit the quantile anchor of a GCM-driven run's stochastic rain (piml/quantanchor.py).

Per run: wet-day amount quantiles (cell x calendar month, 3-month window) of the ANCHORED historical draw pr_stoch of the
GCM over --fit-years, against the run's MERRA-2-driven training-draw quantiles (merra2_<run>/raintail_refq.npz,
4_train/fit_raintail_refq.py); g = log(Q_ref / Q_gcm) on the training cells, smoothed like the QDM factors, written to

    <downscaled>/qanchor_<model>_<run><tag>.npz      (g on the cells of raintail_qdm.npz)

6_apply/rd4_qdm_store.py --qanchor adds g to the QDM log factor. Default fit years = the reference draw's years
(1981-2009); other years need --tag (split-sample test: e.g. --fit-years 1981 1997 --tag _f8197). No observation is read.
Env piml.  python 6_apply/fit_quantile_anchor.py --config 4_train/namelist_piml.yaml --model mri-esm2-0 --workers 3
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
log = logging.getLogger("fit_quantile_anchor")


def job(j):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import netCDF4
    from piml.quantanchor import log_ratio, smooth_cells, wet_quantiles
    from piml.raintail import TAU
    run, model, (y0, y1) = j["run"], j["model"], j["years"]
    rd = Path(j["runs_root"]) / f"merra2_{run}"
    st = json.loads((rd / "run_stamp.json").read_text()); tq = st["pr_tail_qdm"]
    out = Path(j["root"]) / f"qanchor_{model}_{run}{j['tag']}.npz"
    src = Path(j["root"]) / f"{model}_historical_{j['variant']}" / run
    files = [src / f"msape_{model}_historical_{run}_{y}.nc" for y in range(y0, y1 + 1)]
    miss = [str(f) for f in files if not f.exists()]
    if miss:
        raise SystemExit(f"!! {run}: {len(miss)} anchored file(s) missing, first {miss[0]}")
    with netCDF4.Dataset(files[0]) as d:
        ident = {k: str(getattr(d, k, "")) for k in ("run_created", "anchor_shift_id")}
    if ident["run_created"] != st["created"]:
        raise SystemExit(f"!! {run}: anchored files are from run_created {ident['run_created']}, run dir has {st['created']}")
    if out.exists():
        with np.load(out) as z:
            if (str(z["source_run_created"]) == ident["run_created"] and str(z["source_anchor_shift_id"]) == ident["anchor_shift_id"]
                    and list(z["fit_years"]) == [y0, y1]):
                return {"run": run, "skipped": True}
        raise SystemExit(f"!! {out} exists for another source or fit period - move it away first")
    t0 = time.time()
    with np.load(rd / "raintail_refq.npz") as r:
        if str(r["run_created"]) != st["created"]:
            raise SystemExit(f"!! {run}: raintail_refq.npz is from another run_created")
        Qref, idx, grid, ref_years = r["Qm"], r["idx"], r["grid"], [int(v) for v in r["years"]]
    H, W = (int(g) for g in grid)
    S, M = [], []
    for f in files:
        with netCDF4.Dataset(f) as d:
            d.set_auto_mask(False)
            t = d["time"]
            M.append(np.array([x.month for x in netCDF4.num2date(t[:], t.units, getattr(t, "calendar", "standard"))]) - 1)
            a = np.asarray(d["pr_stoch"][:, :H, :W], dtype="float32")
            S.append(a.reshape(a.shape[0], -1)[:, idx]); del a
    S = np.concatenate(S); M = np.concatenate(M)
    if not np.isfinite(S).all():
        raise SystemExit(f"!! {run}: non-finite pr_stoch on {int((~np.isfinite(S)).any(0).sum())} training cell(s)")
    Qg = wet_quantiles(S, M)
    wet_g = float(np.mean(S >= 1.0)); del S
    raw = log_ratio(Qref, Qg)
    g, idx_out = smooth_cells(raw, idx, (H, W), float(tq["smooth_sigma_cells"]), float(tq["min_land_weight"]))
    with np.load(rd / tq["file"]) as z:
        if not np.array_equal(z["idx"], idx_out):
            raise SystemExit(f"!! {run}: anchor cells differ from {tq['file']}")
    ks = {t: int(np.argmin(abs(TAU - t))) for t in (0.5, 0.9, 0.99, 0.999)}
    med = {str(t): round(float(np.median(g[:, k])), 4) for t, k in ks.items()}
    n_nan = int((~np.isfinite(Qg[:, 0])).sum())
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, g=g, idx=idx_out, grid=grid, tau=TAU, fit_years=np.array([y0, y1]), ref_years=np.array(ref_years),
                        source_run_created=ident["run_created"], source_anchor_shift_id=ident["anchor_shift_id"],
                        created=datetime.now().isoformat(timespec="seconds"), model=model, variant=j["variant"],
                        script="6_apply/fit_quantile_anchor.py", module="piml/quantanchor.py")
    os.replace(tmp, out)
    return {"run": run, "skipped": False, "fit_years": [y0, y1], "ref_years": ref_years, "cells": int(idx_out.size),
            "wet_fraction_gcm_draw": round(wet_g, 4), "median_g_by_tau": med, "cell_months_without_wet_day": n_nan,
            "seconds": round(time.time() - t0)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--variant", default="anchored_smooth")
    ap.add_argument("--runs", nargs="*", default=[f"physics_strict_resid2_bg_v7i_rd7{s}" for s in ("", "_s1", "_s2", "_s3", "_s4", "_s5")])
    ap.add_argument("--fit-years", nargs=2, type=int, default=(1981, 2009))
    ap.add_argument("--tag", default="", help="suffix of the anchor file; required when the fit years are not 1981-2009")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if tuple(a.fit_years) != (1981, 2009) and not a.tag:
        raise SystemExit("!! fit years other than 1981-2009 need --tag (the untagged anchor is the product's)")
    import yaml
    pc = yaml.safe_load(open(a.config))["piml"]
    root = Path(pc["output_dir"]) / "downscaled"
    jobs = [{"run": r, "model": a.model, "variant": a.variant, "years": tuple(a.fit_years), "tag": a.tag,
             "root": str(root), "runs_root": str(pc["output_dir"])} for r in a.runs]
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(job, jobs):
            log.info("%s", r)
    log.info("ALL DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
