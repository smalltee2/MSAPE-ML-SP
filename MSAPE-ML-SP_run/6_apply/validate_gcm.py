#!/usr/bin/env python3
"""
Validate a downscaled GCM against observations - as climate, not as weather.

A GCM's days do not line up with the real ones, so the MERRA-2-style scores
(daily r, RMSE) mean nothing here. What can be checked is the CLIMATE the
product reproduces over the observed period: the long-term maps, the seasonal
cycle, the daily distribution of rain and its extremes. This script does
that for every run found under <output_dir>/downscaled/<model>_<scenario>/,
plus the raw GCM interpolated to 0.1 deg ("interp"), against the same
AgERA5/CHIRPS targets the runs were trained on - over the land mask the runs
are defined on and the years both have (default 1981-2014).

Per source and variable (tas, tasmax, tasmin, dtr, pr):
  clim_bias            domain-mean bias of the annual climatology (K, or % for pr)
  clim_rmse            RMSE of the climatology map
  clim_pattern_r       pattern correlation of the map
  clim_block_r         ... of the 1-deg block means (what the driver controls)
  clim_subgrid_r       ... of the within-block deviations (what downscaling adds)
  clim_subgrid_std_ratio
  seasonal_cycle_rmse  RMSE of the 12 domain-mean monthly climatologies
  seasonal_cycle_r     correlation of those 12 values
  elevation            climatological bias per elevation bin
pr only, from pr_stoch (the Bernoulli-gamma realisation) and for the obs:
  wet_freq, sdii, p95_wet, p99_wet (per-cell histograms), rx1day (annual max,
  mean over years) - domain means, biases and pattern r
Replicates (<tag>, <tag>_s1, <tag>_s2) are grouped: mean +- sd.

    python 6_apply/validate_gcm.py --config 4_train/namelist_piml.yaml --model mri-esm2-0
    python 6_apply/validate_gcm.py --config ... --years 1981 2014 --arms physics_free_bg_v5 ...

Writes <output_dir>/downscaled/validate_<model>_<scenario>_<years>/ :
    metrics.json, summary.csv, clim_maps.nc
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
log = logging.getLogger("validate_gcm")
TARGETS = ("tas", "tasmax", "tasmin", "pr")
VARS = ("tas", "tasmax", "tasmin", "dtr", "pr")
WET = 1.0
MIN_DAYS = 300
HIST_EDGES = np.concatenate([[WET], np.geomspace(1.25, 1000.0, 90)])   # wet-day amounts, mm/day
ELEV_EDGES = [-np.inf, 200.0, 500.0, 1000.0, 1500.0, np.inf]
ELEV_LABELS = ["<200 m", "200-500 m", "500-1000 m", "1000-1500 m", ">1500 m"]
SEED_RE = re.compile(r"^(?P<base>.+?)_s(?P<seed>\d+)$")


def _nc(d):
    """*.nc files of a folder, ignoring macOS AppleDouble sidecars (._*) and partial .tmp.nc writes."""
    return sorted(p for p in d.glob("*.nc") if not p.name.startswith("._") and not p.name.endswith(".tmp.nc"))


def bmean(x, m, f):
    H, W = x.shape[-2:]
    xs = np.where(m, x, 0.0).astype(np.float64).reshape(H // f, f, W // f, f).sum((1, 3))
    n = m.reshape(H // f, f, W // f, f).sum((1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where(n > 0, xs / np.maximum(n, 1), np.nan)
    return np.repeat(np.repeat(b, f, 0), f, 1)


def pearson(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


class Acc:
    """Per-cell running sums for one source."""

    def __init__(self, H, W):
        self.n = {v: np.zeros((H, W)) for v in VARS}
        self.s = {v: np.zeros((H, W)) for v in VARS}
        self.mn = {v: np.zeros((12, H, W)) for v in VARS}
        self.mc = {v: np.zeros((12, H, W)) for v in VARS}
        # rain distribution (pr_stoch for runs, pr for obs/interp)
        self.nd = np.zeros((H, W)); self.wet = np.zeros((H, W)); self.wsum = np.zeros((H, W))
        self.hist = np.zeros((len(HIST_EDGES) - 1, H, W), np.float32)
        self.rx = []                                   # annual maxima maps

    def add(self, fields: dict, month: np.ndarray, dist: np.ndarray):
        for v in VARS:
            x = fields[v]
            ok = np.isfinite(x)
            x0 = np.where(ok, x, 0.0)
            self.n[v] += ok.sum(0); self.s[v] += x0.sum(0)
            for mm in np.unique(month):
                s = month == mm
                self.mn[v][mm] += x0[s].sum(0); self.mc[v][mm] += ok[s].sum(0)
        ok = np.isfinite(dist)
        w = ok & (dist >= WET)
        self.nd += ok.sum(0); self.wet += w.sum(0); self.wsum += np.where(w, dist, 0.0).sum(0)
        idx = np.searchsorted(HIST_EDGES, np.where(w, dist, 0.0), side="right") - 1
        H, W = dist.shape[1:]
        for k in range(len(HIST_EDGES) - 1):
            self.hist[k] += (w & (idx == k)).sum(0)
        self.rx.append(np.where(ok.any(0), np.nanmax(np.where(ok, dist, -np.inf), 0), np.nan))

    def clim(self, v):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.n[v] >= MIN_DAYS, self.s[v] / self.n[v], np.nan)

    def monthly(self, v, mask):
        with np.errstate(invalid="ignore", divide="ignore"):
            m = self.mn[v] / self.mc[v]
        return np.array([np.nanmean(np.where(mask & (self.mc[v][k] > 0), m[k], np.nan)) for k in range(12)])

    def rain_indices(self, mask):
        with np.errstate(invalid="ignore", divide="ignore"):
            freq = np.where(mask & (self.nd > 0), self.wet / self.nd, np.nan)
            sdii = np.where(mask & (self.wet > 0), self.wsum / self.wet, np.nan)
            c = np.cumsum(self.hist, 0) / np.maximum(self.wet, 1)
            mids = np.sqrt(HIST_EDGES[:-1] * HIST_EDGES[1:])
            q = {}
            for p in (0.95, 0.99):
                k = (c < p).sum(0)                           # first bin reaching the quantile
                q[p] = np.where(mask & (self.wet > 20), mids[np.minimum(k, len(mids) - 1)], np.nan)
            rx = np.where(mask, np.nanmean(np.stack(self.rx), 0), np.nan) if self.rx else np.full(mask.shape, np.nan)
        return {"wet_freq": freq, "sdii": sdii, "p95_wet": q[0.95], "p99_wet": q[0.99], "rx1day": rx}


def score(obs: Acc, src: Acc, mask, elev, f, relative):
    out = {}
    co, cp = {}, {}
    for v in VARS:
        o, p = obs.clim(v), src.clim(v)
        ok = mask & np.isfinite(o) & np.isfinite(p)
        o, p = np.where(ok, o, np.nan), np.where(ok, p, np.nan)
        co[v], cp[v] = o, p
        d = {"n_cells": int(ok.sum()), "clim_bias": float(np.nanmean(p - o)),
             "clim_rmse": float(np.sqrt(np.nanmean((p - o) ** 2))), "clim_pattern_r": pearson(p, o)}
        if v == "pr":
            d["clim_bias_pct"] = float(100 * (np.nansum(p) / np.nansum(o) - 1))
        bo, bp = bmean(o, ok, f), bmean(p, ok, f)
        d["clim_block_r"] = pearson(bp, bo)
        d["clim_subgrid_r"] = pearson(p - bp, o - bo)
        d["clim_subgrid_std_ratio"] = float(np.nanstd(p - bp) / np.nanstd(o - bo))
        mo, mp = obs.monthly(v, ok), src.monthly(v, ok)
        d["seasonal_cycle_obs"] = [float(x) for x in mo]; d["seasonal_cycle_src"] = [float(x) for x in mp]
        d["seasonal_cycle_rmse"] = float(np.sqrt(np.nanmean((mp - mo) ** 2)))
        d["seasonal_cycle_r"] = pearson(mp, mo)
        bins = []
        for lo, hi, lab in zip(ELEV_EDGES[:-1], ELEV_EDGES[1:], ELEV_LABELS):
            s = ok & (elev >= lo) & (elev < hi)
            b = {"bin": lab, "n_cells": int(s.sum())}
            if s.sum():
                b["bias"] = float(np.nanmean((p - o)[s]))
                if v == "pr":
                    b["bias_pct"] = float(100 * (np.nansum(p[s]) / np.nansum(o[s]) - 1))
            bins.append(b)
        d["elevation"] = bins
        out[v] = d
    io, ip = obs.rain_indices(mask), src.rain_indices(mask)
    ext = {}
    for k in io:
        a, b = ip[k], io[k]
        ok = np.isfinite(a) & np.isfinite(b)
        e = {"obs_mean": float(np.nanmean(b[ok])), "src_mean": float(np.nanmean(a[ok])), "pattern_r": pearson(a, b)}
        e["bias_pp" if k == "wet_freq" else "bias_pct"] = (100 * (e["src_mean"] - e["obs_mean"]) if k == "wet_freq"
                                                           else 100 * (e["src_mean"] / e["obs_mean"] - 1))
        ext[k] = e
    out["pr"]["extremes"] = ext
    return out, cp, co, ip, io


def group(names):
    g = defaultdict(list)
    for n in names:
        if n == "interp":
            continue
        m = SEED_RE.match(n)
        g[m.group("base") if m else n].append(n)
    return dict(g)


SUMMARY_METRICS = [("tas", "clim_bias", "K"), ("tas", "clim_rmse", "K"), ("tas", "clim_pattern_r", ""), ("tas", "clim_subgrid_r", ""),
                   ("tas", "seasonal_cycle_rmse", "K"), ("tasmax", "clim_bias", "K"), ("tasmax", "clim_rmse", "K"),
                   ("tasmin", "clim_bias", "K"), ("tasmin", "clim_rmse", "K"), ("dtr", "clim_bias", "K"),
                   ("pr", "clim_bias_pct", "%"), ("pr", "clim_rmse", "mm/d"), ("pr", "clim_pattern_r", ""), ("pr", "clim_block_r", ""),
                   ("pr", "clim_subgrid_r", ""), ("pr", "seasonal_cycle_rmse", "mm/d"), ("pr", "seasonal_cycle_r", "")]
SUMMARY_EXT = [("wet_freq", "bias_pp"), ("sdii", "bias_pct"), ("p95_wet", "bias_pct"), ("p99_wet", "bias_pct"), ("rx1day", "bias_pct"),
               ("p95_wet", "pattern_r"), ("rx1day", "pattern_r")]


def summary_rows(res, sources, have_raw):
    """replicate summary (mean, sd, n per arm); also used by 6_apply/rainfix_cached.py"""
    groups = group(sources)
    rows = []

    def get(s, v, k):
        return res["sources"][s][v][k]

    def get_ext(s, k, kk):
        return res["sources"][s]["pr"]["extremes"][k][kk]

    names = (["interp"] if have_raw else []) + list(groups)
    for v, k, unit in SUMMARY_METRICS:
        row = {"metric": f"{v} {k}" + (f" ({unit})" if unit else "")}
        if have_raw:
            row["interp"] = [get("interp", v, k), 0.0, 1]
        for g, mem in groups.items():
            xs = [get(m, v, k) for m in mem]
            row[g] = [float(np.mean(xs)), float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0, len(xs)]
        rows.append(row)
    for k, kk in SUMMARY_EXT:
        row = {"metric": f"pr {k} {kk}"}
        if have_raw:
            row["interp"] = [get_ext("interp", k, kk), 0.0, 1]
        for g, mem in groups.items():
            xs = [get_ext(m, k, kk) for m in mem]
            row[g] = [float(np.mean(xs)), float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0, len(xs)]
        rows.append(row)
    return rows, names


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--scenario", default="historical")
    ap.add_argument("--years", nargs=2, type=int, default=None, metavar=("FIRST", "LAST"))
    ap.add_argument("--arms", nargs="*", default=None, help="run tags (default: every run found)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--variant", default="", help="directory suffix, e.g. 'anchored' for <model>_<scenario>_anchored")
    ap.add_argument("--rain-fix", action="store_true",
                    help="Oct 31: v7i rain at rain-table sigma 2 via the factor of 6_apply/rain_sigma_factor.py (sigma-1 files only)")
    ap.add_argument("--qdm-store", default=None,  # Nov 15: any store name (val, proj, val_qa, splitb_qa_f8197, ...)
                    help="Nov 5: runs with a wet-day amount QDM (rd4) read pr_stoch from 6_apply/rd4_qdm_store.py's store "
                         "(piml/stochqdm.py); required for such runs, other runs unchanged")
    ap.add_argument("--tag-suffix", default="",
                    help="appended to the output folder validate_<...>_<years> (e.g. _v7), so a separate set "
                         "of runs does not overwrite an existing validation")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import pandas as pd
    import xarray as xr
    import yaml
    from piml.patches import FieldSources
    from piml.rainfix import RainFix

    pc = yaml.safe_load(open(a.config))["piml"]
    model = a.model or pc["models"][0]
    inter = Path(pc["intermediate_dir"]); f = int(pc.get("coarse_factor", 10))
    root = Path(a.out_dir) if a.out_dir else Path(pc["output_dir"]) / "downscaled"
    fix = RainFix(Path(pc["output_dir"]) / "downscaled" if a.rain_fix else None)
    from piml.stochqdm import StochQDM
    qdm = StochQDM(Path(pc["output_dir"]) / "downscaled", Path(pc["output_dir"]), a.qdm_store)
    tag = f"{model}_{a.scenario}" + (f"_{a.variant}" if a.variant else "")
    ddir = root / tag
    runs = sorted(d.name for d in ddir.iterdir() if d.is_dir() and _nc(d))
    if a.arms:
        runs = [r for r in runs if r in a.arms]
    if not runs:
        log.error("no downscaled runs under %s", ddir); return 1
    terrain = xr.open_dataset(inter / "piml" / "terrain.nc")
    raw = {v: inter / f"gcm_{model}_{v}_{a.scenario}_regridded.nc" for v in TARGETS}
    have_raw = all(p.exists() for p in raw.values())
    if not have_raw:
        log.warning("raw %s fields not found under %s: no 'interp' baseline", model, inter)
    obs = FieldSources(target_files={v: str(inter / f"obs_{v}_regridded.nc") for v in TARGETS},
                       predictor_files={v: str(p) for v, p in raw.items()} if have_raw else {},
                       terrain=terrain).open()
    lat, lon = terrain["lat"].values, terrain["lon"].values
    H, W = (len(lat) // f) * f, (len(lon) // f) * f
    mask = ((terrain["land_frac"].values > 0) & obs.target_mask())[:H, :W]
    elev = np.asarray(terrain["elev"].values, float)[:H, :W]
    years_avail = sorted({int(p.stem.rsplit("_", 1)[1]) for p in _nc(ddir / runs[0])})
    obs_years = set(obs.common_time().year)
    years = [y for y in years_avail if y in obs_years]
    if a.years:
        years = [y for y in years if a.years[0] <= y <= a.years[1]]
    log.info("%s/%s: %d run(s), years %d-%d, %d land cells", model, a.scenario, len(runs), years[0], years[-1], int(mask.sum()))
    sources = (["interp"] if have_raw else []) + runs
    acc = {s: Acc(H, W) for s in sources}
    oacc = Acc(H, W)
    t0 = time.time()
    for yr in years:
        days = obs.common_time(); days = days[days.year == yr]
        if have_raw:
            P, Y = obs.read_days(days)
            P = P[..., :H, :W]
        else:
            Y = np.stack([obs._t[v].sel(time=days).values for v in TARGETS], 1).astype("float32")
        Y = Y[..., :H, :W]
        month = days.month.values - 1
        land = mask[None]
        ob = {v: np.where(land, Y[:, i], np.nan) for i, v in enumerate(TARGETS)}
        ob["dtr"] = ob["tasmax"] - ob["tasmin"]
        oacc.add(ob, month, ob["pr"])
        if have_raw:
            it = {v: np.where(land, P[:, i], np.nan) for i, v in enumerate(TARGETS)}
            it["dtr"] = it["tasmax"] - it["tasmin"]
            acc["interp"].add(it, month, it["pr"])
        for r in runs:
            with xr.open_dataset(ddir / r / f"msape_{model}_{a.scenario}_{r}_{yr}.nc") as ds:
                t = pd.DatetimeIndex(ds["time"].values).normalize()
                sel = np.isin(t, days)
                fl = {v: ds[v].values[sel][..., :H, :W] for v in TARGETS}
                st = ds["pr_stoch"].values[sel][..., :H, :W] if "pr_stoch" in ds else fl["pr"]
                if fix.on:
                    mm = t[sel].month.values
                    fl["pr"] = fix(r, "pr", fl["pr"], mm, ds.attrs)
                    st = fix(r, "pr_stoch", st, mm, ds.attrs) if "pr_stoch" in ds else fl["pr"]
                if "pr_stoch" in ds:
                    st = qdm(model, a.scenario, a.variant, r, yr, st, ds.attrs, sel)
            if sel.sum() != len(days):
                log.warning("%s %d: %d of %d obs days present", r, yr, sel.sum(), len(days))
                keep = np.isin(days, t[sel])
                mo = month[keep]
            else:
                mo = month
            fl["dtr"] = fl["tasmax"] - fl["tasmin"]
            acc[r].add(fl, mo, st)
        log.info("  %d done (%.0fs)", yr, time.time() - t0)

    res = {"setup": {"model": model, "scenario": a.scenario, "years": [years[0], years[-1]], "runs": runs,
                     "n_land_cells": int(mask.sum()), "note": "climate-level comparison; no day matching",
                     "rain_fix": bool(a.rain_fix), "qdm_store": a.qdm_store},
           "sources": {}}
    maps = {}
    for s in sources:
        out, cp, co, ip, io = score(oacc, acc[s], mask, elev, f, True)
        res["sources"][s] = out
        for v in VARS:
            maps[f"{s}_{v}"] = cp[v]
            maps.setdefault(f"obs_{v}", co[v])
        for k in ip:
            maps[f"{s}_{k}"] = ip[k]; maps.setdefault(f"obs_{k}", io[k])
    rows, names = summary_rows(res, sources, have_raw)
    res["summary"] = rows
    odir = root / f"validate_{tag}_{years[0]}-{years[-1]}{a.tag_suffix}"
    odir.mkdir(parents=True, exist_ok=True)
    (odir / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    with open(odir / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["metric"] + [f"{n}_{q}" for n in names for q in ("mean", "sd", "n")])
        for r in rows:
            w.writerow([r["metric"]] + [r[n][i] for n in names for i in range(3)])
    xr.Dataset({k: (("lat", "lon"), v.astype("float32")) for k, v in maps.items()},
               coords={"lat": lat[:H], "lon": lon[:W]},
               attrs={"description": f"{model} {a.scenario} {years[0]}-{years[-1]} climatologies and rain indices "
                                     "over the training land mask; obs = AgERA5/CHIRPS"}).to_netcdf(odir / "clim_maps.nc")
    short = {n: n.replace("physics_", "").replace("_bg", "") for n in names}
    wdt = max(14, max(len(s) for s in short.values()) + 2)
    print(f"\n{tag} {years[0]}-{years[-1]} vs AgERA5/CHIRPS, land cells; mean ± sd over replicates")
    print(f"{'metric':34s}" + "".join(f"{short[n]:>{wdt}s}" for n in names))
    for r in rows:
        cells = []
        for n in names:
            m, sd, k = r[n]
            cells.append(f"{m:>{wdt - 8}.3f} ±{sd:5.3f} " if k > 1 else f"{m:>{wdt}.3f}")
        print(f"{r['metric']:34s}" + "".join(cells))
    print(f"\nwrote {odir} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
