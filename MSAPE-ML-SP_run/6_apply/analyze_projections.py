#!/usr/bin/env python3
"""
Projection analysis of the downscaled MRI-ESM2-0 scenarios (paper section
"Transferability and climate-change signal").

The runs were trained on MERRA-2 (perfect prognosis); the question here is
what they do with a climate they never saw. Four parts, every run separately,
then grouped into arms (mean +- sd over seeds, as in summarize_seeds.py):

 1. INPUT DISTANCE  how far each window's GCM inputs sit from the MERRA-2
    training data: channel z = (mean - train mean) / train std and std ratio
    (as apply_piml.py --check, but per window and over every day), and the
    fraction of land cell-days ABOVE the per-cell MERRA-2 1981-2009 maximum
    (tas, tasmax, tasmin, huss, pr) - the extrapolation the network is asked for.
 2. CHANGE SIGNAL   future window minus base (default 1995-2014), per run and
    for the raw GCM interpolated to 0.1 deg ("interp"):
      domain-mean change (K, pr in %), seasonal and monthly;
      BLOCK scale (1 deg): run block change vs raw-GCM block change - slope,
        r, mean difference, RMSD (does the downscaler keep the driver's signal?);
      SUB-GRID: change minus its block mean - spread and its regression on
        elev_anom (within-block elevation dependence, K per km);
      elevation bins (absolute elevation, as validate_gcm.py).
 3. EXTREMES        change in wet-day frequency, SDII, p95/p99 of wet days,
    Rx1day (from pr_stoch), TXx, TNn and days with tasmax > 35 degC.
 4. SERIES          annual land-mean tas, tasmax, tasmin, pr, 1981-2100.

Hybrid arms are compared with cnn: 'clear' = the seed ranges do not overlap.
Uses the ANCHORED product by default (--variant anchored): anchoring adds the
same historical block-month shift to every year, so T changes equal the raw
product's and pr relative changes are kept (up to the ratio cap).

    python 6_apply/analyze_projections.py --config 4_train/namelist_piml.yaml --model mri-esm2-0
    python 6_apply/analyze_projections.py --config ... --windows 2041-2060 2081-2100 --workers 3

Writes <output_dir>/downscaled/projections_<model>[_<variant>]/ :
    metrics.json, summary.csv, input_distance.csv, timeseries.csv, change_maps.nc,
    cache/<source>.pkl (per-source accumulations; delete to recompute)
Resumable: a source whose cache exists is not re-read.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import pickle
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
log = logging.getLogger("analyze_projections")

TV = ("tas", "tasmax", "tasmin")
VARS = TV + ("dtr", "pr")
WET = 1.0
HOT = 308.15                       # 35 degC
MIN_P = 0.1                        # mm/day floor for relative changes
HIST_EDGES = np.concatenate([[WET], np.geomspace(1.25, 1000.0, 90)])
NB = len(HIST_EDGES) - 1
ELEV_EDGES = [-np.inf, 200.0, 500.0, 1000.0, 1500.0, np.inf]
ELEV_LABELS = ["<200 m", "200-500 m", "500-1000 m", "1000-1500 m", ">1500 m"]
SEASONS = {"DJF": (11, 0, 1), "MAM": (2, 3, 4), "JJA": (5, 6, 7), "SON": (8, 9, 10)}
SEED_RE = re.compile(r"^(?P<base>.+?)_s(?P<seed>\d+)$")
MIN_BLOCK_CELLS = 20
EXCEED_VARS = ("tas", "tasmax", "tasmin", "huss", "pr")


# ----------------------------------------------------------------------------- helpers
def _nc(d):
    """*.nc files of a folder, ignoring macOS AppleDouble sidecars (._*) and partial .tmp.nc writes."""
    return sorted(p for p in d.glob("*.nc") if not p.name.startswith("._") and not p.name.endswith(".tmp.nc"))


def pearson(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def ols_slope(y, x):
    """slope of y on x over finite pairs"""
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    xx, yy = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
    v = (xx * xx).sum()
    return float((xx * yy).sum() / v) if v > 0 else float("nan")


def blocks(x, m, f):
    """(H,W) map -> (h,w) block means over m, and cell counts"""
    H, W = x.shape
    ok = m & np.isfinite(x)
    s = np.where(ok, x, 0.0).astype(np.float64).reshape(H // f, f, W // f, f).sum((1, 3))
    n = ok.reshape(H // f, f, W // f, f).sum((1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan), n


def expand(b, f):
    return np.repeat(np.repeat(b, f, 0), f, 1)


def wet_quantiles(hist, wet, ps=(0.95, 0.99), min_wet=20):
    """per-cell quantiles of wet-day amounts from a (NB,H,W) histogram,
    log-linear interpolation inside the bin that reaches p"""
    c = np.cumsum(hist, 0, dtype=np.float64) / np.maximum(wet, 1)[None]
    le = np.log(HIST_EDGES)
    out = {}
    for p in ps:
        k = np.minimum((c < p).sum(0), NB - 1)                      # bin reaching p
        hi = np.take_along_axis(c, k[None], 0)[0]
        lo = np.where(k > 0, np.take_along_axis(c, np.maximum(k - 1, 0)[None], 0)[0], 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            fr = np.clip(np.where(hi > lo, (p - lo) / (hi - lo), 0.5), 0.0, 1.0)
        q = np.exp(le[k] + fr * (le[k + 1] - le[k]))
        out[p] = np.where(wet >= min_wet, q, np.nan)
    return out


class PeriodAcc:
    """per-cell running sums of one source over one period (whole years)"""

    def __init__(self, H, W):
        self.H, self.W = H, W
        self.s = {v: np.zeros((H, W)) for v in VARS}
        self.n = {v: np.zeros((H, W)) for v in VARS}
        self.ms = {v: np.zeros((12, H, W)) for v in VARS}
        self.mc = {v: np.zeros((12, H, W)) for v in VARS}
        self.nd = np.zeros((H, W)); self.wet = np.zeros((H, W)); self.wsum = np.zeros((H, W))
        self.hist = np.zeros((NB, H * W), np.float64)
        self.rx, self.txx, self.tnn, self.hot = [], [], [], []

    def add_year(self, fl: dict, month: np.ndarray, dist: np.ndarray):
        for v in VARS:
            x = fl[v]; ok = np.isfinite(x); x0 = np.where(ok, x, 0.0)
            self.s[v] += x0.sum(0); self.n[v] += ok.sum(0)
            for mm in np.unique(month):
                sel = month == mm
                self.ms[v][mm] += x0[sel].sum(0); self.mc[v][mm] += ok[sel].sum(0)
        ok = np.isfinite(dist); w = ok & (dist >= WET)
        self.nd += ok.sum(0); self.wet += w.sum(0); self.wsum += np.where(w, dist, 0.0).sum(0)
        k = np.clip(np.searchsorted(HIST_EDGES, dist[w], side="right") - 1, 0, NB - 1)
        cell = np.broadcast_to(np.arange(self.H * self.W).reshape(self.H, self.W), dist.shape)[w]
        self.hist += np.bincount(k * (self.H * self.W) + cell, minlength=NB * self.H * self.W).reshape(NB, -1)
        anyok = ok.any(0)
        with np.errstate(invalid="ignore"):
            self.rx.append(np.where(anyok, np.nanmax(np.where(ok, dist, -np.inf), 0), np.nan).astype("float32"))
            tx, tn = fl["tasmax"], fl["tasmin"]
            okx = np.isfinite(tx).any(0)
            self.txx.append(np.where(okx, np.nanmax(np.where(np.isfinite(tx), tx, -np.inf), 0), np.nan).astype("float32"))
            self.tnn.append(np.where(okx, np.nanmin(np.where(np.isfinite(tn), tn, np.inf), 0), np.nan).astype("float32"))
            self.hot.append(np.where(okx, (tx > HOT).sum(0), np.nan).astype("float32"))

    def results(self, mask):
        r = {}
        with np.errstate(invalid="ignore", divide="ignore"):
            for v in VARS:
                r[f"clim_{v}"] = np.where(mask & (self.n[v] > 0), self.s[v] / self.n[v], np.nan)
                mon = np.where(self.mc[v] > 0, self.ms[v] / self.mc[v], np.nan)
                r[f"mon_{v}"] = np.array([np.nanmean(np.where(mask, mon[k], np.nan)) for k in range(12)])
                for sn, mm in SEASONS.items():
                    ss = sum(self.ms[v][k] for k in mm); cc = sum(self.mc[v][k] for k in mm)
                    r[f"sea_{sn}_{v}"] = np.where(mask & (cc > 0), ss / np.maximum(cc, 1), np.nan)
            r["wet_freq"] = np.where(mask & (self.nd > 0), self.wet / self.nd, np.nan)
            r["sdii"] = np.where(mask & (self.wet > 0), self.wsum / self.wet, np.nan)
            q = wet_quantiles(self.hist.reshape(NB, self.H, self.W), self.wet)
            r["p95_wet"], r["p99_wet"] = np.where(mask, q[0.95], np.nan), np.where(mask, q[0.99], np.nan)
            for k, L in (("rx1day", self.rx), ("txx", self.txx), ("tnn", self.tnn), ("hot_days", self.hot)):
                r[k] = np.where(mask, np.nanmean(np.stack(L), 0), np.nan) if L else np.full(mask.shape, np.nan)
        r["n_years"] = len(self.rx)
        return {k: (v.astype("float32") if isinstance(v, np.ndarray) and v.ndim == 2 else v) for k, v in r.items()}


# ----------------------------------------------------------------------------- readers
class RunReader:
    """one downscaled run, one scenario: year -> fields"""

    def __init__(self, ddir: Path, model, scen, run, H, W, rain_fix_root=None, qdm=None):
        self.ddir, self.model, self.scen, self.run, self.H, self.W = ddir, model, scen, run, H, W
        from piml.rainfix import RainFix
        from piml.stochqdm import StochQDM
        self.fix = RainFix(rain_fix_root)              # Oct 31: --rain-fix (sigma-1 files of v7i runs only)
        q = qdm or {}                                  # Nov 5: --qdm-store (rd4 runs: windowed wet-day amount QDM)
        self.variant = q.get("variant", "")
        self.qdm = StochQDM(q.get("root", "."), q.get("runs_root", "."), q.get("store"))

    def years(self):
        return sorted(int(p.stem.rsplit("_", 1)[1]) for p in self.ddir.glob(f"msape_{self.model}_{self.scen}_{self.run}_*.nc") if not p.name.startswith("._"))

    def read(self, yr, full=True):
        import netCDF4
        with netCDF4.Dataset(self.ddir / f"msape_{self.model}_{self.scen}_{self.run}_{yr}.nc") as d:
            d.set_auto_mask(False)
            t = d["time"]
            month = np.array([x.month for x in netCDF4.num2date(t[:], t.units, getattr(t, "calendar", "standard"))]) - 1
            names = TV + ("pr",) + (("pr_stoch",) if full and "pr_stoch" in d.variables else ())
            fl = {v: np.asarray(d[v][:, :self.H, :self.W], dtype="float32") for v in names}
            if self.fix.on:
                at = {"map_sigma_pr": getattr(d, "map_sigma_pr", "none")}
                for v in ("pr", "pr_stoch"):
                    if v in fl:
                        fl[v] = self.fix(self.run, v, fl[v], month + 1, at)
            if "pr_stoch" in fl:
                fl["pr_stoch"] = self.qdm(self.model, self.scen, self.variant, self.run, yr, fl["pr_stoch"],
                                          {k: getattr(d, k, "") for k in ("run_created", "anchor_shift_id")})
        return fl, month


class InterpReader:
    """raw GCM on the 0.1-deg grid (preprocessing regrid), one scenario"""

    def __init__(self, inter: Path, model, scen, H, W, variables=TV + ("pr",)):
        import netCDF4
        self.H, self.W = H, W
        self.ds = {v: netCDF4.Dataset(inter / f"gcm_{model}_{v}_{scen}_regridded.nc") for v in variables}
        for d in self.ds.values():
            d.set_auto_mask(False)
        t = next(iter(self.ds.values()))["time"]
        dates = netCDF4.num2date(t[:], t.units, getattr(t, "calendar", "standard"))
        self.year = np.array([x.year for x in dates]); self.month = np.array([x.month for x in dates]) - 1
        for v, d in self.ds.items():
            if len(d["time"]) != len(self.year):
                raise ValueError(f"{v}: time axis differs from {next(iter(self.ds))}")

    def years(self):
        return sorted(set(self.year.tolist()))

    def read(self, yr, full=True, variables=None):
        i = np.flatnonzero(self.year == yr)
        sl = slice(i[0], i[-1] + 1)
        fl = {}
        for v in (variables or self.ds):
            d = self.ds[v]
            key = v if v in d.variables else [k for k in d.variables if d[k].ndim == 3][0]
            fl[v] = np.asarray(d[key][sl, :self.H, :self.W], dtype="float32")
            fl[v][np.abs(fl[v]) > 1e20] = np.nan
        return fl, self.month[sl]


# ----------------------------------------------------------------------------- trend-preserving T
def daily_blocks(x, m, f):
    """(T,H,W) -> (T,h,w) masked block means"""
    T, H, W = x.shape
    ok = m[None] & np.isfinite(x)
    s = np.where(ok, x, 0.0).astype(np.float64).reshape(T, H // f, f, W // f, f).sum((2, 4))
    n = ok.reshape(T, H // f, f, W // f, f).sum((2, 4))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def expand_t(b, f):
    return np.nan_to_num(np.repeat(np.repeat(b, f, 1), f, 2), nan=0.0).astype("float32")


def tp_offsets(job, src, mask, H, W, f):
    """block x calendar-month climatology of (GCM tas - run tas) over the
    run's historical files: subtracting it keeps the run's historical block
    climatology while each day's block mean follows the GCM"""
    rd = RunReader(Path(job["dirs"]["historical"]), job["model"], "historical", src, H, W, job.get("rain_fix_root"), job.get("qdm"))
    gi = InterpReader(Path(job["inter"]), job["model"], "historical", H, W, variables=("tas",))
    h, w = H // f, W // f
    S = np.zeros((12, h, w)); N = np.zeros((12, h, w))
    for yr in rd.years():
        fl, month = rd.read(yr, full=False)
        g, gm = gi.read(yr)
        if len(gm) != len(month):
            raise RuntimeError(f"{src} historical {yr}: {len(month)} run days vs {len(gm)} GCM days")
        d = daily_blocks(g["tas"], mask, f) - daily_blocks(fl["tas"], mask, f)
        for mm in np.unique(month):
            x = d[month == mm]
            S[mm] += np.nansum(x, 0); N[mm] += np.isfinite(x).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(N > 0, S / np.maximum(N, 1), 0.0)


# ----------------------------------------------------------------------------- per-source pass
def source_pass(job: dict) -> dict:
    """read every year of one source (base + all scenarios), accumulate the
    windows, keep annual land means"""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    H, W, f = job["H"], job["W"], job["f"]
    mask = np.load(job["mask_file"])
    periods = job["periods"]                         # {key: (scen, y0, y1)}
    acc = {k: PeriodAcc(H, W) for k in periods}
    series = []
    t0 = time.time()
    src = job.get("src", job["name"])
    tp = bool(job.get("tp"))
    if tp:
        c_off = tp_offsets(job, src, mask, H, W, f)
        log.info("%s: trend-preserving block offsets from historical (mean %+.2f K)", job["name"], float(np.nanmean(c_off)))
    for scen in job["scenarios_all"]:
        if job["kind"] == "interp":
            rd = InterpReader(Path(job["inter"]), job["model"], scen, H, W)
        else:
            rd = RunReader(Path(job["dirs"][scen]), job["model"], scen, src, H, W, job.get("rain_fix_root"), job.get("qdm"))
        gi = InterpReader(Path(job["inter"]), job["model"], scen, H, W, variables=("tas",)) if tp else None
        yrs = rd.years()
        if job["kind"] == "interp" and scen == "historical":
            yrs = [y for y in yrs if y >= job["series_first"]]
        if not yrs:
            raise FileNotFoundError(f"{job['name']}: no years for {scen}")
        for yr in yrs:
            inwin = [k for k, (s, y0, y1) in periods.items() if s == scen and y0 <= yr <= y1]
            fl, month = rd.read(yr, full=bool(inwin))
            if tp:
                g, gm = gi.read(yr)
                if len(gm) != len(month):
                    raise RuntimeError(f"{job['name']} {scen} {yr}: {len(month)} run days vs {len(gm)} GCM days")
                dlt = expand_t(daily_blocks(g["tas"], mask, f) - daily_blocks(fl["tas"], mask, f) - c_off[month], f)
                for v in TV:
                    fl[v] = fl[v] + dlt
            land = mask[None]
            for v in TV + ("pr",):
                fl[v] = np.where(land, fl[v], np.nan)
            series.append({"source": job["name"], "scenario": scen, "year": int(yr),
                           **{v: float(np.nanmean(np.nanmean(fl[v], 0)[mask])) for v in TV + ("pr",)}})
            if inwin:
                fl["dtr"] = fl["tasmax"] - fl["tasmin"]
                dist = np.where(land, fl.pop("pr_stoch", fl["pr"]), np.nan)
                for k in inwin:
                    acc[k].add_year(fl, month, dist)
        log.info("%s %s: %d years (%.0fs)", job["name"], scen, len(yrs), time.time() - t0)
    res = {"name": job["name"], "periods": {k: a.results(mask) for k, a in acc.items()}, "series": series}
    for k, (s, y0, y1) in periods.items():
        if res["periods"][k]["n_years"] != y1 - y0 + 1:
            raise RuntimeError(f"{job['name']} {k}: {res['periods'][k]['n_years']} of {y1 - y0 + 1} years read")
    with open(job["cache"], "wb") as fh:
        pickle.dump(res, fh, protocol=4)
    return {"name": job["name"], "cache": job["cache"], "seconds": time.time() - t0}


# ----------------------------------------------------------------------------- input distance
def input_distance(pc, stamp, model, member, periods, train_years, H, W, mask) -> list:
    import netCDF4
    inter = Path(pc["intermediate_dir"]); pdir = inter / "piml"
    names = list(stamp["input_channels"][:-1])
    mean, std = np.asarray(json.loads(stamp["norm_mean_x"]) if isinstance(stamp["norm_mean_x"], str) else stamp["norm_mean_x"]), \
        np.asarray(json.loads(stamp["norm_std_x"]) if isinstance(stamp["norm_std_x"], str) else stamp["norm_std_x"])
    logc = {names[int(c)] for c in stamp["norm_log_channels_x"]}
    chans = [c for c in stamp["predictor_channels"] if c != "steadiness"]

    def opener(drv, scen):
        files = {}
        for c in chans:
            if c == "w_oro":
                files[c] = (pdir / f"oro_{drv}_{scen}.nc", "w_oro")
            elif c == "S_kuo":
                files[c] = (pdir / f"conv_{drv}_{scen}.nc", "S_kuo")
            else:
                files[c] = (inter / f"gcm_{drv}_{c}_{scen}_regridded.nc", c)
        return files

    def year_index(d):
        t = d["time"]
        return np.array([x.year for x in netCDF4.num2date(t[:], t.units, getattr(t, "calendar", "standard"))])

    def read(path, key, yr, cache={}):
        if path not in cache:
            d = netCDF4.Dataset(path); d.set_auto_mask(False)
            k = key if key in d.variables else [v for v in d.variables if d[v].ndim == 3][0]
            cache[path] = (d, k, year_index(d))
        d, k, yi = cache[path]
        i = np.flatnonzero(yi == yr)
        if not len(i):
            return None
        x = np.asarray(d[k][i[0]:i[-1] + 1, :H, :W], dtype="float32")
        x[np.abs(x) > 1e20] = np.nan
        return x

    # per-cell training extremes (MERRA-2, training years)
    tr = opener(member, "historical")
    tmax = {v: np.full((H, W), -np.inf, np.float32) for v in EXCEED_VARS if v in tr}
    tmin = {v: np.full((H, W), np.inf, np.float32) for v in tmax}
    for yr in train_years:
        for v in tmax:
            x = read(*tr[v], yr)
            tmax[v] = np.fmax(tmax[v], np.nanmax(x, 0)); tmin[v] = np.fmin(tmin[v], np.nanmin(x, 0))
    log.info("input distance: training extremes from %s %d-%d", member, train_years[0], train_years[-1])
    rows = []
    allp = {"train": (member, "historical", train_years[0], train_years[-1])}
    allp.update({k: (model, s, y0, y1) for k, (s, y0, y1) in periods.items()})
    for pk, (drv, scen, y0, y1) in allp.items():
        files = opener(drv, scen)
        S = defaultdict(float); S2 = defaultdict(float); N = defaultdict(float)
        above = defaultdict(float); below = defaultdict(float); exc = defaultdict(float); NL = defaultdict(float)
        for yr in range(y0, y1 + 1):
            for c in chans:
                x = read(*files[c], yr)
                if x is None:
                    raise FileNotFoundError(f"{files[c][0].name}: no {yr}")
                ok = mask[None] & np.isfinite(x)
                xv = x[ok]
                if c in tmax:
                    a = x > tmax[c][None]; b = x < tmin[c][None]
                    above[c] += float((a & ok).sum()); below[c] += float((b & ok).sum()); NL[c] += float(ok.sum())
                    exc[c] += float(np.where(a & ok, x - tmax[c][None], 0.0).sum())
                if c in logc:
                    xv = np.log1p(np.maximum(xv, 0))
                S[c] += float(xv.sum(dtype=np.float64)); S2[c] += float((xv.astype(np.float64) ** 2).sum()); N[c] += xv.size
        for c in chans:
            j = names.index(c)
            m = S[c] / N[c]; sd = np.sqrt(max(S2[c] / N[c] - m * m, 0.0))
            row = {"period": pk, "driver": drv, "scenario": scen, "years": f"{y0}-{y1}", "channel": c,
                   "z": (m - mean[j]) / max(std[j], 1e-12), "std_ratio": sd / max(std[j], 1e-12)}
            if c in tmax:
                row["pct_above_train_max"] = 100 * above[c] / NL[c]
                row["pct_below_train_min"] = 100 * below[c] / NL[c]
                row["mean_excess_when_above"] = exc[c] / above[c] if above[c] else 0.0
            rows.append(row)
        log.info("input distance: %s done", pk)
    return rows


# ----------------------------------------------------------------------------- metrics
def change_metrics(B, F, Ib, If, mask, elev, eanom, f):
    """B/F: base/future results of a source; Ib/If: the raw GCM's"""
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for v in VARS:
            if v == "pr":
                b, fu = B["clim_pr"], F["clim_pr"]
                ok = mask & np.isfinite(b) & np.isfinite(fu)
                d = 100 * (np.maximum(fu, MIN_P) / np.maximum(b, MIN_P) - 1)
                dom = 100 * (np.nansum(np.where(ok, fu, np.nan)) / np.nansum(np.where(ok, b, np.nan)) - 1)
                bb, nb = blocks(np.where(ok, b, np.nan), ok, f); bf, _ = blocks(np.where(ok, fu, np.nan), ok, f)
                blk = 100 * (np.maximum(bf, MIN_P) / np.maximum(bb, MIN_P) - 1)
                ib, _ = blocks(Ib["clim_pr"], ok, f); iff, _ = blocks(If["clim_pr"], ok, f)
                iblk = 100 * (np.maximum(iff, MIN_P) / np.maximum(ib, MIN_P) - 1)
            else:
                d = F[f"clim_{v}"] - B[f"clim_{v}"]
                ok = mask & np.isfinite(d)
                d = np.where(ok, d, np.nan)
                dom = float(np.nanmean(d))
                blk, nb = blocks(d, ok, f)
                iblk, _ = blocks(If[f"clim_{v}"] - Ib[f"clim_{v}"], ok, f)
            use = (nb >= MIN_BLOCK_CELLS) & np.isfinite(blk) & np.isfinite(iblk)
            sub = np.where(ok, d - expand(blk, f), np.nan)
            e = {"domain": float(dom),
                 "block_slope_vs_gcm": ols_slope(blk[use], iblk[use]),
                 "block_r_vs_gcm": pearson(blk[use], iblk[use]),
                 "block_mean_diff_vs_gcm": float(np.mean(blk[use] - iblk[use])),
                 "block_rmsd_vs_gcm": float(np.sqrt(np.mean((blk[use] - iblk[use]) ** 2))),
                 "block_spread": float(np.std(blk[use])),
                 "subgrid_std": float(np.nanstd(sub[ok])),
                 "subgrid_r_elev_anom": pearson(sub[ok], eanom[ok]),
                 "subgrid_slope_per_km": 1000 * ols_slope(sub[ok], eanom[ok])}
            bins = {}
            for lo, hi, lab in zip(ELEV_EDGES[:-1], ELEV_EDGES[1:], ELEV_LABELS):
                s = ok & (elev >= lo) & (elev < hi)
                if not s.any():
                    continue
                if v == "pr":
                    bins[lab] = float(100 * (np.nansum(F["clim_pr"][s]) / np.nansum(B["clim_pr"][s]) - 1))
                else:
                    bins[lab] = float(np.nanmean(d[s]))
            e["elevation"] = bins
            if v in ("tas", "tasmax", "tasmin", "pr"):
                if v == "pr":
                    e["monthly"] = [float(x) for x in 100 * (F["mon_pr"] / B["mon_pr"] - 1)]
                    e["seasonal"] = {sn: float(100 * (np.nansum(np.where(ok, F[f"sea_{sn}_pr"], np.nan))
                                                      / np.nansum(np.where(ok, B[f"sea_{sn}_pr"], np.nan)) - 1))
                                     for sn in SEASONS}
                else:
                    e["monthly"] = [float(x) for x in F[f"mon_{v}"] - B[f"mon_{v}"]]
                    e["seasonal"] = {sn: float(np.nanmean(np.where(ok, F[f"sea_{sn}_{v}"] - B[f"sea_{sn}_{v}"], np.nan)))
                                     for sn in SEASONS}
            out[v] = e
            out[v]["_map"] = d.astype("float32")
        ext = {}
        for k in ("wet_freq", "sdii", "p95_wet", "p99_wet", "rx1day", "txx", "tnn", "hot_days"):
            b, fu = B[k], F[k]
            ok = mask & np.isfinite(b) & np.isfinite(fu)
            if k == "wet_freq":
                d = 100 * (fu - b); dom = float(np.nanmean(d[ok]))                  # percentage points
            elif k in ("txx", "tnn", "hot_days"):
                d = fu - b; dom = float(np.nanmean(d[ok]))                          # K, days/yr
            else:
                d = 100 * (fu / b - 1); dom = float(100 * (np.nanmean(fu[ok]) / np.nanmean(b[ok]) - 1))
            d = np.where(ok, d, np.nan)
            ext[k] = {"domain": dom, "base_level": float(np.nanmean(b[ok])), "future_level": float(np.nanmean(fu[ok])),
                      "_map": d.astype("float32")}
        out["extremes"] = ext
    return out


def strip_maps(d):
    if isinstance(d, dict):
        return {k: strip_maps(v) for k, v in d.items() if not k.startswith("_")}
    return d


def flat_metrics(m):
    """change_metrics output -> {metric name: value}"""
    r = {}
    for v in VARS:
        u = "%" if v == "pr" else "K"
        for k in ("domain", "block_slope_vs_gcm", "block_r_vs_gcm", "block_mean_diff_vs_gcm", "block_rmsd_vs_gcm",
                  "subgrid_std", "subgrid_r_elev_anom", "subgrid_slope_per_km"):
            r[f"d{v} {k}" + (f" ({u})" if k in ("domain", "block_mean_diff_vs_gcm", "block_rmsd_vs_gcm", "subgrid_std") else
                              f" ({u}/km)" if k == "subgrid_slope_per_km" else "")] = m[v][k]
        for lab, x in m[v]["elevation"].items():
            r[f"d{v} elev {lab} ({u})"] = x
        for sn, x in m[v].get("seasonal", {}).items():
            r[f"d{v} {sn} ({u})"] = x
    units = {"wet_freq": "pp", "sdii": "%", "p95_wet": "%", "p99_wet": "%", "rx1day": "%", "txx": "K", "tnn": "K", "hot_days": "d/yr"}
    for k, e in m["extremes"].items():
        r[f"d{k} ({units[k]})"] = e["domain"]
    r["hot_days base (d/yr)"] = m["extremes"]["hot_days"]["base_level"]
    return r


def group(names):
    g = defaultdict(list)
    for n in names:
        mm = SEED_RE.match(n)
        g[mm.group("base") if mm else n].append(n)
    return dict(g)


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--scenarios", nargs="+", default=["ssp245", "ssp585"])
    ap.add_argument("--base", nargs=2, type=int, default=(1995, 2014), metavar=("FIRST", "LAST"))
    ap.add_argument("--windows", nargs="+", default=["2021-2040", "2041-2060", "2081-2100"])
    ap.add_argument("--variant", default="anchored")
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--extra-variant", default=None,
                    help="also analyse --extra-arms from this variant's directories (e.g. 'anchored'), "
                         "so a frozen-hybrid analysis can be compared with the CNN in one table")
    ap.add_argument("--extra-arms", nargs="*", default=[])
    ap.add_argument("--tp-arms", nargs="*", default=[],
                    help="also analyse these runs with TREND-PRESERVING block temperature (post-processing): each "
                         "day's 1-deg block mean of tas is replaced by the GCM's plus the run's historical "
                         "block-month offset (tasmax, tasmin shifted alike); rain untouched. Sources tp_<run>")
    ap.add_argument("--tag", default="", help="suffix of the output directory")
    ap.add_argument("--rain-fix", action="store_true",
                    help="Oct 31: v7i rain at rain-table sigma 2 via the factor of 6_apply/rain_sigma_factor.py (sigma-1 files only)")
    ap.add_argument("--qdm-store", default=None,  # Nov 15: any store name (val, proj, val_qa, splitb_qa_f8197, ...)
                    help="Nov 5: runs with a wet-day amount QDM (rd4) read pr_stoch from 6_apply/rd4_qdm_store.py's store "
                         "(piml/stochqdm.py; windows 1995-2014, 2041-2060, 2081-2100); other runs unchanged")
    ap.add_argument("--series-first", type=int, default=1981)
    ap.add_argument("--skip-input-distance", action="store_true")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--from-cache", action="store_true",
                    help="Oct 31: daily fields deleted - rebuild summary/maps from the existing cache/*.pkl of the output folder "
                         "(every source cache must exist; --arms required; mask from cache/mask.npy)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import netCDF4
    import xarray as xr
    import yaml

    pc = yaml.safe_load(open(a.config))["piml"]
    model = a.model or pc["models"][0]
    member = pc["train"].get("member", "merra2")
    inter = Path(pc["intermediate_dir"]); f = int(pc.get("coarse_factor", 10))
    root = Path(a.out_dir) if a.out_dir else Path(pc["output_dir"]) / "downscaled"
    suf = f"_{a.variant}" if a.variant else ""
    dirs = {s: root / f"{model}_{s}{suf}" for s in ["historical"] + a.scenarios}
    if a.from_cache:
        if not a.arms or a.extra_arms or a.tp_arms:
            log.error("--from-cache needs --arms and no --extra-arms/--tp-arms"); return 1
        runs = sorted(a.arms)
    else:
        for s, d in dirs.items():
            if not d.is_dir():
                log.error("missing %s", d); return 1
        runs = sorted(x.name for x in dirs["historical"].iterdir() if x.is_dir() and _nc(x))
    if a.arms:
        runs = [r for r in runs if r in a.arms]
    for s in ([] if a.from_cache else a.scenarios):
        miss = [r for r in runs if not (dirs[s] / r).is_dir()]
        if miss:
            log.error("%s: runs missing for %s: %s", dirs[s], s, miss); return 1
    run_dirs = {r: dirs for r in runs}
    if a.extra_variant and a.extra_arms:
        xs = f"_{a.extra_variant}"
        xd = {s: root / f"{model}_{s}{xs}" for s in ["historical"] + a.scenarios}
        for r in a.extra_arms:
            if r in run_dirs:
                log.error("%s is in both variants", r); return 1
            for s, d in xd.items():
                if not (d / r).is_dir():
                    log.error("missing %s", d / r); return 1
            run_dirs[r] = xd
        runs = runs + list(a.extra_arms)
    src_of = {r: r for r in runs}
    for r in a.tp_arms:
        if r not in run_dirs:
            log.error("--tp-arms %s is not among the analysed runs", r); return 1
        run_dirs[f"tp_{r}"] = run_dirs[r]; src_of[f"tp_{r}"] = r
    runs = runs + [f"tp_{r}" for r in a.tp_arms]
    odir = root / f"projections_{model}{suf}{('_' + a.tag) if a.tag else ''}"
    (odir / "cache").mkdir(parents=True, exist_ok=True)

    # grid, mask, terrain - mask = cells defined in the product (training land mask)
    terrain = xr.open_dataset(inter / "piml" / "terrain.nc")
    if a.from_cache:
        mask = np.load(odir / "cache" / "mask.npy")
        H, W = mask.shape
        lat, lon = terrain["lat"].values[:H], terrain["lon"].values[:W]
    else:
        first = _nc(dirs["historical"] / runs[0])[0]
        with netCDF4.Dataset(first) as d:
            d.set_auto_mask(False)
            lat, lon = np.asarray(d["lat"][:]), np.asarray(d["lon"][:])
            mask = np.isfinite(np.asarray(d["tas"][0]))
        H, W = mask.shape
    if not np.allclose(terrain["lat"].values[:H], lat) or not np.allclose(terrain["lon"].values[:W], lon):
        log.error("terrain grid differs from the product grid"); return 1
    elev = np.asarray(terrain["elev"].values, float)[:H, :W]
    eanom = np.asarray(terrain["elev_anom"].values, float)[:H, :W]
    with netCDF4.Dataset(inter / f"gcm_{model}_tas_historical_regridded.nc") as d:
        if not np.allclose(np.asarray(d["lat"][:H]), lat) or not np.allclose(np.asarray(d["lon"][:W]), lon):
            log.error("regridded GCM grid differs from the product grid"); return 1
    if not a.from_cache:
        np.save(odir / "cache" / "mask.npy", mask)

    periods = {"base": ("historical", a.base[0], a.base[1])}
    for s in a.scenarios:
        for w in a.windows:
            y0, y1 = (int(x) for x in w.split("-"))
            periods[f"{s}:{w}"] = (s, y0, y1)
    pkey = json.dumps({k: list(v) for k, v in periods.items()}, sort_keys=True)
    log.info("%s%s: %d runs, base %d-%d, windows %s, %d land cells", model, suf, len(runs), *a.base, a.windows, int(mask.sum()))

    # 1. input distance
    idfile = odir / "input_distance.csv"
    if not a.skip_input_distance and not a.from_cache and not idfile.exists():
        # Nov 21: the stamp is read only here (a benchmark folder such as qdmbench has no training run)
        stamp = json.loads((Path(pc["output_dir"]) / f"{member}_{runs[0]}" / "run_stamp.json").read_text())
        rows = input_distance(pc, stamp, model, member, periods, list(stamp["train_years"]), H, W, mask)
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        with open(idfile, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
        log.info("wrote %s", idfile)

    # 2. per-source passes (cached)
    jobs = []
    for name in ["interp"] + runs:
        cache = odir / "cache" / f"{name}.pkl"
        ok = False
        if cache.exists():
            try:
                with open(cache, "rb") as fh:
                    c = pickle.load(fh)
                ok = json.dumps({k: list(v) for k, v in c.get("_periods", {}).items()}, sort_keys=True) == pkey
            except Exception:
                ok = False
        if ok:
            continue
        jobs.append({"name": name, "kind": "interp" if name == "interp" else "run", "model": model, "H": H, "W": W, "f": f,
                     "mask_file": str(odir / "cache" / "mask.npy"), "periods": periods,
                     "scenarios_all": ["historical"] + a.scenarios, "series_first": a.series_first,
                     "inter": str(inter), "dirs": {s: str(d / src_of.get(name, name)) for s, d in run_dirs.get(name, dirs).items()},
                     "src": src_of.get(name, name), "tp": name.startswith("tp_") and name in src_of, "cache": str(cache),
                     "rain_fix_root": str(Path(pc["output_dir"]) / "downscaled") if a.rain_fix else None,
                     "qdm": {"root": str(Path(pc["output_dir"]) / "downscaled"), "runs_root": str(pc["output_dir"]),
                             "store": a.qdm_store, "variant": a.variant}})
    t0 = time.time()
    if jobs and a.from_cache:
        log.error("--from-cache: cache missing or for other periods: %s", [j["name"] for j in jobs]); return 1
    if jobs:
        log.info("%d source pass(es) to run, %d worker(s)", len(jobs), a.workers)
        if a.workers > 1:
            with ProcessPoolExecutor(a.workers) as ex:
                for r in ex.map(source_pass, jobs):
                    log.info("  %s done (%.0fs)", r["name"], r["seconds"])
                    _tag(r["cache"], periods)
        else:
            for j in jobs:
                r = source_pass(j); _tag(r["cache"], periods)
                log.info("  %s done (%.0fs, total %.0fs)", r["name"], r["seconds"], time.time() - t0)

    # 3. metrics
    res = {}
    series = []
    with open(odir / "cache" / "interp.pkl", "rb") as fh:
        I = pickle.load(fh)
    series += I["series"]
    maps = {}
    srcs = {"interp": I}
    for r in runs:
        with open(odir / "cache" / f"{r}.pkl", "rb") as fh:
            srcs[r] = pickle.load(fh)
        series += srcs[r]["series"]
    flat = defaultdict(dict)                         # (period) -> source -> metrics
    for name, S in srcs.items():
        res[name] = {}
        for pk in periods:
            if pk == "base":
                continue
            m = change_metrics(S["periods"]["base"], S["periods"][pk], I["periods"]["base"], I["periods"][pk],
                               mask, elev, eanom, f)
            res[name][pk] = strip_maps(m)
            flat[pk][name] = flat_metrics(m)
            for v in ("tas", "tasmax", "tasmin", "dtr", "pr"):
                maps[(name, pk, f"d{v}")] = m[v]["_map"]
            for k in ("p99_wet", "rx1day", "wet_freq", "txx", "hot_days"):
                maps[(name, pk, f"d{k}")] = m["extremes"][k]["_map"]
    groups = group(runs)
    hyb = [g for g in groups if not g.startswith("cnn")]
    cnn = next((g for g in groups if g.startswith("cnn")), None)
    rows = []
    for pk in flat:
        names = list(flat[pk]["interp"])
        for mt in names:
            row = {"period": pk, "metric": mt, "interp": flat[pk]["interp"][mt]}
            vals = {}
            for g, mem in groups.items():
                xs = np.array([flat[pk][m][mt] for m in mem], float)
                vals[g] = xs
                row[f"{g}_mean"] = float(np.nanmean(xs)); row[f"{g}_sd"] = float(np.nanstd(xs, ddof=1)) if len(xs) > 1 else 0.0
                row[f"{g}_n"] = len(xs)
            if cnn:
                for g in hyb:
                    a1, a2 = vals[g], vals[cnn]
                    row[f"clear_{g}_vs_cnn"] = bool(np.nanmax(a1) < np.nanmin(a2) or np.nanmin(a1) > np.nanmax(a2))
            rows.append(row)
    with open(odir / "summary.csv", "w", newline="") as fh:
        keys = list(rows[0])
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    with open(odir / "timeseries.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(series[0])); w.writeheader(); w.writerows(series)
    (odir / "metrics.json").write_text(json.dumps({"setup": {"model": model, "variant": a.variant, "runs": runs, "extra_variant": a.extra_variant, "extra_arms": a.extra_arms,
                                                            "periods": periods, "n_land_cells": int(mask.sum()),
                                                            "hot_threshold_K": HOT, "wet_threshold_mm": WET},
                                                  "sources": res}, indent=1, default=float))
    # change maps: arm means (and seed sd for tas/pr), interp
    dv = {}
    tagp = lambda pk: pk.replace(":", "_").replace("-", "_")
    for pk in periods:
        if pk == "base":
            continue
        for k in sorted({k for (_, p, k) in maps if p == pk}):
            dv[f"interp_{tagp(pk)}_{k}"] = maps[("interp", pk, k)]
            for g, mem in groups.items():
                st = np.stack([maps[(m, pk, k)] for m in mem])
                dv[f"{g}_{tagp(pk)}_{k}"] = np.nanmean(st, 0).astype("float32")
                if k in ("dtas", "dpr") and len(mem) > 1:
                    dv[f"{g}_{tagp(pk)}_{k}_seedsd"] = np.nanstd(st, 0, ddof=1).astype("float32")
    xr.Dataset({k: (("lat", "lon"), v) for k, v in dv.items()}, coords={"lat": lat, "lon": lon},
               attrs={"description": f"{model}{suf} change vs {a.base[0]}-{a.base[1]}: dT in K, dpr/dp99/drx1day in %, "
                                     "dwet_freq in pp, dhot_days in days/yr (tasmax > 35 degC); arm = mean over seeds"}
               ).to_netcdf(odir / "change_maps.nc")
    # console table
    short = lambda g: g.replace("physics_", "").replace("_bg_v5", "")
    key_metrics = ["dtas domain (K)", "dtasmax domain (K)", "dtasmin domain (K)", "ddtr domain (K)", "dpr domain (%)",
                   "dtas block_slope_vs_gcm", "dtas block_mean_diff_vs_gcm (K)", "dpr block_slope_vs_gcm",
                   "dpr block_mean_diff_vs_gcm (%)", "dtas subgrid_std (K)", "dtas subgrid_slope_per_km (K/km)",
                   "dtasmax subgrid_slope_per_km (K/km)", "dtas elev >1500 m (K)", "dtas elev <200 m (K)",
                   "dpr subgrid_std (%)", "dwet_freq (pp)", "dsdii (%)", "dp99_wet (%)", "drx1day (%)", "dtxx (K)",
                   "dhot_days (d/yr)"]
    for pk in flat:
        print(f"\n{model}{suf} {pk} minus {a.base[0]}-{a.base[1]}  (arm: mean ± sd over seeds; * = clear vs cnn)")
        print(f"{'metric':38s}{'interp':>10s}" + "".join(f"{short(g):>18s}" for g in groups))
        for r in rows:
            if r["period"] != pk or r["metric"] not in key_metrics:
                continue
            cells = []
            for g in groups:
                star = "*" if r.get(f"clear_{g}_vs_cnn") else " "
                cells.append(f"{r[f'{g}_mean']:>9.3f} ±{r[f'{g}_sd']:5.3f}{star} ")
            print(f"{r['metric']:38s}{r['interp']:>10.3f}" + "".join(cells))
    if idfile.exists():
        print(f"\ninput distance ({idfile.name}): z, std ratio, % land cell-days above the per-cell training max")
        with open(idfile) as fh:
            for r in csv.DictReader(fh):
                if r["channel"] in ("tas", "tasmax", "tasmin", "huss", "pr", "psl", "S_kuo"):
                    ex = f"  above max {float(r['pct_above_train_max']):6.2f}%" if r.get("pct_above_train_max") else ""
                    print(f"  {r['period']:20s} {r['channel']:7s} z {float(r['z']):+6.2f}  ratio {float(r['std_ratio']):5.2f}{ex}")
    print(f"\nwrote {odir} ({time.time() - t0:.0f}s)")
    return 0


def _tag(cache, periods):
    with open(cache, "rb") as fh:
        c = pickle.load(fh)
    c["_periods"] = {k: list(v) for k, v in periods.items()}
    with open(cache, "wb") as fh:
        pickle.dump(c, fh, protocol=4)


if __name__ == "__main__":
    raise SystemExit(main())
