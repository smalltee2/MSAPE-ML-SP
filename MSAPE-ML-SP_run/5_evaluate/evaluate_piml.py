#!/usr/bin/env python3
"""
Full-domain evaluation of the trained downscalers, in PHYSICAL units.

Held-out years (namelist train.val_years, 2010-2014), MERRA-2 driving
(perfect prognosis), against AgERA5 (temperature) and CHIRPS (precipitation)
on the 0.1-deg grid, and against GHCN-D stations (original observations only).

Every source is scored on the SAME cell-days (land, target observed, every
source finite), so differences between rows are differences between methods,
not between samples.

Sources
  interp        MERRA-2 bilinearly interpolated to 0.1 deg: no downscaling
  interp_lapse  interp with WRF's standard -6.5 K/km applied to elev_anom
                (temperatures only; pr = interp). The textbook baseline.
  interp_bc     interp + per-cell MONTHLY bias correction fitted on the
                TRAINING years only (additive for T, multiplicative for pr).
                A strong CLIMATOLOGY baseline: it copies the observed 0.1-deg
                climatology but adds nothing that depends on the day's weather.
  <arm>         every trained run in piml_runs/<member>_* (physics_strict,
                physics, cnn, ...), read back from final.weights.h5 and
                run_stamp.json exactly as trained.

What each metric answers
  daily bias / RMSE / r        overall skill
  SUB-GRID r / RMSE            skill of the within-block structure alone: each
                               field minus its OWN 1-deg block mean, per day.
                               This is the part a downscaler adds; interp has
                               almost none of it.
  climatology pattern r        the mean map, and (sub-grid) its fine structure
  elevation bins               bias vs height: is the lapse rate right?
  pr extras                    wet-day frequency, SDII, p95/p99 of wet days,
                               Rx1day (mean annual maximum)
  stations                     independent point check. The gridded target at
                               the station cell is scored too ("target_grid"),
                               which is the floor any method can reach.

Run (from PIML/):
    ./msape evaluate
    ./msape evaluate --arms physics_strict physics cnn --chunk 8
    ./msape evaluate --no-bc --no-stations        (quick look)
    python 5_evaluate/evaluate_piml.py --selftest (numerical checks, no data)

Outputs in <output_dir>/eval_<member>_<years>/:
    metrics.json, table_grid.csv, table_elevation.csv, table_stations.csv,
    eval_maps.nc (annual climatologies + mean physics parameters),
    fig_elevation_bias.png, fig_clim_bias_maps.png
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
log = logging.getLogger("evaluate_piml")

TARGETS = ("tas", "tasmax", "tasmin", "pr")
EVARS = ("tas", "tasmax", "tasmin", "dtr", "pr")
GAMMA_STD = 6.5e-3                 # K/m, WRF real.exe extrapolation lapse
WET = 1.0                          # mm/day, ETCCDI wet-day threshold
MIN_DAYS = 300                     # valid days a cell needs for per-cell stats
ELEV_EDGES = [-np.inf, 200.0, 500.0, 1000.0, 1500.0, np.inf]
ELEV_LABELS = ["<200 m", "200-500 m", "500-1000 m", "1000-1500 m", ">1500 m"]
STATION_VARS = {"TMAX": "tasmax", "TMIN": "tasmin", "PRCP": "pr"}
PARAMS = ("gamma", "eps", "m", "f_up", "f_dn", "b_T", "b_P", "S_pot", "p_wet", "alpha",
          "eps_kuo", "P_kuo")
DIST_PARAMS = ("p_wet", "alpha")     # only in runs trained with pr_likelihood=bgamma
KUO_PARAMS = ("eps_kuo", "P_kuo")    # only in runs with the Kuo convective term (v5)
BASELINES = ("interp", "interp_lapse", "interp_bc")
# categorical slots, fixed order (reference palette, validated adjacent-pairs)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
          "#4a3aa7", "#e34948"]


# --------------------------------------------------------------------------
# numerics
# --------------------------------------------------------------------------
def bmean(x: np.ndarray, m: np.ndarray, f: int) -> np.ndarray:
    """Masked f x f block mean of the last two axes, broadcast back to the
    fine grid. NaN where a block has no valid cell."""
    *lead, H, W = x.shape
    m = np.broadcast_to(m, x.shape)
    xs = np.where(m, x, 0.0).astype(np.float64).reshape(*lead, H // f, f, W // f, f)
    n = m.reshape(*lead, H // f, f, W // f, f).sum((-3, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where(n > 0, xs.sum((-3, -1)) / np.maximum(n, 1), np.nan)
    return np.repeat(np.repeat(b, f, -2), f, -1)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def r_from_sums(n, sp, so, spp, soo, spo):
    """Pearson r from running sums (element-wise); NaN where undefined."""
    with np.errstate(invalid="ignore", divide="ignore"):
        mp, mo = sp / n, so / n
        cov = spo / n - mp * mo
        vp, vo = spp / n - mp * mp, soo / n - mo * mo
        return cov / np.sqrt(vp * vo)


class ObsAcc:
    """Running sums of the observations for one variable."""

    def __init__(self, H, W):
        self.n = np.zeros((H, W)); self.so = np.zeros((H, W)); self.soo = np.zeros((H, W))
        self.cn = np.zeros((12, H, W)); self.co = np.zeros((12, H, W))
        self.sub = np.zeros(3)          # n, sum d, sum d^2  (sub-grid deviations)


class SrcAcc:
    """Running sums of one source against the observations, one variable."""

    def __init__(self, H, W):
        self.sp = np.zeros((H, W)); self.spp = np.zeros((H, W))
        self.spo = np.zeros((H, W)); self.se2 = np.zeros((H, W))
        self.cp = np.zeros((12, H, W))
        self.sub = np.zeros(4)          # sum d, sum d^2, sum d*do, sum (d-do)^2


def accumulate(ob: ObsAcc, acc: dict, o: np.ndarray, preds: dict,
               M: np.ndarray, month: np.ndarray, f: int) -> None:
    """Add one chunk (T,H,W) for one variable. M is the common valid mask."""
    Mf = M.astype(np.float64)
    o0 = np.where(M, o, 0.0).astype(np.float64)
    ob.n += Mf.sum(0); ob.so += o0.sum(0); ob.soo += (o0 * o0).sum(0)
    for mm in np.unique(month):
        s = month == mm
        ob.cn[mm] += Mf[s].sum(0); ob.co[mm] += o0[s].sum(0)
    do = np.where(M, o - bmean(o, M, f), 0.0)
    ob.sub += [Mf.sum(), do.sum(), (do * do).sum()]
    for k, p in preds.items():
        a = acc[k]
        p0 = np.where(M, p, 0.0).astype(np.float64)
        a.sp += p0.sum(0); a.spp += (p0 * p0).sum(0)
        a.spo += (p0 * o0).sum(0); a.se2 += ((p0 - o0) ** 2).sum(0)
        for mm in np.unique(month):
            a.cp[mm] += p0[month == mm].sum(0)
        dp = np.where(M, p - bmean(p, M, f), 0.0)
        a.sub += [dp.sum(), (dp * dp).sum(), (dp * do).sum(), ((dp - do) ** 2).sum()]


def summarise(ob: ObsAcc, a: SrcAcc, f: int, elev: np.ndarray, relative: bool):
    """Scalar metrics + per-cell maps for one (source, variable)."""
    n = ob.n
    ok = n >= MIN_DAYS
    N = n[ok].sum()
    so, sp = ob.so[ok].sum(), a.sp[ok].sum()
    out = {"n_cell_days": int(N), "n_cells": int(ok.sum())}
    out["bias"] = float((sp - so) / N)
    if relative:
        out["bias_pct"] = float(100 * (sp / so - 1))
    out["rmse"] = float(np.sqrt(a.se2[ok].sum() / N))
    out["mae_proxy_note"] = None
    r = r_from_sums(n, a.sp, ob.so, a.spp, ob.soo, a.spo)
    with warnings.catch_warnings():          # a constant field has no r
        warnings.simplefilter("ignore", RuntimeWarning)
        out["daily_r_median_cell"] = float(np.nanmedian(r[ok]))
    # sub-grid, pooled over cell-days
    ns, sdo, sdo2 = ob.sub
    sdp, sdp2, sdpdo, se2 = a.sub
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sdpdo / ns - (sdp / ns) * (sdo / ns)
        vp, vo = sdp2 / ns - (sdp / ns) ** 2, sdo2 / ns - (sdo / ns) ** 2
        out["subgrid_r"] = float(cov / np.sqrt(vp * vo))
    out["subgrid_rmse"] = float(np.sqrt(se2 / ns))
    out["subgrid_std_ratio"] = float(np.sqrt(vp / vo)) if vo > 0 else float("nan")
    # climatology (annual mean over valid days)
    with np.errstate(invalid="ignore", divide="ignore"):
        cp = np.where(ok, a.sp / n, np.nan); co = np.where(ok, ob.so / n, np.nan)
    out["clim_pattern_r"] = pearson(cp, co)
    out["clim_rmse"] = float(np.sqrt(np.nanmean((cp - co) ** 2)))
    dcp, dco = cp - bmean(cp, ok, f), co - bmean(co, ok, f)
    out["clim_subgrid_r"] = pearson(dcp, dco)
    out["clim_subgrid_std_ratio"] = float(np.nanstd(dcp) / np.nanstd(dco))
    if relative:      # JJAS monsoon climatology
        js = slice(5, 9)
        with np.errstate(invalid="ignore", divide="ignore"):
            nj = ob.cn[js].sum(0)
            cpj = np.where(ok, a.cp[js].sum(0) / nj, np.nan)
            coj = np.where(ok, ob.co[js].sum(0) / nj, np.nan)
        out["clim_jjas_pattern_r"] = pearson(cpj, coj)
        out["clim_jjas_subgrid_r"] = pearson(cpj - bmean(cpj, ok & np.isfinite(cpj), f),
                                             coj - bmean(coj, ok & np.isfinite(coj), f))
    del out["mae_proxy_note"]
    # elevation bins: cell-wise climatological bias and daily RMSE
    with np.errstate(invalid="ignore", divide="ignore"):
        rm = np.sqrt(a.se2 / n)
    bins = []
    for lo, hi, lab in zip(ELEV_EDGES[:-1], ELEV_EDGES[1:], ELEV_LABELS):
        s = ok & (elev >= lo) & (elev < hi)
        if s.sum() == 0:
            bins.append({"bin": lab, "n_cells": 0}); continue
        d = {"bin": lab, "n_cells": int(s.sum()),
             "bias": float(np.nanmean(cp[s] - co[s])), "rmse": float(np.nanmean(rm[s]))}
        if relative:
            d["bias_pct"] = float(100 * (np.nansum(cp[s]) / np.nansum(co[s]) - 1))
        bins.append(d)
    out["elevation"] = bins
    return out, cp, co


def pr_extremes(O: np.ndarray, P: np.ndarray, years: np.ndarray, ok: np.ndarray) -> dict:
    """Wet-day and extreme indices, per cell then domain-aggregated.
    O, P (T,H,W) with NaN outside the valid mask; ok (H,W) cells to score."""
    def idx(X):
        valid = np.isfinite(X)
        wet = valid & (X >= WET)
        with np.errstate(invalid="ignore", divide="ignore"):
            freq = wet.sum(0) / valid.sum(0)
            sdii = np.where(wet, X, 0).sum(0) / wet.sum(0)
            Xw = np.where(wet, X, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                if ok.any():
                    p95, p99 = np.nanpercentile(Xw[:, ok], [95, 99], axis=0)
                else:                       # short debug runs: no cell has MIN_DAYS
                    p95 = p99 = np.zeros(0)
                rx = np.nanmean(np.stack([np.nanmax(X[years == y], 0)
                                          for y in np.unique(years)]), 0)
        q95 = np.full(ok.shape, np.nan); q99 = np.full(ok.shape, np.nan)
        q95[ok], q99[ok] = p95, p99
        return {"wet_freq": freq, "sdii": sdii, "p95_wet": q95, "p99_wet": q99, "rx1day": rx}

    io, ip = idx(O), idx(P)
    out = {}
    for k in io:
        a, b = np.where(ok, ip[k], np.nan), np.where(ok, io[k], np.nan)
        d = {"obs_mean": float(np.nanmean(b)), "src_mean": float(np.nanmean(a)),
             "pattern_r": pearson(a, b)}
        if k == "wet_freq":
            d["bias_pp"] = 100 * (d["src_mean"] - d["obs_mean"])
        else:
            d["bias_pct"] = 100 * (d["src_mean"] / d["obs_mean"] - 1)
        out[k] = d
    return out


# --------------------------------------------------------------------------
# trained arms
# --------------------------------------------------------------------------
class Arm:
    """A trained run, rebuilt from its run_stamp.json and final weights."""

    def __init__(self, name: str, run_dir: Path, cf: int, width: int,
                 static_channels: tuple, weights: str = "final.weights.h5"):
        import tensorflow as tf
        from piml.batching import phys_keys
        from piml.patches import Normaliser
        from piml.training import build_model, build_physics_model
        st = json.loads((run_dir / "run_stamp.json").read_text())
        self.name, self.arch = name, st["arch"]
        # Each run carries its OWN channel set (v5 added uas, vas and S_kuo),
        # read from its stamp; the evaluation builds that run's inputs by
        # name, in the recorded order. A stamp that is not self-consistent,
        # or statics that differ from the data, would feed channels into the
        # wrong filters - refuse.
        self.pred_ch = tuple(st["predictor_channels"])
        # v7e: a run may use the smooth terrain statics; its stamp lists its own static channels, and the caller
        # builds this run's static stack with Arm.static_stack(terrain)
        self.static_channels = tuple(st.get("static_channels") or static_channels)
        static_channels = self.static_channels
        self.aux = self.pred_ch + ("elev", "elev_anom", "land_frac")
        # v7h: the driver's surface height follows the statics; the CALLER sets arm.zdrv (H, W) for the driving model
        # (intermediate/piml/zdrv_<model>.nc) and predict() appends it, so A is built as for any other run
        self.needs_zdrv = bool(st.get("driver_orog_file"))
        self.zdrv = None
        if self.needs_zdrv:
            self.aux = self.aux + ("z_drv",)
        self.land_only = bool(st.get("driver_land_only", False))
        self.pr_trunc = st.get("pr_trunc") or None
        # v7 place-and-season runs index learned tables by cell, block and
        # month: those channels are appended in predict() (needs `months`)
        self.ps = st.get("place_season") or None
        if self.ps:
            from piml.batching import PLACE_SEASON, place_ids
            self.aux = self.aux + PLACE_SEASON
            hb, wb = self.ps["grid"]
            self.ids = place_ids(*self.ps["full_grid"], int(self.ps["coarse_factor"]))[:, :hb, :wb]
        self.xch = self.pred_ch + tuple(static_channels)
        if tuple(st["aux_channels"]) != self.aux:
            raise ValueError(f"{name}: stamp aux channels {st['aux_channels']} != {list(self.aux)}")
        if tuple(st["input_channels"][:-1]) != self.xch:
            raise ValueError(f"{name}: input channels {st['input_channels'][:-1]} != data {list(self.xch)}")
        self.use_kuo = bool(st.get("use_kuo", False))
        f32 = lambda k: np.asarray(st[k], dtype="float32")
        self.nx = Normaliser(f32("norm_mean_x"), f32("norm_std_x"),
                             tuple(int(c) for c in st["norm_log_channels_x"]))
        ny = Normaliser(f32("norm_mean_y"), f32("norm_std_y"),
                        (list(st["target_channels"]).index("pr"),), f32("norm_raw_std_y"))
        self.hide = tuple(st.get("hidden_from_trunk") or ()) if self.arch == "physics" else ()
        self.c = int(st["channels"])
        # rain likelihood the run was trained with; runs from before the
        # Bernoulli-gamma change have no key and used log1p-MSE
        self.lik = st.get("pr_likelihood", "log_mse")
        # which driving-rain file the run was trained on ("pr" = raw driver,
        # "prbc-qm" / "prbc-ratio" = block-corrected, 3_inputs/build_pr_driver_bc.py)
        self.pr_driver = st.get("pr_driver", "pr")
        z1 = tf.zeros((1, 2 * cf, 2 * cf, 1))
        zc = tf.zeros((1, 2 * cf, 2 * cf, self.c))
        if self.arch == "physics":
            self.model = build_physics_model(
                self.c, ny, coarse_factor=cf, width=width,
                residual_max_K=float(st.get("residual_max_K") or 0.0),
                m_range=tuple(st.get("m_range") or (0.2, 3.0)), pr_likelihood=self.lik,
                w_pr_mass=float(st.get("w_pr_mass") or 0.0),
                w_pr_budget=float(st.get("w_pr_budget") or 0.0), use_kuo=self.use_kuo,
                place_season=self.ps)
            self.model({"fields": zc, "phys": {k: z1 for k in phys_keys(self.aux)}})
            cb = st.get("core_bounds")
            if cb:
                import math as _m
                core = self.model.core
                have = {"bT_max": core.bT_max, "bP_max_ratio": _m.exp(core.lnbP),
                        "f_range": list(core.f_range), "rh_crit": core.rh_crit,
                        "alpha_range": list(core.alpha_range), "m_range": list(core.m_range)}
                bad = {k: (cb[k], have[k]) for k in cb if not np.allclose(cb[k], have[k])}
                if bad:
                    raise ValueError(f"{name}: physics-core bounds differ from the trained run: {bad}")
        else:
            self.model = build_model(self.c, ny, coarse_factor=cf, width=width,
                                     pr_likelihood=self.lik,
                                     w_pr_mass=float(st.get("w_pr_mass") or 0.0),
                                     w_pr_budget=float(st.get("w_pr_budget") or 0.0),
                                     place_season=self.ps)
            self.model({"fields": zc, "elev_anom": z1, "baseline": z1,
                        **({"cell_id": z1, "month": z1} if self.ps else {})})
        with warnings.catch_warnings():      # the optimiser state is not needed
            warnings.filterwarnings("ignore", message=".*Skipping variable loading for optimizer.*")
            self.model.load_weights(str(run_dir / weights))
        self.stamp = st
        # Nov 4 (rain-tail task A3/A5): optional wet-day amount quantile-delta adjustment of the stochastic draw
        # (piml/raintail.py), fitted per run on 1981-2009 by 4_train/fit_raintail_qdm.py; applied over the whole period
        self.qdm = None
        q = st.get("pr_tail_qdm")
        if q:
            z = np.load(run_dir / q["file"])
            self.qdm = {"lf": z["lf"], "idx": z["idx"], "grid": tuple(int(g) for g in z["grid"])}
        log.info("arm %-16s arch=%s strict=%s hidden=%s channels=%d pr=%s",
                 name, self.arch, st.get("physics_strict"), list(self.hide), self.c, self.lik)

    def static_stack(self, terrain, H, W):
        """This run's static input channels (block-based or smooth, per its stamp), (C, H, W)."""
        miss = [c for c in self.static_channels if c not in terrain]
        if miss:
            raise KeyError(f"{self.name}: terrain.nc lacks {miss} (3_inputs/add_smooth_statics.py)")
        return np.stack([np.asarray(terrain[c].values, "float32")[:H, :W] for c in self.static_channels], 0)

    def predict(self, X, Y, A, aux, xch, fix=None, months=None):
        """fix: optional {"bT_fix", "bP_fix", "ek_fix"} -> (n, H, W) arrays of
        frozen block corrections (physics arch only; physics_core).
        months: calendar month (1-12) of each day, required for v7
        place-and-season runs; A is then the block-aligned grid from the origin."""
        from piml.batching import month_channel, smooth_driver, to_physics_batch
        from piml.training import to_model_batch
        if self.needs_zdrv:
            if self.zdrv is None:
                raise ValueError(f"{self.name}: trained with the driver height; set arm.zdrv = zdrv_<model>.nc first")
            if self.zdrv.shape != A.shape[-2:]:
                raise ValueError(f"{self.name}: zdrv {self.zdrv.shape} != grid {A.shape[-2:]}")
            if A.shape[1] != len(self.pred_ch) + 3:
                raise ValueError(f"{self.name}: A has {A.shape[1]} channels, expected predictors + 3 statics")
            A = np.concatenate([A, np.repeat(self.zdrv[None, None].astype("float32"), A.shape[0], 0)], 1)
        ds_ = float(self.stamp.get("driver_sigma") or 0.0)
        if ds_:                      # v7f: feed the run exactly as trained (driver channels blurred, X and A alike)
            land = None
            if self.land_only:       # v7h: land-only blur with the same land mask as training (land_frac > 0)
                land = A[0, list(self.aux).index("land_frac")] > 0
            X = smooth_driver(X, self.xch, ds_, land)
            A = smooth_driver(A, self.aux, ds_, land)
        if self.ps:
            if months is None:
                raise ValueError(f"{self.name}: place-and-season run, predict() needs months")
            if tuple(A.shape[-2:]) != tuple(self.ids.shape[-2:]):
                raise ValueError(f"{self.name}: grid {A.shape[-2:]} != trained table grid {self.ids.shape[-2:]}")
            n = A.shape[0]
            A = np.concatenate([A, np.repeat(self.ids[None], n, 0),
                                month_channel(months, *A.shape[-2:])], 1)
        Xn = self.nx.forward(X)
        if self.arch == "physics":
            x, _ = to_physics_batch(Xn, Y, A, aux, TARGETS, x_channels=xch,
                                    hide_from_trunk=self.hide)
            if fix:
                x["phys"] = dict(x["phys"])
                for k, v in fix.items():
                    x["phys"][k] = np.ascontiguousarray(np.asarray(v, "float32")[..., None])
            self._check(x["fields"])
            fields, params = self.model(x, training=False)
            par = {k: np.asarray(params[k])[..., 0] for k in PARAMS}
        else:
            x, _ = to_model_batch(Xn, Y, A, TARGETS, aux)
            self._check(x["fields"])
            fields, par = self.model(x, training=False), None
            if self.lik == "bgamma":
                par = {k: np.asarray(fields[k])[..., 0] for k in DIST_PARAMS}
        return {v: np.asarray(fields[v])[..., 0] for v in TARGETS}, par

    def sample_pr(self, mean, par, rng):
        """One stochastic realisation from the Bernoulli-gamma around the
        physics mean. Cells are sampled independently: right for cell-scale
        statistics (wet-day frequency, percentiles, Rx1day), not for area
        totals, and not block-conserved."""
        p = np.clip(par["p_wet"], 1e-3, 1 - 1e-3)
        a = np.maximum(par["alpha"], 1e-3)
        theta = np.maximum(mean, 0.05) / (p * a)
        u = rng.random(mean.shape)   # drawn first, as before: the stream of existing runs is unchanged
        x = rng.gamma(a, theta)
        if self.pr_trunc:            # v7h (Oct 25 audit): bounded tail - min(gamma quantile q, absolute cap)
            from scipy.special import gammaincinv
            q, cap = float(self.pr_trunc["q"]), float(self.pr_trunc["cap_mm"])
            x = np.minimum(x, np.minimum(gammaincinv(a, q) * theta, cap))
        return np.where(u < p, x, 0.0).astype("float32")

    def _check(self, fields):
        if fields.shape[-1] != self.c:
            raise ValueError(f"{self.name}: built {fields.shape[-1]} input channels, "
                             f"trained on {self.c}")


def _conv_sfx(stamps):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "6_apply"))
    from apply_piml import conv_suffix
    return conv_suffix(stamps)


def load_zdrv(pdir, model, H, W):
    """v7h: the driving model's surface height on the block-aligned grid (3_inputs/build_driver_orog.py)."""
    import xarray as xr
    f = Path(pdir) / f"zdrv_{model}.nc"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing: run 3_inputs/build_driver_orog.py for {model}")
    with xr.open_dataset(f) as ds:
        return np.asarray(ds["z_drv"].values, "float32")[:H, :W]


def discover_arms(out_dir: Path, member: str, wanted) -> dict:
    found = {}
    for d in sorted(out_dir.glob(f"{member}_*")):
        if (d / "run_stamp.json").exists() and (d / "final.weights.h5").exists():
            found[d.name[len(member) + 1:]] = d
    if wanted:
        miss = [w for w in wanted if w not in found]
        if miss:
            raise SystemExit(f"arm(s) {miss} not found in {out_dir} (have {sorted(found)})")
        found = {w: found[w] for w in wanted}
    return found


# --------------------------------------------------------------------------
# baselines
# --------------------------------------------------------------------------
def fit_bc(src, train_dates, H, W, cache: Path):
    """Per-cell monthly corrections from the TRAINING years: additive for
    temperature, multiplicative for pr (ratio of monthly totals, clipped to
    [0.1, 10])."""
    if cache.exists():
        z = np.load(cache)
        log.info("bias correction: cached %s", cache.name)
        return {k: z[k] for k in z.files}
    so = {v: np.zeros((12, H, W)) for v in TARGETS}
    sp = {v: np.zeros((12, H, W)) for v in TARGETS}
    cn = {v: np.zeros((12, H, W)) for v in TARGETS}
    t0 = time.time()
    for y in sorted(set(train_dates.year)):
        d = train_dates[train_dates.year == y]
        mon = d.month.values - 1
        for v in TARGETS:
            o = src._t[v].sel(time=d).values[:, :H, :W]
            p = src._p[v].sel(time=d).values[:, :H, :W]
            M = np.isfinite(o) & np.isfinite(p)
            o0, p0 = np.where(M, o, 0.0), np.where(M, p, 0.0)
            for mm in range(12):
                s = mon == mm
                so[v][mm] += o0[s].sum(0); sp[v][mm] += p0[s].sum(0); cn[v][mm] += M[s].sum(0)
        log.info("  bias-correction fit %d (%.0fs)", y, time.time() - t0)
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for v in ("tas", "tasmax", "tasmin"):
            out[v] = np.where(cn[v] >= 30, (so[v] - sp[v]) / cn[v], 0.0)
        r = np.where((cn["pr"] >= 30) & (sp["pr"] > 0), so["pr"] / sp["pr"], 1.0)
        out["pr"] = np.clip(np.nan_to_num(r, nan=1.0), 0.1, 10.0)
    np.savez_compressed(cache, **out)
    return out


# --------------------------------------------------------------------------
# stations
# --------------------------------------------------------------------------
PR_MIN_COVERAGE = 0.8    # station PRCP needs >= 80% of days: several Thai/Lao
                         # records keep mostly RAIN days as original data (dry
                         # days gap-filled), which would score only wet days


def load_stations(sdir: Path, lat, lon, landmask, dates: pd.DatetimeIndex, elev):
    """Quality-controlled GHCN-D stations (piml.stations) inside the evaluated
    land grid, with daily series over `dates` (units: K and mm/day)."""
    from piml.stations import read_stations
    H, W = landmask.shape
    rows, drop = [], {"outside_grid_or_sea": 0, "pr_incomplete": 0}
    for st in read_stations(sdir):
        i, j = int(np.argmin(np.abs(lat[:H] - st["lat"]))), int(np.argmin(np.abs(lon[:W] - st["lon"])))
        if abs(lat[i] - st["lat"]) > 0.06 or abs(lon[j] - st["lon"]) > 0.06 or not landmask[i, j]:
            drop["outside_grid_or_sea"] += 1
            continue
        rec = {k: st[k] for k in ("station", "name", "lat", "lon", "elev")}
        rec.update(i=i, j=j, cell_elev=float(elev[i, j]))
        for sv, gv in STATION_VARS.items():
            x = st.get(sv)
            if x is None:
                continue
            x = x[(x.index >= dates[0]) & (x.index <= dates[-1] + pd.Timedelta(days=1))]
            if gv == "pr" and len(x) < PR_MIN_COVERAGE * len(dates):
                drop["pr_incomplete"] += 1
                continue
            if len(x) >= 100:
                rec[gv] = x + 273.15 if gv != "pr" else x
        if any(v in rec for v in ("tasmax", "tasmin", "pr")):
            rows.append(rec)
    log.info("stations used: %d  (dropped: %s)", len(rows), drop)
    return rows, drop


def station_metrics(stations, series: dict, dates: pd.DatetimeIndex) -> tuple:
    """series[source][var] -> (T, n_stations) arrays aligned with `dates`.
    Every source is scored on the pairs where the station AND every source
    are finite, so all rows share one sample.

    Precipitation day convention: a GHCN-D daily total is usually the 24 h
    ending at the morning observation, i.e. mostly the PREVIOUS day's rain.
    The lag (station day = grid day + L, L in -1..+1) is chosen ONCE for the
    whole network from the gridded target's median correlation - never per
    station, never per source - and the same shift is applied to every row."""
    out, lag_info = [], {}
    srcs = list(series)
    for gv in ("tasmax", "tasmin", "pr"):
        idx = [k for k, s in enumerate(stations) if gv in s]
        if not idx:
            continue
        P = {s: series[s][gv][:, idx] for s in srcs}

        def obs_at(L):
            ob = np.full((len(dates), len(idx)), np.nan)
            for c, k in enumerate(idx):
                ob[:, c] = stations[k][gv].reindex(dates + pd.Timedelta(days=L)).values
            return ob

        L = 0
        if gv == "pr":
            rl = {}
            for lag in (-1, 0, 1):
                ob = obs_at(lag)
                rl[lag] = float(np.nanmedian([pearson(P["target_grid"][:, c], ob[:, c])
                                              for c in range(len(idx))]))
            L = max(rl, key=rl.get)
            lag_info = {"pr_lag_days_station_minus_grid": L,
                        "target_grid_median_r_by_lag": rl}
        ob = obs_at(L)
        M = np.isfinite(ob)
        for s in srcs:
            M &= np.isfinite(P[s])
        dz = np.array([stations[k]["elev"] - stations[k]["cell_elev"] for k in idx])
        use = M.sum(0) >= 100
        for s in srcs:
            p = np.where(M, P[s], np.nan)[:, use]
            o = np.where(M, ob, np.nan)[:, use]
            d = {"var": gv, "source": s, "n_stations": int(use.sum()),
                 "n_pairs": int(np.isfinite(o).sum()), "bias": float(np.nanmean(p - o)),
                 "mae": float(np.nanmean(np.abs(p - o))),
                 "rmse": float(np.sqrt(np.nanmean((p - o) ** 2))),
                 "r_median_station": float(np.nanmedian(
                     [pearson(p[:, c], o[:, c]) for c in range(p.shape[1])] or [np.nan])),
                 "mean_abs_station_minus_cell_elev_m": float(np.nanmean(np.abs(dz[use])))}
            if gv == "pr":
                ok = np.isfinite(o)
                d["bias_pct"] = float(100 * (np.nansum(p) / np.nansum(o) - 1))
                d["wet_freq_bias_pp"] = float(100 * ((p[ok] >= WET).mean() - (o[ok] >= WET).mean()))
                d["lag_days"] = L
            out.append(d)
    return out, lag_info


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def figures(res: dict, maps: dict, obsclim: dict, lat, lon, odir: Path, sources):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:                                  # pragma: no cover
        log.warning("matplotlib unavailable (%s): figures skipped", e)
        return
    ink, ink2, grid = "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": ink2, "axes.labelcolor": ink,
                         "xtick.color": ink2, "ytick.color": ink2, "axes.titlesize": 10,
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    col = {s: COLORS[i % len(COLORS)] for i, s in enumerate(sources)}

    # 1. bias by elevation bin
    panels = [("tas", "bias", "tas bias (K)"), ("tasmax", "bias", "tasmax bias (K)"),
              ("tasmin", "bias", "tasmin bias (K)"), ("pr", "bias_pct", "pr bias (%)")]
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.0), layout="constrained")
    nb, ns = len(ELEV_LABELS), len(sources)
    w = 0.8 / ns
    for ax, (v, key, title) in zip(axs, panels):
        for k, s in enumerate(sources):
            el = res["grid"][v][s]["elevation"]
            y = [b.get(key, np.nan) for b in el]
            ax.bar(np.arange(nb) + (k - (ns - 1) / 2) * w, y, w * 0.9, color=col[s], label=s)
        ax.axhline(0, color=ink2, lw=0.8)
        ax.set_xticks(np.arange(nb), [b.replace(" m", "") for b in ELEV_LABELS], rotation=30)
        ax.set_xlabel("elevation (m)"); ax.set_title(title, loc="left")
        ax.grid(axis="y", color=grid, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="outside lower center", ncol=len(sources))
    fig.suptitle("Climatological bias by elevation, held-out years", x=0.01, ha="left")
    fig.savefig(odir / "fig_elevation_bias.png", dpi=150)
    plt.close(fig)

    # 2. annual climatology bias maps (tasmin K, pr %), one row per source
    ext = [lon[0], lon[len(maps[sources[0]]["tas"][0]) - 1], lat[0],
           lat[len(maps[sources[0]]["tas"]) - 1]]
    fig, axs = plt.subplots(len(sources), 3, figsize=(10, 3.1 * len(sources)),
                            constrained_layout=True, squeeze=False)
    cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("#e4e3df")
    specs = [("tasmin", False, "tasmin bias (K)", 3.0), ("tasmax", False, "tasmax bias (K)", 3.0),
             ("pr", True, "pr bias (%)", 60.0)]
    for r_, s in enumerate(sources):
        for c_, (v, rel, title, lim) in enumerate(specs):
            with np.errstate(invalid="ignore", divide="ignore"):
                d = maps[s][v] - obsclim[v]
                if rel:
                    d = 100 * d / np.maximum(obsclim[v], 0.1)
            im = axs[r_, c_].imshow(d, origin="lower", extent=ext, cmap=cmap,
                                    vmin=-lim, vmax=lim, interpolation="nearest")
            axs[r_, c_].set_title(f"{s}: {title}", loc="left", fontsize=9)
            axs[r_, c_].tick_params(labelsize=7)
            if r_ == len(sources) - 1:
                fig.colorbar(im, ax=axs[:, c_], orientation="horizontal", shrink=0.8, pad=0.01)
    fig.savefig(odir / "fig_clim_bias_maps.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--arms", nargs="*", default=None,
                    help="run tags under piml_runs/<member>_<tag> (default: every finished run)")
    ap.add_argument("--years", nargs="*", type=int, default=None,
                    help="evaluation years (default: namelist train.val_years)")
    ap.add_argument("--chunk", type=int, default=8, help="days per forward pass")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--width", type=int, default=None, help="trunk width (default: namelist)")
    ap.add_argument("--no-bc", action="store_true", help="skip the interp_bc baseline")
    ap.add_argument("--bc-factors", default=None,
                    help="use these per-cell monthly bias-correction factors (an existing bc_factors_<y0>-<y1>.npz) "
                         "instead of fitting them; needed when the intermediates hold only the evaluation years")
    ap.add_argument("--no-stations", action="store_true")
    ap.add_argument("--stations", default=None,
                    help="GHCN-D folder (default ../obs_validation/ghcnd_original_ncei; the filled set has drifting dates, Oct 29)")
    ap.add_argument("--max-days", type=int, default=None, help="debug: stop after N days")
    ap.add_argument("--smooth-blocks", action="store_true",
                    help="physics arms: inference-time smooth block reconstruction (Oct 22, option 2)")
    ap.add_argument("--map-sigma", type=float, default=None,
                    help="inference only (Oct 29): blur of the physics arms' cell x month tables in cells, replacing the "
                         "trained map_sigma (the v7i m table carries 1-deg east-west edges; diag_trace_stripes.py)")
    ap.add_argument("--map-sigma-pr", type=float, default=None,
                    help="inference only (Oct 30): blur of the RAIN tables only (m column, p_wet/alpha tables) in cells; "
                         "the temperature tables keep map_sigma (trained or --map-sigma)")
    # Nov 22 (TASK_attribution A1): application-only ablation of the learned sub-grid terms of the physics core
    ap.add_argument("--ablate", nargs="+", default=None, choices=("cT", "rT", "g", "m0"),
                    help="physics place-and-season runs: set the cell x month temperature map c_T to 0 (cT), the trunk "
                         "residual r_T to 0 (rT), the half-range factors g_up = g_dn = 1 (g), the rain redistribution "
                         "factor m0 = 1 (m0); default off = the trained model")
    ap.add_argument("--tag-suffix", default="",
                    help="appended to the output folder eval_<member>_<years> (e.g. _v7), so a "
                         "separate set of arms does not overwrite an existing evaluation")
    ap.add_argument("--save-stoch", action="store_true",
                    help="Nov 4: also write pr_stoch_<arm>.npz (land-compressed draw, CHIRPS, years, months) for the "
                         "rain-tail gate diagnostics (5_evaluate/gate_raindist.py: CDD/CWD, countries)")
    ap.add_argument("--extra-source", nargs="*", default=[], metavar="NAME=DIR",
                    help="Nov 21 (A1, QDM benchmark): score precomputed daily fields as an extra baseline row NAME, read "
                         "from DIR/msape_<member>_<scenario>_<run>_<year>.nc (tas, tasmax, tasmin, pr; <run> = NAME); "
                         "every day of the evaluation must be present")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.selftest:
        return selftest()
    if not a.config:
        ap.error("--config is required")

    import xarray as xr
    import yaml
    if a.threads:
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(a.threads)
        tf.config.threading.set_inter_op_parallelism_threads(max(1, a.threads // 2))
    from piml.batching import to_physics_batch
    from piml.patches import FieldSources

    pc = yaml.safe_load(open(a.config))["piml"]
    inter = Path(pc["intermediate_dir"]); pdir = inter / "piml"
    member, scen = pc["train"].get("member", pc["models"][0]), pc["train"]["scenario"]
    cf = int(pc.get("coarse_factor", 10))
    width = int(a.width or pc["train"]["width"])
    years = a.years or list(pc["train"]["val_years"])

    terrain = xr.open_dataset(pdir / "terrain.nc")
    runs = discover_arms(Path(pc["output_dir"]), member, a.arms)
    if not runs:
        log.error("no finished runs in %s", pc["output_dir"]); return 1
    # Read the UNION of the channels the runs need (runs trained before v5
    # have no uas/vas/S_kuo); each run gets its own subset by name.
    from piml.batching import ANOM
    derived = ("w_oro", "steadiness", "S_kuo") + ANOM
    base = list(pc["predictors"])
    stamps = {k: json.loads((d / "run_stamp.json").read_text()) for k, d in runs.items()}
    for st_ in stamps.values():
        base += [c for c in st_["predictor_channels"] if c not in derived and c not in base]
    need_conv = any("S_kuo" in st_["predictor_channels"] for st_ in stamps.values())
    need_anom = any("a_tas" in st_["predictor_channels"] for st_ in stamps.values())
    src = FieldSources(
        target_files={v: str(inter / f"obs_{v}_regridded.nc") for v in TARGETS},
        predictor_files={v: str(inter / f"gcm_{member}_{v}_{scen}_regridded.nc") for v in base},
        terrain=terrain, orographic_file=str(pdir / f"oro_{member}_{scen}.nc"),
        convective_file=str(pdir / f"conv_{member}_{scen}{_conv_sfx(stamps)}.nc") if need_conv else None,
        anomaly_file=str(pdir / f"anom_{member}_{scen}.nc") if need_anom else None).open()
    dates = src.common_time()
    ev = dates[np.isin(dates.year, years)]
    if a.max_days:
        ev = ev[:a.max_days]
    excl = set(pc["train"]["val_years"]) | set(pc["train"].get("test_years", [])) | set(years)
    train_dates = dates[~np.isin(dates.year, list(excl))]
    lat, lon = terrain["lat"].values, terrain["lon"].values
    # The block-aligned part of the grid: whole 1-deg blocks from the origin,
    # the same blocks terrain.nc and the conservation layer use.
    H, W = (len(lat) // cf) * cf, (len(lon) // cf) * cf
    elev = np.asarray(terrain["elev"].values, "float64")[:H, :W]
    static = src.static_stack()[:, :H, :W]
    aux_static = np.stack([np.asarray(terrain[c].values, "float32")[:H, :W]
                           for c in ("elev", "elev_anom", "land_frac")], 0)
    aux = tuple(src.predictor_channels) + ("elev", "elev_anom", "land_frac")
    xch = tuple(src.predictor_channels) + tuple(src.static_channels)
    pidx = {v: list(src.predictor_channels).index(v) for v in TARGETS}
    elev_anom = aux_static[1]
    log.info("evaluation: %s-driven, %d days (%d-%d), grid %dx%d of %dx%d (block-aligned)",
             member, len(ev), ev.year.min(), ev.year.max(), H, W, len(lat), len(lon))

    arms = {k: Arm(k, d, cf, width, tuple(src.static_channels)) for k, d in runs.items()}
    if a.smooth_blocks:
        for k, arm in arms.items():
            if arm.arch == "physics":
                arm.model.core.smooth_blocks = True
                log.info("%s: smooth block reconstruction ON (inference only)", k)
    if a.map_sigma is not None:
        for k, arm in arms.items():
            if arm.arch == "physics" and arm.model.core.ps:
                log.info("%s: map_sigma %.2f -> %.2f (inference only)", k, arm.model.core.map_sigma, a.map_sigma)
                arm.model.core.map_sigma = float(a.map_sigma)
    if a.map_sigma_pr is not None:
        for k, arm in arms.items():
            if arm.arch == "physics" and arm.model.core.ps:
                log.info("%s: rain-table map_sigma -> %.2f, temperature tables stay %.2f (inference only)", k,
                         a.map_sigma_pr, arm.model.core.map_sigma)
                arm.model.core.map_sigma_pr = float(a.map_sigma_pr)
    if a.ablate:
        for k, arm in arms.items():
            if arm.arch != "physics" or not arm.model.core.ps:
                raise SystemExit(f"--ablate applies to physics place-and-season runs only, not {k}")
            arm.model.core.ablate = frozenset(a.ablate)
            log.info("%s: ablated terms %s (inference only)", k, sorted(a.ablate))
    ch_all = list(src.predictor_channels)
    for k, arm in arms.items():
        miss = [c for c in arm.pred_ch if c not in ch_all]
        if miss:
            raise SystemExit(f"{k}: channels {miss} not available")
        arm.idx = [ch_all.index(c) for c in arm.pred_ch]
        arm.static = arm.static_stack(terrain, H, W)
        if arm.needs_zdrv:
            arm.zdrv = load_zdrv(pdir, member, H, W)

    tag = f"eval_{member}_{min(years)}-{max(years)}{a.tag_suffix}"
    odir = Path(pc["output_dir"]) / tag
    odir.mkdir(parents=True, exist_ok=True)
    if a.no_bc:
        bc = None
    elif a.bc_factors:
        z = np.load(a.bc_factors)
        bc = {k: z[k] for k in z.files}
        log.info("bias correction: factors from %s (not refitted)", a.bc_factors)
    elif len(train_dates) == 0:
        raise SystemExit("no training days in these intermediates to fit interp_bc: pass --bc-factors or --no-bc")
    else:
        bc = fit_bc(src, train_dates, H, W,
                    odir / f"bc_factors_{train_dates.year.min()}-{train_dates.year.max()}.npz")
    # block-corrected driving rain used by some arms: fed to those arms, and
    # scored on its own as a baseline ("interp_prbc-qm" = BCSD-style: block
    # correction + bilinear, no learning)
    from piml.patches import FieldSources as _FS
    drivers = sorted({arm.pr_driver for arm in arms.values()} - {"pr"})
    drv = {d: _FS._load(str(inter / f"gcm_{member}_{d}_{scen}_regridded.nc"), "pr") for d in drivers}
    extra = {}
    for spec in a.extra_source:
        nm, dd = spec.split("=", 1)
        if nm in arms or nm in BASELINES:
            raise SystemExit(f"--extra-source name {nm} clashes with a source")
        extra[nm] = Path(dd)
        miss = [y for y in sorted(set(ev.year)) if not (Path(dd) / f"msape_{member}_{scen}_{nm}_{y}.nc").exists()]
        if miss:
            raise SystemExit(f"--extra-source {nm}: year files missing in {dd}: {miss}")
    _xcache = {}

    def extra_fields(nm, days):
        out = {v: np.empty((len(days), H, W), "float32") for v in TARGETS}
        for y in sorted(set(days.year)):
            if (nm, y) not in _xcache:
                for k in [k for k in _xcache if k[0] == nm]:
                    del _xcache[k]
                with xr.open_dataset(extra[nm] / f"msape_{member}_{scen}_{nm}_{y}.nc") as ds_:
                    t_ = pd.DatetimeIndex(ds_["time"].values).normalize()
                    _xcache[(nm, y)] = (t_, {v: np.asarray(ds_[v].values, "float32")[:, :H, :W] for v in TARGETS})
            t_, f_ = _xcache[(nm, y)]
            sel = days.year == y
            pos = t_.get_indexer(days[sel])
            if (pos < 0).any():
                raise SystemExit(f"--extra-source {nm}: {int((pos < 0).sum())} day(s) of {y} missing")
            for v in TARGETS:
                out[v][sel] = f_[v][pos]
        return out

    sources = (["interp", "interp_lapse"] + [f"interp_{d}" for d in drivers]
               + ([] if bc is None else ["interp_bc"]) + list(extra) + list(arms))

    stations, st_series = [], None
    landmask = (aux_static[2] > 0) & src.target_mask()[:H, :W]
    # daily pr fields for the extremes are kept on land_frac > 0 cells only (Oct 14):
    # with 21 runs x 9 years the full (T,H,W) stacks would not fit in 24 GB.
    # Values outside are NaN anyway, so _full() rebuilds identical arrays.
    PU = aux_static[2] > 0
    def _full(x):
        o = np.full((x.shape[0], H, W), np.nan, x.dtype); o[:, PU] = x; return o
    if not a.no_stations:
        sdir = Path(a.stations) if a.stations else \
            Path(__file__).resolve().parents[2] / "obs_validation" / "ghcnd_original_ncei"
        stations, st_drop = load_stations(sdir, lat, lon, landmask, ev, elev)
        if stations:
            SI = np.array([s["i"] for s in stations]); SJ = np.array([s["j"] for s in stations])
            st_series = {s: {v: [] for v in ("tasmax", "tasmin", "pr")}
                         for s in ["target_grid"] + sources}

    obs = {v: ObsAcc(H, W) for v in EVARS}
    acc = {v: {s: SrcAcc(H, W) for s in sources} for v in EVARS}
    prO, prP, prY, prMo = [], {s: [] for s in sources}, [], []
    par_sum = {k: {p: np.zeros((H, W)) for p in PARAMS} for k in arms if arms[k].arch == "physics"}
    stoch = [k for k in arms if arms[k].lik == "bgamma"]
    prS = {k: [] for k in stoch}
    srng = {k: np.random.default_rng(12345) for k in stoch}
    stoch_now = {}
    par_n = np.zeros((H, W))
    viol = {k: np.zeros(3) for k in arms}
    n_land = 0
    t0 = time.time()

    for c0 in range(0, len(ev), a.chunk):
        days = ev[c0:c0 + a.chunk]
        P, Y = src.read_days(days)
        P, Y = P[..., :H, :W], Y[..., :H, :W]
        T = len(days)
        X = np.concatenate([P, np.repeat(static[None], T, 0)], 1)
        A = np.concatenate([P, np.repeat(aux_static[None], T, 0)], 1)
        # land/valid mask EXACTLY as in training (physics inputs finite,
        # land_frac > 0, every target observed)
        xb, _ = to_physics_batch(X, Y, A, aux, TARGETS, x_channels=xch)
        land = xb["phys"]["land"][..., 0] > 0
        month = days.month.values - 1

        pred = {"interp": {v: P[:, pidx[v]] for v in TARGETS}}
        pred["interp_lapse"] = {v: (P[:, pidx[v]] - GAMMA_STD * elev_anom[None]
                                    if v != "pr" else P[:, pidx[v]]) for v in TARGETS}
        if bc is not None:
            pred["interp_bc"] = {v: (P[:, pidx[v]] * bc[v][month] if v == "pr"
                                     else P[:, pidx[v]] + bc[v][month]) for v in TARGETS}
        for nm in extra:
            pred[nm] = extra_fields(nm, days)
        Pd = {}
        for d, da in drv.items():
            Pd[d] = P.copy()
            Pd[d][:, pidx["pr"]] = da.sel(time=days).values[:, :H, :W]
            pred[f"interp_{d}"] = {v: Pd[d][:, pidx[v]] for v in TARGETS}
        for k, arm in arms.items():
            Pa = (P if arm.pr_driver == "pr" else Pd[arm.pr_driver])[:, arm.idx]
            out, par = arm.predict(np.concatenate([Pa, np.repeat(arm.static[None], T, 0)], 1), Y,
                                   np.concatenate([Pa, np.repeat(aux_static[None], T, 0)], 1),
                                   arm.aux, arm.xch, months=days.month.values)
            pred[k] = out
            if k in prS:
                stoch_now[k] = arm.sample_pr(out["pr"], par, srng[k])
            L = land
            viol[k] += [(L & (out["tasmin"] > out["tas"] + 1e-4)).sum(),
                        (L & (out["tasmax"] < out["tas"] - 1e-4)).sum(), (L & (out["pr"] < 0)).sum()]
            if par is not None and k in par_sum:
                for p in PARAMS:
                    par_sum[k][p] += np.where(L, par[p], 0.0).sum(0)
        par_n += land.sum(0)
        n_land += int(land.sum())
        for s in pred:
            pred[s]["dtr"] = pred[s]["tasmax"] - pred[s]["tasmin"]
        ob = {v: Y[:, i] for i, v in enumerate(TARGETS)}
        ob["dtr"] = ob["tasmax"] - ob["tasmin"]

        for v in EVARS:
            M = land & np.isfinite(ob[v])
            for s in sources:
                M &= np.isfinite(pred[s][v])
            accumulate(obs[v], acc[v], ob[v], {s: pred[s][v] for s in sources}, M, month, cf)
            if v == "pr":
                if (M & ~PU).any():
                    raise SystemExit("pr scored outside land_frac > 0: the land compression would drop data")
                prO.append(np.where(M, ob[v], np.nan).astype("float32")[:, PU])
                for s in sources:
                    prP[s].append(np.where(M, pred[s][v], np.nan).astype("float32")[:, PU])
                for k in prS:
                    prS[k].append(np.where(M, stoch_now[k], np.nan)[:, PU])
        prY.append(days.year.values)
        prMo.append(days.month.values - 1)
        if st_series is not None:
            for v in ("tasmax", "tasmin", "pr"):
                st_series["target_grid"][v].append(np.where(land, ob[v], np.nan)[:, SI, SJ])
                for s in sources:
                    st_series[s][v].append(np.where(land, pred[s][v], np.nan)[:, SI, SJ])
        if (c0 // a.chunk) % 20 == 0:
            el = time.time() - t0
            log.info("  %s  %d/%d days  (%.0fs, ~%.0fs left)", days[-1].date(), c0 + T, len(ev),
                     el, el / (c0 + T) * (len(ev) - c0 - T))

    # ---------------------------------------------------------------- scores
    res = {"setup": {"member": member, "years": years, "n_days": len(ev), "grid": [H, W],
                     "map_sigma_override": a.map_sigma,
                     "map_sigma_pr_override": a.map_sigma_pr,
                     "ablate": sorted(a.ablate) if a.ablate else "none",
                     "coarse_factor": cf, "sources": sources, "extra_sources": {k: str(v) for k, v in extra.items()}, "min_days_per_cell": MIN_DAYS,
                     "wet_day_mm": WET, "bc_train_years": (None if bc is None else (a.bc_factors if a.bc_factors else
                                       [int(train_dates.year.min()), int(train_dates.year.max())])),
                     "arms": {k: {kk: arms[k].stamp.get(kk) for kk in
                                  ("arch", "physics_strict", "hidden_from_trunk", "m_range",
                                   "residual_max_K", "created")} for k in arms}},
           "grid": {}, "physics_params": {}, "ordering_violations": {}}
    maps = {s: {} for s in sources}
    obsclim = {}
    for v in EVARS:
        res["grid"][v] = {}
        for s in sources:
            m, cp, co = summarise(obs[v], acc[v][s], cf, elev, relative=(v == "pr"))
            res["grid"][v][s] = m
            maps[s][v] = cp
            obsclim[v] = co
        ri = res["grid"][v]["interp"]["rmse"]
        for s in sources:
            res["grid"][v][s]["rmse_skill_vs_interp"] = 1 - res["grid"][v][s]["rmse"] / ri
    O = _full(np.concatenate(prO)); prO = None; Yr = np.concatenate(prY); Mo = np.concatenate(prMo)
    okc = obs["pr"].n >= MIN_DAYS
    # Nov 4: runs with a tail adjustment get it on the land-compressed draw, over the whole period (needs the run's
    # deterministic rain, so before prP is freed)
    for k in prS:
        if arms[k].qdm is not None:
            from piml.raintail import apply_wet_qdm
            q = arms[k].qdm
            if q["grid"] != (H, W):
                raise SystemExit(f"{k}: tail-adjustment grid {q['grid']} != evaluation grid {(H, W)}")
            pu = np.flatnonzero(PU.ravel())
            pos = np.searchsorted(q["idx"], pu)
            have = (pos < q["idx"].size) & (q["idx"][np.minimum(pos, q["idx"].size - 1)] == pu)
            lf = np.zeros((12, q["lf"].shape[1], pu.size), "float32"); lf[:, :, have] = q["lf"][:, :, pos[have]]
            log.info("%s: wet-day amount QDM (piml/raintail.py) on %d cells (%d scored cells without factors -> f = 1)",
                     k, int(have.sum()), int((~have).sum()))
            prS[k] = [apply_wet_qdm(np.concatenate(prS[k]), np.concatenate(prP[k]), Mo, lf)]
    for s in sources:
        res["grid"]["pr"][s]["extremes"] = pr_extremes(O, _full(np.concatenate(prP[s])), Yr, okc)
        prP[s] = None
    # stochastic realisations (bgamma arms): the distribution's own extremes
    res["pr_stochastic"] = {}
    if a.save_stoch:
        np.savez(odir / "pr_stoch_chirps.npz", O=O[:, PU], years=Yr, months=Mo, pu=np.flatnonzero(PU.ravel()),
                 grid=np.array([H, W]), lat=lat[:H], lon=lon[:W])
    for k in prS:
        if a.save_stoch:
            np.savez(odir / f"pr_stoch_{k}.npz", S=np.concatenate(prS[k]))
        Sk = _full(np.concatenate(prS[k])); prS[k] = None
        with np.errstate(invalid="ignore", divide="ignore"):
            res["pr_stochastic"][k] = {
                "bias_pct": float(100 * (np.nansum(Sk) / np.nansum(O) - 1)),
                "extremes": pr_extremes(O, Sk, Yr, okc)}
        del Sk
    for k in arms:
        res["ordering_violations"][k] = {"tasmin>tas": float(viol[k][0] / max(n_land, 1)),
                                         "tasmax<tas": float(viol[k][1] / max(n_land, 1)),
                                         "pr<0": float(viol[k][2] / max(n_land, 1))}
    with np.errstate(invalid="ignore", divide="ignore"):
        pmaps = {k: {p: par_sum[k][p] / par_n for p in PARAMS} for k in par_sum}
    for k, pm in pmaps.items():
        okp = par_n > 0
        res["physics_params"][k] = {p: float(np.average(pm[p][okp], weights=par_n[okp])) for p in PARAMS}
        res["physics_params"][k]["gamma_K_per_km"] = 1000 * res["physics_params"][k].pop("gamma")
        if arms[k].lik != "bgamma":
            for p in DIST_PARAMS:
                res["physics_params"][k].pop(p)
        if not arms[k].use_kuo:
            for p in KUO_PARAMS:
                res["physics_params"][k].pop(p)
    if st_series is not None:
        sd = {s: {v: np.concatenate(st_series[s][v]) for v in st_series[s]} for s in st_series}
        res["stations"], res["station_setup"] = station_metrics(stations, sd, ev)
        from piml.stations import read_stations
        res["station_setup"].update(n_stations=len(stations), dropped=st_drop,
                                    qc=getattr(read_stations, "last_stats", {}),
                                    pr_min_coverage=PR_MIN_COVERAGE)
        res["setup"]["n_stations"] = len(stations)

    # ---------------------------------------------------------------- write
    (odir / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    rows, erows = [], []
    for v in EVARS:
        for s in sources:
            m = res["grid"][v][s]
            rows.append({"var": v, "source": s, **{k: m.get(k) for k in (
                "bias", "bias_pct", "rmse", "rmse_skill_vs_interp", "daily_r_median_cell",
                "subgrid_r", "subgrid_rmse", "subgrid_std_ratio", "clim_pattern_r",
                "clim_subgrid_r", "clim_subgrid_std_ratio", "clim_rmse",
                "clim_jjas_pattern_r", "clim_jjas_subgrid_r")}})
            if v == "pr":
                for ek, ed in m["extremes"].items():
                    rows[-1][f"{ek}_bias"] = ed.get("bias_pct", ed.get("bias_pp"))
                    rows[-1][f"{ek}_r"] = ed["pattern_r"]
            for b in m["elevation"]:
                erows.append({"var": v, "source": s, **b})
    pd.DataFrame(rows).to_csv(odir / "table_grid.csv", index=False, float_format="%.4f")
    pd.DataFrame(erows).to_csv(odir / "table_elevation.csv", index=False, float_format="%.4f")
    if res.get("stations"):
        pd.DataFrame(res["stations"]).to_csv(odir / "table_stations.csv", index=False, float_format="%.4f")

    import xarray as xr
    dv = {f"obs_{v}": (("lat", "lon"), obsclim[v].astype("float32")) for v in EVARS}
    for s in sources:
        for v in EVARS:
            dv[f"{s}_{v}"] = (("lat", "lon"), maps[s][v].astype("float32"))
    for k, pm in pmaps.items():
        for p in PARAMS:
            if (p in DIST_PARAMS and arms[k].lik != "bgamma") or \
                    (p in KUO_PARAMS and not arms[k].use_kuo):
                continue
            dv[f"param_{k}_{p}"] = (("lat", "lon"), pm[p].astype("float32"))
    xr.Dataset(dv, coords={"lat": lat[:H], "lon": lon[:W]},
               attrs={"description": f"annual-mean climatologies over {years}, valid cell-days only; "
                                     "param_* = mean physics parameters over land cell-days"}
               ).to_netcdf(odir / "eval_maps.nc")
    figures(res, maps, obsclim, lat, lon, odir, sources)
    report(res, sources)
    log.info("wrote %s (%.0fs)", odir, time.time() - t0)
    return 0


def report(res, sources):
    g = res["grid"]
    print("\n" + "=" * 100)
    print(f"HELD-OUT EVALUATION  {res['setup']['years'][0]}-{res['setup']['years'][-1]}  "
          f"({res['setup']['n_days']} days, {g['tas']['interp']['n_cells']} land cells)")
    print("=" * 100)
    hdr = f"{'var':7s} {'source':22s} {'bias':>8s} {'RMSE':>7s} {'skill':>6s} {'r_day':>6s} " \
          f"{'r_sub':>6s} {'sd_sub':>6s} {'r_clim':>6s} {'r_csub':>6s}"
    for v in EVARS:
        print("\n" + hdr)
        for s in sources:
            m = g[v][s]
            b = f"{m['bias_pct']:+7.1f}%" if v == "pr" else f"{m['bias']:+8.2f}"
            print(f"{v:7s} {s:22s} {b} {m['rmse']:7.2f} {m['rmse_skill_vs_interp']:+6.2f} "
                  f"{m['daily_r_median_cell']:6.3f} {m['subgrid_r']:6.3f} {m['subgrid_std_ratio']:6.2f} "
                  f"{m['clim_pattern_r']:6.3f} {m['clim_subgrid_r']:6.3f}")
    print("\npr extremes (bias %, wet_freq in percentage points; pattern r in brackets)")
    for s in sources:
        e = g["pr"][s]["extremes"]
        print(f"  {s:22s} " + "  ".join(
            f"{k} {e[k].get('bias_pct', e[k].get('bias_pp')):+6.1f} [{e[k]['pattern_r']:.2f}]" for k in e))
    if res.get("pr_stochastic"):
        print("\npr STOCHASTIC realisation from the Bernoulli-gamma (cell-scale statistics; one sample, seed 12345)")
        for s, d in res["pr_stochastic"].items():
            e = d["extremes"]
            print(f"  {s:22s} mean {d['bias_pct']:+6.1f}%  " + "  ".join(
                f"{k} {e[k].get('bias_pct', e[k].get('bias_pp')):+6.1f} [{e[k]['pattern_r']:.2f}]" for k in e))
    if res.get("physics_params"):
        print("\nmean physics parameters over land cell-days")
        for k, p in res["physics_params"].items():
            print(f"  {k:22s} " + "  ".join(f"{n} {x:.3f}" for n, x in p.items()))
    if res.get("ordering_violations"):
        print("\nordering violations (fraction of land cell-days):",
              {k: v for k, v in res["ordering_violations"].items()})
    if res.get("stations"):
        ss = res.get("station_setup", {})
        print(f"\nSTATIONS (GHCN-D original obs, QC'd; {res['setup'].get('n_stations')} stations; "
              f"pr: >= {int(100*PR_MIN_COVERAGE)}% daily coverage, lag {ss.get('pr_lag_days_station_minus_grid')} d, "
              f"target r by lag {ss.get('target_grid_median_r_by_lag')})")
        print(f"  {'var':7s} {'source':22s} {'n_st':>5s} {'bias':>8s} {'RMSE':>7s} {'r_med':>6s}")
        for d in res["stations"]:
            b = f"{d['bias_pct']:+7.1f}%" if d["var"] == "pr" else f"{d['bias']:+8.2f}"
            print(f"  {d['var']:7s} {d['source']:22s} {d['n_stations']:5d} {b} {d['rmse']:7.2f} "
                  f"{d['r_median_station']:6.3f}")
    print("\nskill = 1 - RMSE/RMSE(interp);  r_sub / sd_sub = correlation / std ratio of the "
          "within-1-deg deviations (daily, pooled);\nr_clim / r_csub = pattern correlation of the "
          "annual climatology / of its within-1-deg part.")


# --------------------------------------------------------------------------
def selftest() -> int:
    """Numerical checks of the metric code on synthetic fields with known answers."""
    rng = np.random.default_rng(0)
    f, T, H, W = 10, 400, 40, 30
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  {'ok ' if cond else 'FAIL'} {name}")
        ok &= bool(cond)

    # block mean
    x = rng.normal(size=(3, H, W)); m = rng.random((3, H, W)) > 0.3
    b = bmean(x, m, f)
    i, j = 13, 27
    blk = (slice(10, 20), slice(20, 30))
    check("bmean = masked block mean", np.isclose(b[1, i, j], x[1][blk][m[1][blk]].mean()))
    # a perfect source: zero bias/rmse, r = 1 everywhere, sub-grid r = 1
    large = np.repeat(np.repeat(rng.normal(size=(T, H // f, W // f)), f, 1), f, 2)
    small = rng.normal(size=(1, H, W)) * 2 + 0.5 * rng.normal(size=(T, H, W))
    o = 290 + large + small
    M = np.ones_like(o, bool); M[:, :3] = False
    month = (np.arange(T) // 31) % 12
    elev = np.linspace(0, 2000, H)[:, None] * np.ones((1, W))
    interp = 290 + large                      # no sub-grid structure at all
    biased = o + 1.5                          # constant bias
    noisy = o + rng.normal(size=o.shape)      # unit noise
    ob = ObsAcc(H, W); acc = {k: SrcAcc(H, W) for k in ("perfect", "interp", "biased", "noisy")}
    for c0 in range(0, T, 50):
        s = slice(c0, c0 + 50)
        accumulate(ob, acc, o[s], {"perfect": o[s], "interp": interp[s], "biased": biased[s],
                                   "noisy": noisy[s]}, M[s], month[s], f)
    global MIN_DAYS
    keep, MIN_DAYS = MIN_DAYS, 100
    r = {k: summarise(ob, acc[k], f, elev, False)[0] for k in acc}
    MIN_DAYS = keep
    check("perfect: rmse 0, r 1, sub r 1", r["perfect"]["rmse"] < 1e-9
          and abs(r["perfect"]["daily_r_median_cell"] - 1) < 1e-9 and abs(r["perfect"]["subgrid_r"] - 1) < 1e-9)
    check("biased: bias 1.5, rmse 1.5, sub r 1 (bias is block-uniform)",
          abs(r["biased"]["bias"] - 1.5) < 1e-9 and abs(r["biased"]["rmse"] - 1.5) < 1e-9
          and abs(r["biased"]["subgrid_r"] - 1) < 1e-9)
    check("biased: elevation-bin bias 1.5 in every bin",
          all(abs(b_["bias"] - 1.5) < 1e-9 for b_ in r["biased"]["elevation"] if b_["n_cells"]))
    check("noisy: rmse ~1", abs(r["noisy"]["rmse"] - 1) < 0.01)
    check("interp: sub-grid std ratio 0 (no within-block structure)",
          r["interp"]["subgrid_std_ratio"] < 1e-6)
    # sub-grid pooled r against a direct computation
    do = np.where(M, o - bmean(o, M, f), np.nan); dn = np.where(M, noisy - bmean(noisy, M, f), np.nan)
    check("sub-grid r matches direct pooled r", abs(pearson(dn, do) - r["noisy"]["subgrid_r"]) < 1e-6)
    # extremes: identical fields -> zero bias, r = 1
    Pr = np.clip(rng.gamma(0.5, 8, size=(T, H, W)), 0, None)
    e = pr_extremes(Pr, Pr, (np.arange(T) // 200), np.ones((H, W), bool))
    check("pr extremes: identical -> zero bias", all(abs(d.get("bias_pct", d.get("bias_pp"))) < 1e-9 for d in e.values()))
    e2 = pr_extremes(Pr, 2 * Pr, (np.arange(T) // 200), np.ones((H, W), bool))
    check("pr extremes: doubled -> rx1day +100%", abs(e2["rx1day"]["bias_pct"] - 100) < 1e-6)
    print("selftest:", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
