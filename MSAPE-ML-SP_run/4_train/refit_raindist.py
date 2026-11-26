"""
A1 of the rain-tail task (TASK_rainfix_2026-11-03.md, Stage 1): refit the rain DISTRIBUTION of a frozen v7i run.

piml/raindist.py takes p_wet and alpha from the deterministic rain P_out (with stop_gradient), three global weights
(dist_bias, k_p_raw, k_a) and the cell x month table ps_dist, blurred at map_sigma_pr. Nothing else in the model
depends on these weights, so they can be refit alone on stored P_out: the trunk, the physics core, every temperature
output and P_out itself stay bit-identical (checked after saving: every other weight equal to the source run).

P_out comes from the run's own sigma-2 MERRA-2 daily files (downscaled/merra2_historical_mspr2/<run>/, the σ used in
application; their run_created and map_sigma_pr attributes are checked, and their 2010-2014 deterministic p99/Rx1day
are checked against the published evaluation eval_merra2_2010-2014_v7i_mspr2/metrics.json). Target: CHIRPS
(obs_pr_regridded.nc), training years 1981-2009 only.

Loss = bgamma_nll (as in training, piml/losses.py) + w_q x tail term. Tail term, per cell x month: the model's
exceedance of the CHIRPS wet-day q99 of that cell and month, mean over days of p * Q(alpha, q99 / theta) with
theta = max(P, 0.05) / (p alpha) as in the sampler, against the CHIRPS exceedance frequency, squared log ratio.
Optional second tail term (w_x, Nov 4: A1 with w_q alone left Rx1day at +15 %): the same exceedance at the cell's CHIRPS
Rx1day level (mean annual maximum, 1981-2009), summed over the cells of each 1-deg block, per block x month (block-months
with >= 20 CHIRPS exceedances), squared log ratio.
Batches: one calendar month and K days of it (random, fixed seed) over all land cells; the table is blurred at
sigma 2 on every step, as at inference.

    refit_raindist.py cache --run R                      (training-year arrays on the SSD, ~0.8 GB per run)
    refit_raindist.py fit --run R --tag rd1b --wq 1      (new run dir merra2_<R with _v7i -> _v7i_<tag>>)
Env piml. Driver: 4_train/run_refit_rd1.sh.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "5_evaluate"))
RUNS = Path(__import__("os").environ.get("MSAPE_RUNS", "/Volumes/Output_new/MSAPE-ML-SP/output_msape/piml_runs"))
DAILY = RUNS / "downscaled" / "merra2_historical_mspr2"
EVAL_REF = RUNS / "eval_merra2_2010-2014_v7i_mspr2" / "metrics.json"
OBS = Path(__import__("os").environ.get("MSAPE_INTERMEDIATE", str(Path.home() / "msape_stage" / "intermediate"))) / "obs_pr_regridded.nc"   # checksum-verified copy of the drive file
CACHE = Path(__import__("os").environ.get("MSAPE_SCRATCH", str(Path.home() / "msape_stage"))) / "raindist_cache"
TRAIN = (1981, 2009)
SIGMA_PR = 2.0
log = logging.getLogger("refit_raindist")


def new_name(run, tag):
    if "_v7i" not in run:
        raise SystemExit(f"{run}: not a v7i run")
    return run.replace("_v7i", f"_v7i_{tag}", 1)


def daily_file(run, y):
    return DAILY / run / f"msape_merra2_historical_{run}_{y}.nc"


def check_daily(run, ds, stamp):
    """Stale-data guard: the daily file must come from this run's current weights at sigma_pr 2."""
    a = ds.attrs
    bad = {k: (a.get(k), v) for k, v in (("run", run), ("run_created", stamp["created"]), ("map_sigma_pr", "2"))
           if str(a.get(k)) != v}
    if bad:
        raise SystemExit(f"{run}: daily file attributes differ (have, want): {bad}")


def cmd_cache(a):
    import xarray as xr
    import evaluate_piml as E
    CACHE.mkdir(parents=True, exist_ok=True)
    stamp = json.loads((RUNS / f"merra2_{a.run}" / "run_stamp.json").read_text())
    hb, wb = stamp["place_season"]["grid"]
    fP = CACHE / f"P_{a.run}_{TRAIN[0]}-{TRAIN[1]}.npy"
    com = CACHE / f"common_{TRAIN[0]}-{TRAIN[1]}.npz"
    fO = CACHE / f"obs_{TRAIN[0]}-{TRAIN[1]}.npy"
    with xr.open_dataset(daily_file(a.run, TRAIN[0])) as d0:
        land = np.isfinite(d0["pr"].isel(time=0).values)
        lat, lon = d0["lat"].values, d0["lon"].values
    if land.shape != (hb, wb):
        raise SystemExit(f"daily grid {land.shape} != table grid {(hb, wb)}")
    idx = np.flatnonzero(land)
    if com.exists():
        c = np.load(com)
        if not np.array_equal(c["idx"], idx):
            raise SystemExit(f"{a.run}: land cells differ from {com}")
    else:
        o = xr.open_dataset(OBS)
        o = o.sel(time=slice(f"{TRAIN[0]}-01-01", f"{TRAIN[1]}-12-31"))
        if not (np.allclose(o["latitude"].values[:hb], lat) and np.allclose(o["longitude"].values[:wb], lon)):
            raise SystemExit("CHIRPS grid does not match the daily grid")
        dates = o["time"].values
        O = np.lib.format.open_memmap(str(fO) + ".tmp", "w+", "float32", (len(dates), idx.size))
        for y in range(TRAIN[0], TRAIN[1] + 1):
            sel = (o["time"].dt.year == y).values
            v = o["pr"].isel(time=np.flatnonzero(sel)).values[:, :hb, :wb].reshape(sel.sum(), -1)[:, idx]
            O[np.flatnonzero(sel)] = v.astype("float32")
        O.flush(); del O
        os.replace(str(fO) + ".tmp", fO)
        months = (np.asarray(dates, "datetime64[M]").astype(int) % 12).astype("int8")
        np.savez(com, idx=idx, dates=dates, months=months, lat=lat, lon=lon, grid=np.array([hb, wb]))
        log.info("common: %d days, %d land cells -> %s, %s", len(dates), idx.size, com, fO)
    c = np.load(com)
    dates = c["dates"]
    # check against the published evaluation: deterministic land p99/Rx1day/wet_freq 2010-2014 from the same files
    ref = json.loads(EVAL_REF.read_text())
    o = xr.open_dataset(OBS).sel(time=slice("2010-01-01", "2014-12-31"))
    Ov = o["pr"].values[:, :hb, :wb]
    Pv = np.concatenate([xr.open_dataset(daily_file(a.run, y))["pr"].values for y in range(2010, 2015)])
    tv = o["time"].values
    M = land[None] & np.isfinite(Ov) & np.isfinite(Pv)
    yrs = np.asarray(tv, "datetime64[Y]").astype(int) + 1970
    ok = M.sum(0) >= E.MIN_DAYS
    ex = E.pr_extremes(np.where(M, Ov, np.nan), np.where(M, Pv, np.nan), yrs, ok)
    want = ref["grid"]["pr"][a.run]["extremes"]
    for k in ("p99_wet", "rx1day"):
        have = ex[k]["bias_pct"]
        w = want[k]["bias_pct"]
        log.info("check 2010-2014 det %s: daily files %.5f, metrics.json %.5f", k, have, w)
        if abs(have - w) > 1e-3:
            raise SystemExit(f"{a.run}: daily-file P_out does not reproduce the evaluated {k} ({have} vs {w})")
    del Ov, Pv, M
    if fP.exists():
        log.info("done already: %s", fP); return 0
    P = np.lib.format.open_memmap(str(fP) + ".tmp", "w+", "float32", (len(dates), c["idx"].size))
    i0 = 0
    for y in range(TRAIN[0], TRAIN[1] + 1):
        with xr.open_dataset(daily_file(a.run, y)) as d:
            check_daily(a.run, d, stamp)
            if not np.array_equal(d["time"].values, dates[i0:i0 + d.sizes["time"]]):
                raise SystemExit(f"{a.run} {y}: dates differ from CHIRPS")
            v = d["pr"].values.reshape(d.sizes["time"], -1)[:, c["idx"]]
        P[i0:i0 + len(v)] = v; i0 += len(v)
        log.info("  %s %d", a.run, y)
    if i0 != len(dates):
        raise SystemExit(f"{a.run}: {i0} days in the daily files, {len(dates)} in CHIRPS")
    P.flush(); del P
    os.replace(str(fP) + ".tmp", fP)
    log.info("wrote %s", fP)
    return 0


def tail_targets(O, months, wet=1.0, min_wet=50):
    """Per month x cell: CHIRPS wet-day q99 and the fraction of valid days above it (NaN: < min_wet wet days)."""
    q = np.full((12, O.shape[1]), np.nan, "float32"); e = np.full_like(q, np.nan)
    for m in range(12):
        X = np.asarray(O[months == m])
        valid = np.isfinite(X); W = np.where(valid & (X >= wet), X, np.nan)
        nw = np.isfinite(W).sum(0)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                qm = np.nanpercentile(W, 99, axis=0)
            em = (valid & (X > qm[None])).sum(0) / valid.sum(0)
        good = nw >= min_wet
        q[m, good] = qm[good]; e[m, good] = em[good]
    return q, e


def rx_targets(O, months, dates, idx, wb, cf=10, min_n=20, level="rx"):
    """Cell CHIRPS level (rx: Rx1day = mean of annual maxima; p99: wet-day q99 of all months pooled, the gate metrics)
    and per block x month CHIRPS exceedance rate of that level, summed over the block's cells."""
    yrs = np.asarray(dates, "datetime64[Y]").astype(int) + 1970
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if level == "rx":
            rx = np.nanmean(np.stack([np.nanmax(np.asarray(O[yrs == y]), 0) for y in np.unique(yrs)]), 0)
        else:
            X = np.asarray(O); rx = np.nanpercentile(np.where(X >= 1.0, X, np.nan), 99, axis=0); del X
        rx = rx.astype("float32")
    blk = (idx // wb // cf) * (wb // cf) + (idx % wb) // cf
    ub, bi = np.unique(blk, return_inverse=True)
    e = np.full((12, ub.size), np.nan, "float32"); n = np.zeros((12, ub.size))
    for m in range(12):
        X = np.asarray(O[months == m]); v = np.isfinite(X)
        rate = (v & (X > rx[None])).sum(0) / np.maximum(v.sum(0), 1)
        cnt = (v & (X > rx[None])).sum(0)
        e[m] = np.bincount(bi, rate, ub.size); n[m] = np.bincount(bi, cnt, ub.size)
    e[n < min_n] = np.nan
    return rx, bi.astype("int32"), ub.size, e


def cmd_fit(a):
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(a.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(a.seed)
    tf.config.experimental.enable_op_determinism()
    import evaluate_piml as E
    from piml.losses import bgamma_nll
    from piml.physics_core import _blur

    src = RUNS / f"merra2_{a.run}"
    name = new_name(a.run, a.tag)
    dst = Path(a.out_root) / f"merra2_{name}"
    if (dst / "final.weights.h5").exists():
        log.info("done already: %s", dst); return 0
    stamp = json.loads((src / "run_stamp.json").read_text())
    c = np.load(CACHE / f"common_{TRAIN[0]}-{TRAIN[1]}.npz")
    idx, months = c["idx"], c["months"].astype(int)
    P = np.load(CACHE / f"P_{a.run}_{TRAIN[0]}-{TRAIN[1]}.npy", mmap_mode="r")
    O = np.load(CACHE / f"obs_{TRAIN[0]}-{TRAIN[1]}.npy", mmap_mode="r")
    hb, wb = stamp["place_season"]["grid"]; nc = hb * wb
    q99, e99 = tail_targets(O, months)
    rx, bi, nbk, ex = rx_targets(O, months, c["dates"], idx, wb) if a.wx > 0 else (None, None, 0, None)
    if a.wp > 0:
        p9, bi, nbk, ep = rx_targets(O, months, c["dates"], idx, wb, level="p99")
        p9_t = tf.constant(p9); bi_t = tf.constant(bi); ep_t = tf.constant(np.nan_to_num(ep, nan=1.0))
        okp_t = tf.constant(np.isfinite(ep), tf.float32)
        log.info("p99-level term: block-months used per month %s", np.isfinite(ep).sum(1).tolist())
    log.info("%s -> %s: w_q %g, w_x %g, %d steps x %d days, lr %g; %d land cells; tail cells/month %s", a.run, name,
             a.wq, a.wx, a.steps, a.days, a.lr, idx.size, np.isfinite(e99).sum(1).tolist())
    if a.wx > 0:
        log.info("Rx-level term: %d blocks; block-months used per month %s", nbk, np.isfinite(ex).sum(1).tolist())
        rx_t = tf.constant(rx); bi_t = tf.constant(bi); ex_t = tf.constant(np.nan_to_num(ex, nan=1.0))
        okx_t = tf.constant(np.isfinite(ex), tf.float32)

    arm = E.Arm(a.run, src, int(stamp["patch"]["coarse_factor"]), a.width, tuple(stamp["static_channels"]))
    core = arm.model.core
    dist = core.det_dist
    v0 = {v.path: v.numpy().copy() for v in arm.model.weights}
    fit_vars = [core.ps_dist, dist.b, dist.k_p_raw, dist.k_a]
    if a.occurrence_only:
        # Nov 4: wet-day probability only (column 0 of ps_dist, dist_bias[0]); k_p, k_a and the alpha part stay as trained
        fit_vars = [core.ps_dist, dist.b]
    gmask = [tf.constant([[1.0, 0.0]]), tf.constant([1.0, 0.0])] if a.occurrence_only else None
    wfreq = None
    if a.ww > 0:
        # CHIRPS wet-day (>= 1 mm) frequency per month x cell, training years
        wfreq = np.full((12, idx.size), np.nan, "float32")
        for m_ in range(12):
            X_ = np.asarray(O[months == m_]); v_ = np.isfinite(X_)
            wfreq[m_] = (v_ & (X_ >= 1.0)).sum(0) / np.maximum(v_.sum(0), 1)
        # Nov 11 (A7): target = CHIRPS frequency x wet_scale (1 - rho); 1.0 = rd1n. A deliberate relative wet-day deficit
        # so that, with the period-mean rain fixed, a dry driver does not turn extra wet days into an SDII deficit
        wf_t = tf.constant(np.clip(wfreq * a.wet_scale, 1e-3, 1.0))
    opt = tf.keras.optimizers.Adam(a.lr)
    q_t = tf.constant(np.nan_to_num(q99, nan=1.0)); e_t = tf.constant(np.nan_to_num(e99, nan=1.0))
    ok_t = tf.constant(np.isfinite(e99) & (np.nan_to_num(e99) > 0), tf.float32)
    idx_t = tf.constant(idx, tf.int32)
    by_m = [np.flatnonzero(months == m) for m in range(12)]
    rng = np.random.default_rng(a.seed)

    @tf.function
    def step(Pk, Ok, Mk, m):
        with tf.GradientTape() as tape:
            tab = tf.reshape(_blur(tf.reshape(core.ps_dist, [12, hb, wb, 2]), SIGMA_PR), [12 * nc, 2])
            tab = tf.gather(tab, m * nc + idx_t)[None]                       # (1, N, 2)
            p, al = dist(Pk[..., None], tab)
            p, al = p[..., 0], al[..., 0]
            nll = bgamma_nll(Pk, p, al, Ok, Mk)
            pc = tf.clip_by_value(p, 1e-3, 1 - 1e-3); ac = tf.maximum(al, 1e-3)
            th = tf.maximum(Pk, 0.05) / (pc * ac)
            S = pc * tf.math.igammac(ac, q_t[m][None] / th)
            Em = tf.reduce_sum(S * Mk, 0) / tf.maximum(tf.reduce_sum(Mk, 0), 1.0)
            okm = ok_t[m] * tf.cast(tf.reduce_sum(Mk, 0) > 0, tf.float32)
            r = tf.math.log(Em + 1e-6) - tf.math.log(e_t[m] + 1e-6)
            tail = tf.reduce_sum(okm * r * r) / tf.maximum(tf.reduce_sum(okm), 1.0)
            loss = (0.0 if a.no_nll else nll) + a.wq * tail
            if a.ww > 0:
                # model wet-day (>= 1 mm) probability p * Q(alpha, 1 / theta), mean over the batch days, vs CHIRPS
                Sw = pc * tf.math.igammac(ac, 1.0 / th)
                Ew = tf.reduce_sum(Sw * Mk, 0) / tf.maximum(tf.reduce_sum(Mk, 0), 1.0)
                rw = tf.math.log(Ew + 1e-4) - tf.math.log(wf_t[m])
                loss = loss + a.ww * tf.reduce_mean(rw * rw)
            tx = tf.constant(0.0)
            if a.wx > 0:
                Sx = pc * tf.math.igammac(ac, rx_t[None] / th)
                Ex = tf.reduce_sum(Sx * Mk, 0) / tf.maximum(tf.reduce_sum(Mk, 0), 1.0)
                Eb = tf.math.unsorted_segment_sum(Ex, bi_t, nbk)
                rb = tf.math.log(Eb + 1e-6) - tf.math.log(ex_t[m] + 1e-6)
                tx = tf.reduce_sum(okx_t[m] * rb * rb) / tf.maximum(tf.reduce_sum(okx_t[m]), 1.0)
                loss = loss + a.wx * tx
            if a.wp > 0:
                Sp = pc * tf.math.igammac(ac, p9_t[None] / th)
                Ep = tf.math.unsorted_segment_sum(tf.reduce_sum(Sp * Mk, 0) / tf.maximum(tf.reduce_sum(Mk, 0), 1.0), bi_t, nbk)
                rp = tf.math.log(Ep + 1e-6) - tf.math.log(ep_t[m] + 1e-6)
                tp = tf.reduce_sum(okp_t[m] * rp * rp) / tf.maximum(tf.reduce_sum(okp_t[m]), 1.0)
                loss = loss + a.wp * tp
                tx = tx + tp
        g = tape.gradient(loss, fit_vars)
        if gmask is not None:
            g = [gi * mi for gi, mi in zip(g, gmask)]
        opt.apply_gradients(zip(g, fit_vars))
        return nll, tail, tf.reduce_sum(Em * okm) / tf.reduce_sum(e_t[m] * okm), tx

    hist = []
    t0 = time.time()
    order = np.concatenate([rng.permutation(12) for _ in range(a.steps // 12 + 1)])[:a.steps]
    acc = np.zeros(4)
    for s, m in enumerate(order):
        d = np.sort(rng.choice(by_m[m], a.days, replace=False))
        Pk = np.asarray(P[d]); Ok = np.asarray(O[d])
        Mk = (np.isfinite(Pk) & np.isfinite(Ok)).astype("float32")
        r = step(tf.constant(np.nan_to_num(Pk)), tf.constant(np.nan_to_num(Ok)), tf.constant(Mk), tf.constant(int(m)))
        acc += [float(x) for x in r]
        if (s + 1) % 100 == 0:
            hist.append({"step": s + 1, "nll": acc[0] / 100, "tail": acc[1] / 100, "exc_ratio": acc[2] / 100,
                         "tail_rx": acc[3] / 100})
            log.info("  step %d  nll %.5f  tail %.4f  exceedance model/obs %.3f  tail_rx %.4f  (%.0fs)", s + 1, *(acc / 100),
                     time.time() - t0)
            acc[:] = 0
    # new run dir: same stamp (+ refit record), weights = source with the refit distribution weights
    dst.mkdir(exist_ok=True)
    st = dict(stamp)
    st["created"] = datetime.now().isoformat(timespec="seconds")
    st["rain_refit"] = {"approach": "A1", "tag": a.tag, "source_run": a.run, "source_created": stamp["created"],
                        "w_q": a.wq, "w_x": a.wx, "w_p": a.wp, "w_w": a.ww, "occurrence_only": a.occurrence_only, "wet_scale": a.wet_scale,
                        "no_nll": a.no_nll, "steps": a.steps, "days_per_step": a.days, "lr": a.lr, "seed": a.seed,
                        "map_sigma_pr": SIGMA_PR, "train_years": list(TRAIN),
                        "fitted": ["ps_dist", "det_dist/dist_bias", "det_dist/k_p_raw", "det_dist/k_a"],
                        "script": "4_train/refit_raindist.py"}
    tmp = dst / "final.tmp.weights.h5"
    arm.model.save_weights(str(tmp))
    (dst / "run_stamp.json").write_text(json.dumps(st, indent=2))
    (dst / "refit_history.json").write_text(json.dumps(hist, indent=1))
    # frozen-core check: every weight except the four fitted ones equal to the source run, bit for bit
    fit_paths = {v.path for v in fit_vars}
    v1 = {v.path: v.numpy() for v in arm.model.weights}
    diff = [k for k in v0 if k not in fit_paths and not np.array_equal(v0[k], v1[k])]
    moved = [k for k in fit_paths if not np.array_equal(v0[k], v1[k])]
    if diff:
        raise SystemExit(f"frozen weights changed: {diff}")
    log.info("frozen check: %d weights identical to %s; refit weights changed: %s", len(v0) - len(fit_paths), a.run,
             sorted(moved))
    os.replace(tmp, dst / "final.weights.h5")
    log.info("wrote %s (%.0fs)", dst, time.time() - t0)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("cache"); c.add_argument("--run", required=True)
    f = sp.add_parser("fit")
    f.add_argument("--run", required=True); f.add_argument("--tag", required=True)
    f.add_argument("--wq", type=float, default=0.0)
    f.add_argument("--ww", type=float, default=0.0, help="weight of the cell x month wet-day (>= 1 mm) frequency term")
    f.add_argument("--occurrence-only", action="store_true", help="fit only the wet-day probability (p part)")
    f.add_argument("--wet-scale", type=float, default=1.0, help="Nov 11 A7: wet-day frequency target = CHIRPS x this")
    f.add_argument("--no-nll", action="store_true", help="drop the NLL (only the listed terms)")
    f.add_argument("--wp", type=float, default=0.0, help="weight of the block x month exceedance of the cell's pooled wet-day q99")
    f.add_argument("--wx", type=float, default=0.0, help="weight of the block x month Rx1day-level exceedance term")
    f.add_argument("--steps", type=int, default=1800)
    f.add_argument("--days", type=int, default=96)
    f.add_argument("--lr", type=float, default=3e-3)
    f.add_argument("--seed", type=int, default=12345)
    f.add_argument("--width", type=int, default=64)
    f.add_argument("--threads", type=int, default=1)
    f.add_argument("--out-root", default=str(RUNS), help="debug: write the run dir elsewhere")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return {"cache": cmd_cache, "fit": cmd_fit}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
