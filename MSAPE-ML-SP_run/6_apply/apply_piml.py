#!/usr/bin/env python3
"""
Apply trained runs to a GCM: daily 0.1-deg tas, tasmax, tasmin, pr.

    python 6_apply/apply_piml.py --config 4_train/namelist_piml.yaml --check
    python 6_apply/apply_piml.py --config 4_train/namelist_piml.yaml \
        --model mri-esm2-0 --scenario historical --arms physics_strict_resid2_bg_v5 cnn_bg_v5 ...

Perfect prognosis: the runs were trained on MERRA-2 -> AgERA5/CHIRPS; here
the same networks read the GCM's fields, prepared exactly like MERRA-2's
(preprocessing regrid, piml/orographic.py from daily uas/vas,
3_inputs/build_convective.py), from

    <intermediate>/gcm_<model>_<var>_<scenario>_regridded.nc
    <intermediate>/piml/oro_<model>_<scenario>.nc        (w_oro, steadiness)
    <intermediate>/piml/conv_<model>_<scenario>.nc       (S_kuo, runs with Kuo)

Each run is rebuilt from its run_stamp.json + final.weights.h5 by the SAME
class the evaluation uses (5_evaluate/evaluate_piml.Arm), so the channel
order, normalisers and model options cannot drift between evaluation and
application.

Output, one file per run and year (resumable - finished years are skipped):

    <output_dir>/downscaled/<model>_<scenario>/<run>/
        msape_<model>_<scenario>_<run>_<year>.nc
        tas, tasmax, tasmin [K]; pr [mm day-1] = physics/network MEAN;
        pr_stoch [mm day-1] = one Bernoulli-gamma realisation (--stochastic),
        the field to use for wet-day frequency, percentiles and Rx1day.

Grid: the block-aligned part of the 0.1-deg grid (whole 1-deg blocks, the
part every run is defined on), cells outside the training land mask
(land_frac > 0 and observed by AgERA5 and CHIRPS) are NaN.

--check lists missing inputs (with the command that builds each) and
compares every input channel's mean and spread with the MERRA-2
normaliser the run was trained with: a unit or sign error (pr in
kg m-2 s-1, psl in hPa, a flipped wind) shows up as a |z| far above the
climate-difference level, before hours of output are written.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "5_evaluate"))
log = logging.getLogger("apply_piml")
TARGETS = ("tas", "tasmax", "tasmin", "pr")
from piml.batching import ANOM  # noqa: E402   v7c daily block anomalies (anom_<model>_<scenario>.nc)
DERIVED = ("w_oro", "steadiness", "S_kuo") + ANOM
Z_STOP = 3.0        # input check: |z| of a GCM channel vs the training normaliser above this stops the run
BUILD_HINT = {
    "regridded": "add the variable to 2_preprocess/namelist_preprocess_piml.yaml and run "
                 "bash 2_preprocess/preprocess_piml.command run",
    "oro": "python 3_inputs/build_piml_inputs.py --config 4_train/namelist_piml.yaml",
    "anom": "python 3_inputs/build_block_anomalies.py --config 4_train/namelist_piml_v7c.yaml "
            "--member {model} --scenario {scenario}",
    "conv": "python 3_inputs/build_convective.py --config 4_train/namelist_piml.yaml "
            "--member {model} --scenario {scenario}",
}


def conv_suffix(stamps):
    """v7h: runs trained on the surface-pressure Kuo source read conv_<model>_<scen>_ps.nc (stamp conv_suffix);
    the runs of ONE call share one conv file, so mixed suffixes are refused."""
    sfx = {st.get("conv_suffix", "") or "" for st in stamps.values() if "S_kuo" in st["predictor_channels"]}
    if len(sfx) > 1:
        raise SystemExit(f"runs with different Kuo inputs {sorted(sfx)} in one call - apply/evaluate them separately")
    return sfx.pop() if sfx else ""


def inputs_needed(pc, stamps, model, scenario):
    inter = Path(pc["intermediate_dir"])
    base = []
    for st in stamps.values():
        base += [c for c in st["predictor_channels"] if c not in DERIVED and c not in base]
    files = {v: inter / f"gcm_{model}_{v}_{scenario}_regridded.nc" for v in base}
    oro = inter / "piml" / f"oro_{model}_{scenario}.nc"
    conv = (inter / "piml" / f"conv_{model}_{scenario}{conv_suffix(stamps)}.nc"
            if any("S_kuo" in st["predictor_channels"] for st in stamps.values()) else None)
    return files, oro, conv


def anom_needed(pc, stamps, model, scenario):
    """v7c runs read anom_<model>_<scenario>.nc (3_inputs/build_block_anomalies.py); None otherwise."""
    if any("a_tas" in st["predictor_channels"] for st in stamps.values()):
        return Path(pc["intermediate_dir"]) / "piml" / f"anom_{model}_{scenario}.nc"
    return None


def check(pc, stamps, model, scenario, files, oro, conv, src=None) -> int:
    miss = [(k, p) for k, p in files.items() if not p.exists()]
    if not oro.exists():
        miss.append(("oro", oro))
    if conv is not None and not conv.exists():
        miss.append(("conv", conv))
    anom = anom_needed(pc, stamps, model, scenario)
    if anom is not None and not anom.exists():
        miss.append(("anom", anom))
    print(f"inputs for {model} / {scenario}: {len(files) + 1 + (conv is not None)} files, {len(miss)} missing")
    for k, p in miss:
        hint = BUILD_HINT[k if k in ("oro", "conv", "anom") else "regridded"]
        print(f"  MISSING {p.name:48s} -> {hint.format(model=model, scenario=scenario)}")
    if miss or src is None:
        return 1 if miss else 0
    # channel statistics vs the training normaliser (first run's stamp; all
    # v5 runs share the MERRA-2 normaliser for the channels they have)
    dates = src.common_time()
    pick = dates[np.linspace(0, len(dates) - 1, min(60, len(dates))).astype(int)]
    P = src.read_pred(pick)
    st = next(iter(stamps.values()))
    names = list(st["input_channels"][:-1])
    mean, std = np.asarray(st["norm_mean_x"]), np.asarray(st["norm_std_x"])
    logc = set(int(c) for c in st["norm_log_channels_x"])
    worst = 0.0
    print(f"channel check on {len(pick)} days spread over {pick[0].date()}..{pick[-1].date()} "
          f"(z = (GCM mean - MERRA-2 mean) / MERRA-2 std; ratio = GCM std / MERRA-2 std)")
    for i, c in enumerate(src.predictor_channels):
        if c not in names:
            continue
        j = names.index(c)
        x = P[:, i][np.isfinite(P[:, i])]
        if j in logc:
            x = np.log1p(np.maximum(x, 0))
        z = (x.mean() - mean[j]) / max(std[j], 1e-12)
        r = x.std() / max(std[j], 1e-12)
        tiny = 1e-6 * max(1.0, abs(mean[j]))
        spread_bad = x.std() > tiny and std[j] > tiny and (r > 5 or r < 0.2)   # constant channels skip
        flag = "  <-- CHECK UNITS" if abs(z) > Z_STOP or spread_bad else ""
        worst = max(worst, abs(z))
        print(f"  {c:11s} z {z:+6.2f}  std ratio {r:5.2f}{flag}")
    if worst > Z_STOP:
        print("!! a channel is far outside the training distribution - fix before applying")
        return 2
    print("inputs OK")
    return 0


def blockcorr_climatology(arms, src, dates, mask, static, aux_static, H, W, cf, out_root,
                          model, scenario, stride, chunk) -> int:
    """Block x calendar-month mean of the learned block corrections b_T [K],
    b_P [log ratio] and eps_kuo, from every `stride`-th day of `dates`
    (they are block-constant fields: one value per block and day)."""
    import xarray as xr
    h, w = H // cf, W // cf
    days_all = dates[::max(1, stride)]
    Ydummy1 = np.where(mask, 0.0, np.nan).astype("float32")                  # (H, W)
    t0 = time.time()
    for k, arm in arms.items():
        S = {v: np.zeros((12, h, w)) for v in ("b_T", "b_P", "eps_kuo")}
        N = np.zeros((12, 1, 1))
        for yr in sorted(set(days_all.year)):
            days = days_all[days_all.year == yr]
            P = src.read_pred(days)[..., :H, :W]
            for c0 in range(0, len(days), chunk):
                sl = slice(c0, c0 + chunk)
                Pa = P[sl][:, arm.idx]; n = Pa.shape[0]
                Yd = np.repeat(Ydummy1[None], n, 0)[:, None].repeat(4, 1)
                _, par = arm.predict(np.concatenate([Pa, np.repeat(arm.static[None], n, 0)], 1), Yd,
                                     np.concatenate([Pa, np.repeat(aux_static[None], n, 0)], 1),
                                     arm.aux, arm.xch, months=days[sl].month.values)
                mon = days[sl].month.values - 1
                for v in S:
                    b = np.asarray(par[v], np.float64).reshape(n, h, cf, w, cf).mean((2, 4))
                    for i, mm in enumerate(mon):
                        S[v][mm] += b[i]
                for mm in mon:
                    N[mm] += 1
        clim = {v: (S[v] / np.maximum(N, 1)).astype("float32") for v in S}
        f = out_root / f"blockcorr_clim_{k}.nc"
        out_root.mkdir(parents=True, exist_ok=True)
        xr.Dataset({v: (("month", "blat", "blon"), clim[v]) for v in clim},
                   coords={"month": np.arange(1, 13)},
                   attrs={"description": f"block x calendar-month mean of the learned block corrections of run {k}, "
                                         f"driver {model}/{scenario}, {days_all[0].date()}..{days_all[-1].date()}, "
                                         f"every {stride}th day ({int(N.sum())} days); b_T in K, b_P log ratio, "
                                         "eps_kuo in [0,1]",
                          "days_per_month": json.dumps([int(x) for x in N.ravel()])}).to_netcdf(f)
        lm = mask.reshape(h, cf, w, cf).any((1, 3))
        log.info("%s: b_T %+.2f K, b_P x%.2f, eps_kuo %.2f (land blocks, %d days) -> %s (%.0fs)", k,
                 float(clim["b_T"][:, lm].mean()), float(np.exp(clim["b_P"][:, lm].mean())),
                 float(clim["eps_kuo"][:, lm].mean()), int(N.sum()), f.name, time.time() - t0)
    return 0


def write_year(path: Path, lat, lon, days, fields: dict, attrs: dict) -> None:
    import netCDF4
    tmp = path.with_suffix(".tmp.nc")
    with netCDF4.Dataset(tmp, "w") as nc:
        nc.createDimension("time", None); nc.createDimension("lat", len(lat)); nc.createDimension("lon", len(lon))
        t = nc.createVariable("time", "f8", ("time",))
        t.units, t.calendar, t.standard_name = "days since 1850-01-01", "proleptic_gregorian", "time"
        t[:] = netCDF4.date2num(days.to_pydatetime(), t.units, t.calendar)
        for n, v, u in (("lat", lat, "degrees_north"), ("lon", lon, "degrees_east")):
            x = nc.createVariable(n, "f8", (n,)); x[:] = v; x.units = u
        meta = {"tas": ("K", "air_temperature", "near-surface air temperature, daily mean"),
                "tasmax": ("K", "air_temperature", "daily maximum near-surface air temperature"),
                "tasmin": ("K", "air_temperature", "daily minimum near-surface air temperature"),
                "pr": ("mm day-1", "precipitation_amount", "precipitation, expected value (physics/network mean)"),
                "pr_stoch": ("mm day-1", "precipitation_amount",
                             "precipitation, one Bernoulli-gamma realisation around pr (use for wet-day "
                             "frequency, percentiles, Rx1day; cells sampled independently)")}
        for k, a in fields.items():
            v = nc.createVariable(k, "f4", ("time", "lat", "lon"), zlib=True, complevel=4,
                                  chunksizes=(1, len(lat), len(lon)), fill_value=np.float32(np.nan))
            v.units, v.standard_name, v.long_name = meta[k]
            v[:] = a
        nc.setncatts({k: (json.dumps(v) if not isinstance(v, (str, int, float)) else v)
                      for k, v in attrs.items()})
    tmp.rename(path)


def resolve_threads(threads, deterministic: bool):
    """Thread count for the run: --deterministic means one thread (Nov 20); any other explicit count with it is an error."""
    if not deterministic:
        return threads
    if threads not in (None, 1):
        raise ValueError(f"--deterministic runs on one thread; drop --threads {threads}")
    return 1


def _versions() -> dict:
    """python / numpy / tensorflow versions of this process (recorded in every output file, Nov 20)."""
    import platform
    import tensorflow as tf
    return {"python": platform.python_version(), "numpy": np.__version__, "tensorflow": tf.__version__}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", default=None, help="GCM (default: first of namelist models)")
    ap.add_argument("--scenario", default="historical")
    ap.add_argument("--arms", nargs="+", default=None,
                    help="run tags under piml_runs/<train member>_<tag> (default: every finished run)")
    ap.add_argument("--years", nargs=2, type=int, default=None, metavar=("FIRST", "LAST"))
    ap.add_argument("--stochastic", action="store_true", help="also write pr_stoch")
    ap.add_argument("--chunk", type=int, default=8, help="days per forward pass")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out-dir", default=None, help="default <output_dir>/downscaled")
    ap.add_argument("--check", action="store_true", help="inputs and channel statistics only")
    ap.add_argument("--blockcorr-clim", action="store_true",
                    help="physics runs only: run on this driver (normally merra2) over --years, every "
                         "--day-stride-th day, and write the block x calendar-month climatology of the "
                         "learned block corrections (b_T, b_P, eps_kuo) to <out>/blockcorr_clim_<run>.nc; "
                         "no fields are written")
    ap.add_argument("--day-stride", type=int, default=4)
    ap.add_argument("--smooth-blocks", action="store_true",
                    help="physics arms: inference-time smooth block reconstruction (Oct 22, option 2)")
    ap.add_argument("--frozen", action="store_true",
                    help="physics runs only: hold b_T, b_P and eps_kuo at their training climatology "
                         "(blockcorr_clim_<run>.nc) instead of the state-dependent learned values; "
                         "output to <model>_<scenario>_frozen/")
    # Oct 30 (Tum, option 1): rain tables (m, p_wet/alpha) blurred at this sigma, temperature tables stay at the
    # trained map_sigma (physics place-and-season runs only; compare_mapsigma.py). Recorded in the output attribute
    # map_sigma_pr ("none" = as trained); an existing file with another value is stale.
    ap.add_argument("--map-sigma-pr", type=float, default=None,
                    help="physics place-and-season runs: inference blur (cells) of the rain tables only")
    ap.add_argument("--out-suffix", default="",
                    help="appended to the output folder name, e.g. _mspr2 for a MERRA-2 reference at --map-sigma-pr 2")
    # Nov 22 (TASK_attribution A1): application-only ablation of the learned sub-grid terms of the physics core
    ap.add_argument("--ablate", nargs="+", default=None, choices=("cT", "rT", "g", "m0"),
                    help="physics place-and-season runs: set the cell x month temperature map c_T to 0 (cT), the trunk "
                         "residual r_T to 0 (rT), the half-range factors g_up = g_dn = 1 (g), the rain redistribution "
                         "factor m0 = 1 (m0); default off = the trained model")
    ap.add_argument("--deterministic", action="store_true",
                    help="bit-reproducible run: tf.config.experimental.enable_op_determinism() and one thread "
                         "(slower; default off = production behaviour)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import xarray as xr
    import yaml
    from piml.patches import FieldSources
    from evaluate_piml import Arm, discover_arms

    pc = yaml.safe_load(open(a.config))["piml"]
    model = a.model or pc["models"][0]
    member = pc["train"].get("member", pc["models"][0])
    inter = Path(pc["intermediate_dir"]); pdir = inter / "piml"
    cf = int(pc.get("coarse_factor", 10)); width = int(pc["train"]["width"])
    runs = discover_arms(Path(pc["output_dir"]), member, a.arms)
    if not runs:
        log.error("no finished runs found for %s", a.arms); return 1
    stamps = {k: json.loads((d / "run_stamp.json").read_text()) for k, d in runs.items()}
    drv = {k for k, st in stamps.items() if st.get("pr_driver", "pr") != "pr"}
    if drv:
        log.error("runs %s were trained on a block-corrected driver; not supported here", sorted(drv)); return 1
    files, oro, conv = inputs_needed(pc, stamps, model, a.scenario)

    terrain = xr.open_dataset(pdir / "terrain.nc")

    class Src(FieldSources):
        def read_pred(self, dates):
            cols = ([self._p[k].sel(time=dates).values for k in self.predictor_files]
                    + [self._o[k].sel(time=dates).values for k in self._o])
            return np.stack(cols, 1).astype("float32")

    anom = anom_needed(pc, stamps, model, a.scenario)
    ready = (all(p.exists() for p in files.values()) and oro.exists() and (conv is None or conv.exists())
             and (anom is None or anom.exists()))
    src = None
    if ready:
        src = Src(target_files={}, predictor_files={k: str(p) for k, p in files.items()},
                  terrain=terrain, orographic_file=str(oro),
                  convective_file=str(conv) if conv is not None else None,
                  anomaly_file=str(anom) if anom is not None else None).open()
    rc = check(pc, stamps, model, a.scenario, files, oro, conv, src)
    if a.check or rc:
        return rc

    # Nov 20 (TASK_manuscript_fixes item 4): --deterministic = TF op determinism + one thread, so a re-run is bit-identical
    # whatever the machine load; the default (off) keeps the production behaviour. The stored v7i MERRA-2 run (Oct 27,
    # --threads 6) and a --threads 2 re-run differ in the last float32 digits (5_evaluate/diag_reproducibility.csv).
    try:
        a.threads = resolve_threads(a.threads, a.deterministic)
    except ValueError as e:
        log.error("%s", e); return 1
    if a.threads:
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(a.threads)
        tf.config.threading.set_inter_op_parallelism_threads(max(1, a.threads // 2))
    if a.deterministic:
        tf.config.experimental.enable_op_determinism()
        log.info("deterministic mode: TF op determinism on, 1 thread")

    # static land mask = training's: land_frac > 0 and observed by every target
    obs = FieldSources(target_files={v: str(inter / f"obs_{v}_regridded.nc") for v in TARGETS},
                       predictor_files={}, terrain=terrain).open()
    lat, lon = terrain["lat"].values, terrain["lon"].values
    H, W = (len(lat) // cf) * cf, (len(lon) // cf) * cf
    mask = ((terrain["land_frac"].values > 0) & obs.target_mask())[:H, :W]
    static = src.static_stack()[:, :H, :W]
    aux_static = np.stack([np.asarray(terrain[c].values, "float32")[:H, :W]
                           for c in ("elev", "elev_anom", "land_frac")], 0)
    arms = {k: Arm(k, d, cf, width, tuple(src.static_channels)) for k, d in runs.items()}
    for arm in arms.values():
        if arm.needs_zdrv:                                 # v7h: the driving model's own surface height
            from evaluate_piml import load_zdrv
            arm.zdrv = load_zdrv(pdir, model, (len(terrain["lat"]) // cf) * cf, (len(terrain["lon"]) // cf) * cf)
    if a.smooth_blocks:
        for k, arm in arms.items():
            if arm.arch == "physics":
                arm.model.core.smooth_blocks = True
                log.info("%s: smooth block reconstruction ON (inference only)", k)
    for k, arm in arms.items():
        arm.mspr = "none"
        if a.map_sigma_pr is not None and arm.arch == "physics" and arm.ps and float(arm.ps.get("map_sigma", 0.0)) > 0:
            arm.model.core.map_sigma_pr = float(a.map_sigma_pr)
            arm.mspr = f"{a.map_sigma_pr:g}"
            log.info("%s: rain-table map_sigma -> %s, temperature tables stay %g (inference only)", k, arm.mspr,
                     arm.model.core.map_sigma)
    for k, arm in arms.items():
        arm.abl = "none"
        if a.ablate:
            if arm.arch != "physics" or not arm.ps:
                log.error("--ablate applies to physics place-and-season runs only, not %s", k); return 1
            arm.model.core.ablate = frozenset(a.ablate)
            arm.abl = ",".join(sorted(a.ablate))
            log.info("%s: ablated terms %s (inference only)", k, arm.abl)
    ch = list(src.predictor_channels)
    for k, arm in arms.items():
        miss = [c for c in arm.pred_ch if c not in ch]
        if miss:
            log.error("%s needs channels %s", k, miss); return 1
        arm.idx = [ch.index(c) for c in arm.pred_ch]
        arm.static = arm.static_stack(terrain, H, W)      # v7e: per-run static channels

    dates = src.common_time()
    if a.years:
        dates = dates[(dates.year >= a.years[0]) & (dates.year <= a.years[1])]
    years = sorted(set(dates.year))
    out_root = Path(a.out_dir) if a.out_dir else Path(pc["output_dir"]) / "downscaled"
    odir = out_root / (f"{model}_{a.scenario}" + ("_frozen" if a.frozen else "") + a.out_suffix)
    if a.blockcorr_clim or a.frozen:
        notphys = [k for k, arm in arms.items() if arm.arch != "physics"]
        if notphys:
            log.error("--blockcorr-clim / --frozen apply to physics runs only, not %s", notphys); return 1
    h, w = H // cf, W // cf
    if a.blockcorr_clim:
        return blockcorr_climatology(arms, src, dates, mask, static, aux_static, H, W, cf, out_root,
                                     model, a.scenario, a.day_stride, a.chunk)
    clim = {}
    if a.frozen:
        import xarray as xr
        for k in arms:
            fc = out_root / f"blockcorr_clim_{k}.nc"
            if not fc.exists():
                log.error("%s missing: run apply_piml.py --model merra2 --blockcorr-clim first", fc); return 1
            with xr.open_dataset(fc) as ds:
                clim[k] = {"bT_fix": ds["b_T"].values, "bP_fix": ds["b_P"].values, "ek_fix": ds["eps_kuo"].values}
            if clim[k]["bT_fix"].shape != (12, h, w):
                log.error("%s: shape %s, expected (12, %d, %d)", fc, clim[k]["bT_fix"].shape, h, w); return 1
        log.info("frozen block corrections from blockcorr_clim_<run>.nc -> %s", odir)
    log.info("applying %d run(s) to %s/%s, %d-%d (%d days), grid %dx%d, %d land cells",
             len(arms), model, a.scenario, years[0], years[-1], len(dates), H, W, int(mask.sum()))
    t0 = time.time()
    done = 0
    for yr in years:
        todo = []
        for k in arms:
            fo = odir / k / f"msape_{model}_{a.scenario}_{k}_{yr}.nc"
            if not fo.exists():
                todo.append(k); continue
            # Oct 25 (audit): an existing file counts as done only if it came from THIS training run and options
            with xr.open_dataset(fo) as ds_:
                rc, sb = ds_.attrs.get("run_created"), ds_.attrs.get("smooth_blocks")
                ms = ds_.attrs.get("map_sigma_pr", "none")
                ab = ds_.attrs.get("ablate", "none")
            want_sb = str(bool(a.smooth_blocks and arms[k].arch == "physics"))
            if rc != arms[k].stamp.get("created", "") or sb != want_sb or ms != arms[k].mspr or ab != arms[k].abl:
                log.error("%s exists from another run or option (run_created %s, smooth_blocks %s, map_sigma_pr %s; "
                          "this call %s, %s, %s) - stale; remove it", fo, rc, sb, ms, arms[k].stamp.get("created", ""),
                          want_sb, arms[k].mspr); return 1
        if not todo:
            continue
        days = dates[dates.year == yr]
        P = src.read_pred(days)[..., :H, :W]
        T = len(days)
        Ydummy = np.where(mask[None, None], 0.0, np.nan).astype("float32").repeat(T, 0).repeat(len(TARGETS), 1)
        for k in todo:
            arm = arms[k]
            out = {v: np.full((T, H, W), np.nan, "float32") for v in TARGETS}
            stoch = np.full((T, H, W), np.nan, "float32") if (a.stochastic and arm.lik == "bgamma") else None
            rng = np.random.default_rng(zlib.crc32(f"{k}|{model}|{a.scenario}|{yr}".encode()))
            for c0 in range(0, T, a.chunk):
                sl = slice(c0, c0 + a.chunk)
                Pa = P[sl][:, arm.idx]
                n = Pa.shape[0]
                fix = None
                if a.frozen:
                    mon = days[sl].month.values - 1
                    fix = {kk: np.stack([np.repeat(np.repeat(np.nan_to_num(c[mm]), cf, 0), cf, 1) for mm in mon])
                           for kk, c in clim[k].items()}
                fld, par = arm.predict(np.concatenate([Pa, np.repeat(arm.static[None], n, 0)], 1), Ydummy[sl],
                                       np.concatenate([Pa, np.repeat(aux_static[None], n, 0)], 1),
                                       arm.aux, arm.xch, fix=fix, months=days[sl].month.values)
                ok = mask[None] & np.all(np.isfinite(Pa), axis=1)
                for v in TARGETS:
                    out[v][sl] = np.where(ok, fld[v], np.nan)
                if stoch is not None:
                    stoch[sl] = np.where(ok, arm.sample_pr(fld["pr"], par, rng), np.nan)
            if stoch is not None:
                out["pr_stoch"] = stoch
            st = arm.stamp
            attrs = {"title": f"MSAPE-ML-SP downscaled {model} {a.scenario}, run {k}",
                     "institution": "School of Energy and Environment, University of Phayao",
                     "source_gcm": model, "experiment": a.scenario, "run": k,
                     "run_arch": st["arch"], "run_physics_strict": str(st.get("physics_strict")),
                     "run_residual_max_K": float(st.get("residual_max_K") or 0.0),
                     "run_seed": str(st.get("seed")), "run_created": st.get("created", ""),
                     "training": f"{st['member']} -> AgERA5 (T) / CHIRPS (pr), years {st['train_years'][0]}-{st['train_years'][-1]}",
                     "grid": "0.1 deg, block-aligned part of the MSAPE grid; NaN outside the training land mask",
                     "inputs": ", ".join(sorted(p.name for p in list(files.values()) + [oro] + ([conv] if conv else []) + ([anom] if anom else []))),
                     "stochastic_seed": "crc32(run|model|scenario|year)" if stoch is not None else "none",
                     "block_corrections": ("FROZEN at the training climatology (blockcorr_clim_%s.nc)" % k
                                           if a.frozen else
                                           "learned tables, block x calendar month (place and season only)"
                                           if arm.ps else "learned, state-dependent"),
                     "smooth_blocks": str(bool(a.smooth_blocks and arm.arch == "physics")),   # the inference flag only
                     # Oct 25: what the run was TRAINED with (the flag above said False for v7g, trained smooth)
                     "run_core_options": json.dumps({k_: v_ for k_, v_ in (arm.ps or {}).items()
                                                     if k_ in ("smooth_blocks", "smooth_sigma", "map_sigma", "hr_unit_mean",
                                                               "pwet_table")}),
                     "map_sigma_pr": arm.mspr,                  # Oct 30: rain-table blur at inference ("none" = as trained)
                     "ablate": arm.abl,                         # Nov 22: ablated learned terms at inference ("none" = trained model)
                     "run_driver_sigma": float(st.get("driver_sigma") or 0.0),
                     "run_patch": json.dumps(st.get("patch", {})),
                     # Nov 20: process settings that decide the last float32 digits (diag_reproducibility.py)
                     "apply_threads": str(a.threads or "default"),
                     "apply_deterministic": str(bool(a.deterministic)),
                     "apply_versions": json.dumps(_versions()),
                     "created": datetime.now().isoformat(timespec="seconds")}
            f = odir / k / f"msape_{model}_{a.scenario}_{k}_{yr}.nc"
            f.parent.mkdir(parents=True, exist_ok=True)
            if arm.abl != "none" and not (f.parent / "run_stamp_ablate.json").exists():   # Nov 22: run stamp copy + switches
                (f.parent / "run_stamp_ablate.json").write_text(json.dumps({**st, "ablate": arm.abl}, indent=1))
            write_year(f, lat[:H], lon[:W], days, out, attrs)
            done += 1
        el = time.time() - t0
        log.info("  %d done (%d run-years, %.0fs)", yr, done, el)
    log.info("finished: %d run-year file(s) in %s (%.0fs)", done, odir, time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
