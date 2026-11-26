#!/usr/bin/env python3
"""
Train the joint physics-constrained downscaler.

    python scripts/train_piml.py --config config/namelist_piml.yaml
    python scripts/train_piml.py --config ... --no-orographic     # ablation
    python scripts/train_piml.py --config ... --w-lapse 0 --w-cons 0

The ablation flags exist because the claim this project has to defend is not
"the model runs" but "the physics helps". `--no-orographic` and zeroed
constraint weights give the comparison runs that test it, using the SAME code
path as the full model - a separate script for the baseline would leave open
whether a difference came from the physics or from the plumbing.
"""
from __future__ import annotations

import argparse
import json
import logging
import math

import numpy as np
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# NOTE: the heavy imports (TensorFlow via piml.training) live INSIDE main().
# With the process loader, macOS 'spawn' re-imports this file in every worker
# as its main module; a top-level TensorFlow import would cost each worker
# seconds and hundreds of MB for nothing.
log = logging.getLogger("train_piml")
TARGETS = ("tas", "tasmax", "tasmin", "pr")


def main() -> int:
    import xarray as xr
    import yaml
    from piml.patches import FieldSources, PatchDataset, PatchSpec
    from piml.training import (build_model, build_physics_model, fit,
                               make_dataset, make_physics_dataset,
                               make_physics_dataset_mp, split_by_time)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", help="ensemble member (default: first in config)")
    ap.add_argument("--arch", choices=("physics", "cnn"), default="physics",
                    help="physics: WRF operators as the forward model "
                         "(PhysicsDownscaler); cnn: constrained CNN baseline "
                         "(Downscaler) for the ablation")
    ap.add_argument("--no-orographic", action="store_true")
    ap.add_argument("--threads", type=int, default=None,
                    help="cap TensorFlow's CPU threads (used by ./msape sweep so "
                         "concurrent runs share the cores instead of fighting)")
    ap.add_argument("--no-physics-strict", action="store_true",
                    help="free arm: trunk sees w_oro, wide m range (ablation)")
    ap.add_argument("--physics-strict", action="store_true",
                    help="withhold w_oro/steadiness from the trunk and narrow the "
                         "rain redistribution factor, so the orographic effect can "
                         "enter only through eps*S (the physics pathway)")
    ap.add_argument("--residual-max-K", type=float, default=0.0,
                    help="physics arch only: allow a bounded learned residual "
                         "on T (0 = pure physics)")
    ap.add_argument("--pr-likelihood", choices=("bgamma", "log_mse"), default=None,
                    help="rain loss: bgamma = Bernoulli-gamma likelihood around the "
                         "physics mean (default from namelist loss.pr_likelihood); "
                         "log_mse = the original log1p-MSE (dry-biased, kept for "
                         "comparison)")
    ap.add_argument("--w-cons", type=float)
    ap.add_argument("--w-lapse", type=float)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--tag", default="", help="suffix for the output directory")
    ap.add_argument("--seed", type=int, default=None,
                    help="replicate run: fixes the weight initialisation (TF/NumPy/"
                         "Python seeds) AND shifts the data order, and writes to "
                         "<tag>_s<seed>. Omitted = the original unseeded run "
                         "(directory without suffix), counted as replicate 0")
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel data loaders (physics arch); default from "
                         "namelist train.workers, else 1")
    ap.add_argument("--loader", choices=("process", "thread"), default=None,
                    help="process: one OS process per worker, own HDF5 lock and "
                         "memory (default); thread: threads inside the training "
                         "process")
    ap.add_argument("--place-season", dest="place_season", action="store_true", default=None,
                    help="v7: block corrections as block x month tables and sub-grid "
                         "cell x month maps (default from namelist train.place_season)")
    ap.add_argument("--no-place-season", dest="place_season", action="store_false")
    a = ap.parse_args()
    if a.seed is not None:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(int(a.seed))
    if a.threads:
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(int(a.threads))
        tf.config.threading.set_inter_op_parallelism_threads(max(1, int(a.threads) // 2))

    cfg = yaml.safe_load(open(a.config))
    pc = cfg["piml"]
    inter = Path(pc["intermediate_dir"])
    piml_dir = inter / "piml"
    # The TRAINING source (perfect prognosis: era5) is distinct from the
    # GCM(s) the trained core is applied to (pc["models"]).
    member = a.model or pc["train"].get("member", pc["models"][0])
    cf = int(pc.get("coarse_factor", 10))

    w_cons = pc["loss"]["w_conservation"] if a.w_cons is None else a.w_cons
    w_lapse = pc["loss"]["w_lapse"] if a.w_lapse is None else a.w_lapse
    epochs = int(a.epochs or pc["train"]["epochs"])
    pr_lik = a.pr_likelihood or pc["loss"].get("pr_likelihood", "log_mse")
    w_pr_nll = float(pc["loss"].get("w_pr_nll", 1.0))
    w_pr_mass = float(pc["loss"].get("w_pr_mass", 0.0)) if pr_lik == "bgamma" else 0.0
    w_pr_budget = float(pc["loss"].get("w_pr_budget", 0.0)) if pr_lik == "bgamma" else 0.0
    w_pr_tail = float(pc["loss"].get("w_pr_tail", 0.0)) if pr_lik == "bgamma" else 0.0   # A4t, Nov 6
    pr_tail_file = pc["loss"].get("pr_tail_file") if w_pr_tail > 0 else None
    pr_tail_stopgrad = bool(pc["loss"].get("pr_tail_stopgrad", False))   # a4u, Nov 7
    lr_sched = pc["train"].get("lr_schedule", "constant")
    decay_steps = (epochs * int(pc["train"]["steps_per_epoch"])
                   if lr_sched == "cosine" else None)
    run_version = str(pc["train"].get("run_version", "") or "")

    terrain = xr.open_dataset(piml_dir / "terrain.nc")
    if "dhdx" not in terrain:
        log.error("terrain.nc has no dhdx: rebuild it with "
                  "scripts/build_piml_inputs.py --overwrite")
        return 1

    targets = {v: str(inter / f"obs_{v}_regridded.nc") for v in TARGETS}
    # driving rain: raw ("pr") or block-corrected ("prbc-qm", written by
    # 3_inputs/build_pr_driver_bc.py); the CHANNEL stays "pr"
    pr_driver = str(pc["train"].get("pr_driver", "pr"))
    preds = {v: str(inter / f"gcm_{member}_{pr_driver if v == 'pr' else v}_{pc['train']['scenario']}"
                    f"_regridded.nc") for v in pc["predictors"]}
    missing = [p for p in list(targets.values()) + list(preds.values())
               if not Path(p).exists()]
    if missing:
        log.error("%d input file(s) missing, first: %s", len(missing), missing[0])
        return 1

    oro = None if a.no_orographic else str(
        piml_dir / f"oro_{member}_{pc['train']['scenario']}.nc")
    if oro and not Path(oro).exists():
        log.error("orographic file %s not found; build it or pass "
                  "--no-orographic deliberately", oro)
        return 1

    # Kuo convective source (namelist train.convective): an input channel for
    # every arch, and a physical input the physics core rains out
    use_conv = bool(pc["train"].get("convective", False))
    conv_sfx = str(pc["train"].get("conv_suffix", "") or "")       # v7h: "_ps" = Kuo source at surface pressure
    conv = str(piml_dir / f"conv_{member}_{pc['train']['scenario']}{conv_sfx}.nc") if use_conv else None
    if conv and not Path(conv).exists():
        log.error("convective file %s not found; build it with "
                  "3_inputs/build_convective.py", conv)
        return 1
    # v7c: daily block anomalies of the driver (namelist train.block_anomalies)
    use_anom = bool(pc["train"].get("block_anomalies", False))
    anom = str(piml_dir / f"anom_{member}_{pc['train']['scenario']}.nc") if use_anom else None
    if anom and not Path(anom).exists():
        log.error("anomaly file %s not found; build it with 3_inputs/build_block_anomalies.py", anom)
        return 1
    # v7e: namelist train.static_channels may swap the block-based terrain inputs for the smooth ones (elev_anom_s,
    # elev_subgrid_std_s; 3_inputs/add_smooth_statics.py); recorded in the stamp and used per run by evaluate/apply
    sc = pc["train"].get("static_channels")
    if sc:
        missing = [c for c in sc if c not in terrain]
        if missing:
            log.error("terrain.nc lacks %s (run 3_inputs/add_smooth_statics.py)", missing); return 1
    # v7h (Oct 25 audit): driver surface height (namelist train.driver_datum) and land-only driver blur
    datum = bool(pc["train"].get("driver_datum", False))
    zdrv = str(piml_dir / f"zdrv_{member}.nc") if datum else None
    if zdrv and not Path(zdrv).exists():
        log.error("driver height %s not found; build it with 3_inputs/build_driver_orog.py", zdrv); return 1
    land_only = bool(pc["train"].get("driver_land_only", False))
    src = FieldSources(target_files=targets, predictor_files=preds,
                       terrain=terrain, orographic_file=oro,
                       convective_file=conv, anomaly_file=anom, driver_orog_file=zdrv,
                       **({"static_channels": tuple(sc)} if sc else {})).open()
    log.info("predictor channels: %s", src.predictor_channels)

    dates = src.common_time()
    sp = split_by_time(dates, pc["train"]["val_years"],
                       pc["train"].get("test_years", []))

    spec = PatchSpec(size=int(pc["patch"]["size"]),
                     stride=int(pc["patch"]["stride"]), coarse_factor=cf,
                     min_valid_frac=float(pc["patch"]["min_valid_frac"]),
                     full_coverage=bool(pc["patch"].get("full_coverage", False)))   # Oct 25: every land cell in a patch
    bs = int(pc["train"]["batch_size"])
    from piml.batching import place_grid
    ps_on = bool(pc["train"].get("place_season", False) if a.place_season is None else a.place_season)
    ps = place_grid(terrain.sizes["lat"], terrain.sizes["lon"], cf) if ps_on else None
    if ps is not None:
        from piml.batching import ANOM
        if use_anom:
            ps["anom_channels"] = list(ANOM)
        for k in ("hr_unit_mean", "pwet_table", "smooth_blocks"):
            if pc["train"].get(k, False):
                ps[k] = True
        for k in ("smooth_sigma", "map_sigma", "mu_wet_max", "datum_gamma"):
            if pc["train"].get(k):
                ps[k] = float(pc["train"][k])
        if datum:
            ps["driver_datum"] = True
        if pc["train"].get("pwet_mode"):
            ps["pwet_mode"] = str(pc["train"]["pwet_mode"])
    elif datum or pc["train"].get("pwet_mode"):
        log.error("driver_datum / pwet_mode need train.place_season"); return 1
    log.info("place-and-season tables: %s", ps)

    tr = PatchDataset(src, spec, sp["train"],
                      chunk_days=int(pc["train"].get("chunk_days", 64)),
                      seed=0 if a.seed is None else int(a.seed), place_season=ps_on,
                      driver_sigma=float(pc["train"].get("driver_sigma") or 0.0),
                      driver_land_only=land_only)
    # loader workers shuffle with seed_base + i: a replicate sees a different order
    tr.seed_base = 1000 if a.seed is None else 1000 + 100 * int(a.seed)
    nx, ny = tr.fit_normalisers(n_days=int(pc["train"].get("norm_days", 200)))
    tr.nx, tr.ny = nx, ny
    va = PatchDataset(src, spec, sp["val"], nx, ny,
                      chunk_days=int(pc["train"].get("chunk_days", 64)), seed=1,
                      place_season=ps_on, driver_sigma=float(pc["train"].get("driver_sigma") or 0.0),
                      driver_land_only=land_only)

    if a.arch == "physics":
        if a.no_orographic:
            log.error("the physics core needs w_oro; --no-orographic is only "
                      "meaningful with --arch cnn")
            return 1
        workers = int(a.workers if a.workers is not None
                      else pc["train"].get("workers", 1))
        loader = a.loader or pc["train"].get("loader", "process")
        strict = bool(a.physics_strict or pc["train"].get("physics_strict", False))
        if a.no_physics_strict:
            strict = False
        hide = tuple(pc["train"].get("hide_from_trunk", ["w_oro", "steadiness"])) if strict else ()
        m_range = tuple(pc["train"].get("m_range_strict", [0.5, 2.0])) if strict \
            else tuple(pc["train"].get("m_range", [0.2, 3.0]))
        log.info("data loaders: %d parallel (%s); physics-strict=%s hide=%s m_range=%s",
                 workers, loader, strict, hide, m_range)
        if loader == "process" and workers > 1:
            tpath = str(piml_dir / "terrain.nc")
            train_ds = make_physics_dataset_mp(tr, tpath, bs, TARGETS, workers=workers,
                                               hide_from_trunk=hide)
            val_ds = make_physics_dataset_mp(va, tpath, bs, TARGETS, repeat=False,
                                             workers=min(workers, 2), hide_from_trunk=hide)
        else:
            train_ds = make_physics_dataset(tr, bs, TARGETS, workers=workers,
                                            hide_from_trunk=hide)
            val_ds = make_physics_dataset(va, bs, TARGETS, repeat=False,
                                          workers=min(workers, 2), hide_from_trunk=hide)
        n_ch = train_ds.element_spec[0]["fields"].shape[-1]
        lp = pc["loss"].get("w_lapse_prior", 0.01)
        bl = pc["loss"].get("w_bias_l2", 0.01)
        model = build_physics_model(
            n_ch, ny, coarse_factor=cf, width=int(pc["train"]["width"]),
            w_lapse_prior=float(lp), w_bias_l2=float(bl),
            residual_max_K=float(a.residual_max_K),
            learning_rate=float(pc["train"]["learning_rate"]), m_range=m_range,
            pr_likelihood=pr_lik, w_pr_nll=w_pr_nll, w_pr_mass=w_pr_mass,
            w_pr_budget=w_pr_budget, lr_decay_steps=decay_steps,
            use_kuo=use_conv, place_season=ps, w_pr_tail=w_pr_tail,
            pr_tail_q=(np.load(pr_tail_file)["q"] if pr_tail_file else None), pr_tail_stopgrad=pr_tail_stopgrad)
        if pc["train"].get("map_sigma_pr") is not None:   # a4w, Nov 7: train with the inference rain-table blur (--map-sigma-pr)
            if not ps:
                log.error("train.map_sigma_pr needs train.place_season"); return 1
            model.core.map_sigma_pr = float(pc["train"]["map_sigma_pr"])
            log.info("rain-table map_sigma_pr %.2f during training (temperature tables %.2f)", model.core.map_sigma_pr, model.core.map_sigma)
    else:
        train_ds = make_dataset(tr, bs, TARGETS)
        n_ch = train_ds.element_spec[0]["fields"].shape[-1]
        val_ds = make_dataset(va, bs, TARGETS, n_channels=n_ch, repeat=False)
        model = build_model(n_ch, ny, coarse_factor=cf, width=int(pc["train"]["width"]),
                            w_cons=w_cons, w_lapse=w_lapse,
                            learning_rate=float(pc["train"]["learning_rate"]),
                            pr_likelihood=pr_lik, w_pr_nll=w_pr_nll,
                            w_pr_mass=w_pr_mass, w_pr_budget=w_pr_budget,
                            lr_decay_steps=decay_steps, place_season=ps)

    tag = a.tag or (a.arch + ("_strict" if a.arch == "physics" and strict else "")
                    + ("_nooro" if a.no_orographic else ""))
    # new rain loss -> new directory: never append to (or overwrite) a run
    # trained with the old loss (CSVLogger appends; weights would be replaced)
    if pr_lik == "bgamma" and "_bg" not in tag:
        tag += "_bg"
    # train.run_version (e.g. "v3") separates configurations that share a
    # loss name, so a new run never appends to an older run's directory
    if run_version and not tag.endswith("_" + run_version):
        tag += "_" + run_version
    if a.seed is not None:
        tag += f"_s{int(a.seed)}"
    out = Path(pc["output_dir"]) / f"{member}_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    stamp = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "member": member, "scenario": pc["train"]["scenario"],
        "arch": a.arch, "residual_max_K": a.residual_max_K,
        "physics_strict": strict if a.arch == "physics" else None,
        "hidden_from_trunk": list(hide) if a.arch == "physics" else None,
        "m_range": list(m_range) if a.arch == "physics" else None,
        "workers": int(a.workers if a.workers is not None else pc["train"].get("workers", 1)),
        "loader": a.loader or pc["train"].get("loader", "process"),
        "threads": a.threads,
        "pr_likelihood": pr_lik, "w_pr_nll": w_pr_nll, "w_pr_mass": w_pr_mass,
        "lr_schedule": lr_sched, "learning_rate": float(pc["train"]["learning_rate"]),
        "epochs": epochs, "steps_per_epoch": int(pc["train"]["steps_per_epoch"]),
        "run_version": run_version, "seed": a.seed, "pr_driver": pr_driver, "w_pr_budget": w_pr_budget,
        "w_pr_tail": w_pr_tail, "pr_tail_file": pr_tail_file, "pr_tail_stopgrad": pr_tail_stopgrad, "map_sigma_pr_train": pc["train"].get("map_sigma_pr"),
        "orographic": bool(oro), "convective": use_conv,
        "place_season": ps,
        "driver_sigma": float(pc["train"].get("driver_sigma") or 0.0),
        "driver_land_only": land_only,                       # v7h
        "conv_suffix": conv_sfx,                             # v7h
        "driver_orog_file": Path(zdrv).name if zdrv else None,   # v7h: per model zdrv_<model>.nc at apply time
        "pr_trunc": pc["train"].get("pr_trunc"),             # v7h sampler truncation (evaluate_piml.Arm.sample_pr)
        "use_kuo": bool(use_conv and a.arch == "physics"),
        "w_conservation": w_cons, "w_lapse": w_lapse,
        "w_lapse_prior": pc["loss"].get("w_lapse_prior"),
        "w_bias_l2": pc["loss"].get("w_bias_l2"),
        # fixed physical bounds of the core (not configurable; recorded so an
        # evaluation/application built with changed defaults is refused)
        "core_bounds": ({"bT_max": model.core.bT_max, "bP_max_ratio": math.exp(model.core.lnbP),
                         "f_range": list(model.core.f_range), "rh_crit": model.core.rh_crit,
                         "alpha_range": list(model.core.alpha_range), "m_range": list(model.core.m_range)}
                        if a.arch == "physics" else None),
        "aux_channels": list(tr.aux_channels),
        "channels": int(n_ch),
        "predictor_channels": list(src.predictor_channels),
        "static_channels": list(src.static_channels),
        "patch": {"size": spec.size, "stride": spec.stride,
                  "coarse_factor": cf, "min_valid_frac": spec.min_valid_frac, "full_coverage": spec.full_coverage},
        "train_years": sorted(set(sp["train"].year.tolist())),
        "val_years": sorted(set(sp["val"].year.tolist())),
        "n_patches": len(tr.origins),
        # BOTH normalisers, with the channel order they apply to. Without
        # nx a scenario run can only reproduce the input scaling by re-running
        # this exact code path on these exact years; any drift shifts every
        # input channel silently.
        "input_channels": list(src.predictor_channels)
                          + list(src.static_channels) + ["valid"],
        "norm_mean_x": [float(v) for v in nx.mean],
        "norm_std_x": [float(v) for v in nx.std],
        "norm_log_channels_x": [int(c) for c in nx.log_channels],
        "target_channels": list(TARGETS),
        "norm_mean_y": [float(v) for v in ny.mean],
        "norm_std_y": [float(v) for v in ny.std],
        "norm_raw_std_y": [float(v) for v in ny.raw_std],
    }
    (out / "run_stamp.json").write_text(json.dumps(stamp, indent=2))
    log.info("run stamp -> %s", out / "run_stamp.json")

    fit(model, train_ds, val_ds, epochs=epochs,
        steps_per_epoch=int(pc["train"]["steps_per_epoch"]),
        validation_steps=int(pc["train"].get("validation_steps", 50)),
        out_dir=str(out))
    log.info("done: %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
