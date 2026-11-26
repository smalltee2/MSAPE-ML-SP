#!/usr/bin/env python3
"""
Build the static and orographic inputs the PIML downscaler needs.

Consumes the REGRIDDED intermediates the existing preprocessor writes
(`gcm_<model>_<var>_<scenario>_regridded.nc`, `obs_<var>_regridded.nc`) and
produces, under <intermediate>/piml/:

    terrain.nc                    static terrain, incl. dhdx/dhdy/grad_valid
    oro_<model>_<scenario>.nc     w_oro and steadiness, daily

Run AFTER preprocessing has regridded sfcWind, uas_mon and vas_mon. It does
not regrid anything itself: doing so here would mean a second, independent
implementation of the step whose exact-box cropping bug already truncated
every GCM field once (HANDOFF, Sep 14).

    python scripts/build_piml_inputs.py --config config/namelist_piml.yaml
    python scripts/build_piml_inputs.py --config ... --terrain-only
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from piml.orographic import build_orographic, build_orographic_daily  # noqa: E402
from piml.terrain import build_terrain                # noqa: E402

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("build_piml_inputs")


def _grid_reference(inter: Path, cfg: dict) -> Path:
    """An existing regridded file defines the target grid; never re-derive it."""
    explicit = cfg.get("grid_file")
    if explicit:
        return Path(explicit)
    for v in ("tas", "tasmax", "tasmin", "pr"):
        p = inter / f"obs_{v}_regridded.nc"
        if p.exists():
            return p
    raise FileNotFoundError(
        f"no obs_*_regridded.nc in {inter} to take the target grid from; "
        "run preprocessing first or set grid_file in the config")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--terrain-only", action="store_true")
    ap.add_argument("--damp", action="store_true",
                    help="multiply w_oro by directional steadiness")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    pc = cfg["piml"]
    inter = Path(pc["intermediate_dir"])
    out = inter / "piml"
    out.mkdir(parents=True, exist_ok=True)

    # ---- terrain ---------------------------------------------------------
    tpath = out / "terrain.nc"
    if tpath.exists() and not a.overwrite:
        ter = xr.open_dataset(tpath)
        if "dhdx" not in ter:
            ter.close()
            log.warning("%s predates the orographic channel (no dhdx); "
                        "rebuilding", tpath)
            tpath.unlink()
        else:
            log.info("terrain already built: %s", tpath)
    if not tpath.exists():
        grid = _grid_reference(inter, pc)
        log.info("building terrain from %s on the grid of %s",
                 pc["dem_path"], grid.name)
        ter = build_terrain(pc["dem_path"], str(grid),
                            coarse_factor=int(pc.get("coarse_factor", 10)),
                            out_path=str(tpath))
    ter = xr.open_dataset(tpath)
    cov = float(ter["dem_valid"].values.mean())
    gok = float(ter["grad_valid"].values.mean())
    log.info("terrain: DEM covers %.1f%% of the grid, gradient valid on "
             "%.1f%%", 100 * cov, 100 * gok)
    if cov < 0.90:
        log.warning("the DEM leaves %.1f%% of the target grid uncovered - "
                    "check its latitude extent against the domain before "
                    "training, because those cells are dropped from every "
                    "patch", 100 * (1 - cov))
    if a.terrain_only:
        return 0

    # ---- orographic channel ---------------------------------------------
    # training source (ERA5) and application GCM(s): both need inputs
    models = list(dict.fromkeys([pc["train"].get("member", pc["models"][0])] + list(pc["models"])))
    scenarios = pc["scenarios"]
    n_ok = n_skip = n_miss = 0
    for m in models:
        for sc in scenarios:
            dest = out / f"oro_{m}_{sc}.nc"
            if m in ("era5", "merra2") and sc != "historical":
                continue                    # reanalysis has no scenarios
            if dest.exists() and not a.overwrite:
                log.info("SKIP %s (exists)", dest.name)
                n_skip += 1
                continue
            daily = {v: inter / f"gcm_{m}_{v}_{sc}_regridded.nc" for v in ("uas", "vas")}
            if all(p.exists() for p in daily.values()):
                # Daily vector wind (ERA5): exact, no Route A reconstruction.
                ds = {k: xr.open_dataset(p) for k, p in daily.items()}
                try:
                    uas = ds["uas"][list(ds["uas"].data_vars)[0]]
                    vas = ds["vas"][list(ds["vas"].data_vars)[0]]
                    build_orographic_daily(uas, vas, ter, out_path=str(dest))
                    log.info("OK   %s  (daily wind vector)", dest.name)
                    n_ok += 1
                finally:
                    for x in ds.values():
                        x.close()
                continue
            need = {v: inter / f"gcm_{m}_{v}_{sc}_regridded.nc"
                    for v in ("sfcWind", "uas_mon", "vas_mon")}
            absent = [str(p) for p in need.values() if not p.exists()]
            if absent:
                log.error("MISS %s/%s: neither daily uas/vas nor the Route A "
                          "trio found; first missing: %s", m, sc, absent[0])
                n_miss += 1
                continue
            ds = {k: xr.open_dataset(p) for k, p in need.items()}
            try:
                spd = ds["sfcWind"][list(ds["sfcWind"].data_vars)[0]]
                uas = ds["uas_mon"][list(ds["uas_mon"].data_vars)[0]]
                vas = ds["vas_mon"][list(ds["vas_mon"].data_vars)[0]]
                build_orographic(spd, uas, vas, ter, damp=a.damp,
                                 out_path=str(dest))
                log.info("OK   %s  (Route A: daily speed x monthly direction)", dest.name)
                n_ok += 1
            finally:
                for x in ds.values():
                    x.close()

    log.info("orographic: %d built, %d skipped, %d missing inputs",
             n_ok, n_skip, n_miss)
    # A missing input is a real failure, not a warning to scroll past: a
    # member silently without its orographic channel would train on a
    # different feature set from the rest of the ensemble.
    return 1 if n_miss else 0


if __name__ == "__main__":
    raise SystemExit(main())
