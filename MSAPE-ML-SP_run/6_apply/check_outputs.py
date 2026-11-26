#!/usr/bin/env python3
"""
Oct 27 (Tum: no more silent stops or stale skips): is an output folder COMPLETE and CURRENT for a trained run?
A driver may skip a step only if this exits 0. File count alone is not evidence (CLAUDE.md failure pattern):
every *.nc (not ._*, not .tmp.nc) must open, and its run_created attribute must equal the run's run_stamp.json
"created"; the number of files must equal --n. Prints one line saying why not, exits 1.
Usage: python 6_apply/check_outputs.py --dir <folder> --run-dir <piml_runs/merra2_<run>> --n 34
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import netCDF4


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--map-sigma-pr", default=None,
                    help="Oct 30: also require this map_sigma_pr attribute (missing = 'none', as trained)")
    a = ap.parse_args()
    d = Path(a.dir)
    files = sorted(p for p in d.glob("*.nc") if not p.name.startswith("._") and not p.name.endswith(".tmp.nc")) if d.is_dir() else []
    if len(files) != a.n:
        print(f"{d}: {len(files)} of {a.n} files"); return 1
    created = json.loads((Path(a.run_dir) / "run_stamp.json").read_text())["created"]
    for f in files:
        try:
            with netCDF4.Dataset(f) as nc:
                rc = nc.getncattr("run_created") if "run_created" in nc.ncattrs() else None
                ms = nc.getncattr("map_sigma_pr") if "map_sigma_pr" in nc.ncattrs() else "none"
        except OSError as e:
            print(f"{f}: unreadable ({e})"); return 1
        if rc != created:
            print(f"{f}: run_created {rc} != run stamp {created} (stale)"); return 1
        if a.map_sigma_pr is not None and ms != a.map_sigma_pr:
            print(f"{f}: map_sigma_pr {ms} != {a.map_sigma_pr} (stale)"); return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
