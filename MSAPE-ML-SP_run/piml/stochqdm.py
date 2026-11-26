"""Nov 5 (rain-tail task, Gate B): read the rd4 stochastic rain through its windowed wet-day amount QDM.

rd4 = rd1n occurrence refit + wet-day amount QDM (piml/raintail.py). On a GCM the QDM is applied after anchoring, per
analysis window (Tum, Nov 5: validation 1981-2014 as one window; projections 1995-2014, 2041-2060, 2081-2100), by
6_apply/rd4_qdm_store.py, which writes the adjusted draw to

    <downscaled>/<model>_<scenario>_<variant>_qdm<store>/<run>/pr_stoch_<model>_<scenario>_<run>_<year>.nc

    q = StochQDM(downscaled_dir, runs_root, store)      # store "val" / "proj" / None
    arr = q(model, scenario, variant, run, year, arr, attrs)   # arr = the file's pr_stoch (T, H, W) or its cropped part

A run whose run_stamp.json carries pr_tail_qdm MUST be read through a store: with store None, a missing year file, or a
store file built from another anchored file (run_created / anchor_shift_id differ), the analysis stops. Other runs pass
unchanged, so v7i / CNN calls are not affected.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class StochQDM:
    def __init__(self, downscaled_dir, runs_root, store=None):
        self.root = Path(downscaled_dir)
        self.runs_root = Path(runs_root)
        self.store = store
        self._has = {}

    def has_qdm(self, run) -> bool:
        if run not in self._has:
            f = self.runs_root / f"merra2_{run}" / "run_stamp.json"
            self._has[run] = bool(f.exists() and json.load(open(f)).get("pr_tail_qdm"))
        return self._has[run]

    def path(self, model, scen, variant, run, yr) -> Path:
        v = f"_{variant}" if variant else ""
        return self.root / f"{model}_{scen}{v}_qdm{self.store}" / run / f"pr_stoch_{model}_{scen}_{run}_{yr}.nc"

    def __call__(self, model, scen, variant, run, yr, arr, attrs=None, sel=None):
        """sel: boolean day selection the caller applied to the file's time axis (validate_gcm), or None"""
        if not self.has_qdm(run):
            return arr
        if not self.store:
            raise SystemExit(f"!! {run} has a wet-day amount QDM: read it with --qdm-store (6_apply/rd4_qdm_store.py)")
        p = self.path(model, scen, variant, run, yr)
        if not p.exists():
            raise SystemExit(f"!! {run} {scen} {yr}: QDM store file {p} missing (6_apply/rd4_qdm_store.py)")
        import netCDF4
        with netCDF4.Dataset(p) as d:
            d.set_auto_mask(False)
            if attrs is not None:
                for k in ("run_created", "anchor_shift_id"):
                    a, b = str(getattr(d, f"source_{k}", "")), str(attrs.get(k, ""))
                    if a != b:
                        raise SystemExit(f"!! {p.name}: built from {k} [{a}], anchored file has [{b}] - stale store")
            x = np.asarray(d["pr_stoch"][:], dtype="float32")
        if sel is not None:
            x = x[sel]
        sl = (slice(None),) + tuple(slice(0, s) for s in arr.shape[1:])
        x = x[sl]
        if x.shape != arr.shape:
            raise SystemExit(f"!! {p.name}: shape {x.shape} != {arr.shape}")
        return x
