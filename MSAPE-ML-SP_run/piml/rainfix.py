"""Oct 31 (Tum): analysis-level rain-table sigma 2 correction for GCM runs applied at the trained sigma 1 (MRI-ESM2-0,
EC-Earth3). The factor (6_apply/rain_sigma_factor.py -> downscaled/rainfix_mspr2_<run>.nc) is the MERRA-2-driven
1981-2014 cell x month ratio of mean rain at rain-table sigma 2 to sigma 1, for pr and pr_stoch.

    fix = RainFix(downscaled_dir)                        # or RainFix(None) = off
    arr = fix(run, "pr", arr, months, file_attrs)        # arr (T, H, W) or (T, ...) point values with idx=(iy, ix)

Applied only to runs that have a factor file AND to files written at sigma 1 (attribute map_sigma_pr missing or "none");
files already at sigma 2 pass unchanged, so a mixed call cannot double-correct. CNN runs have no factor file.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

VARS = ("pr", "pr_stoch")


class RainFix:
    def __init__(self, downscaled_dir):
        self.root = Path(downscaled_dir) if downscaled_dir else None
        self.cache = {}

    @property
    def on(self):
        return self.root is not None

    def factor(self, run, var):
        """(12, H, W) float32 factor of run/var, or None when the run has none (CNN) or the fix is off."""
        if self.root is None or var not in VARS:
            return None
        if run not in self.cache:
            f = self.root / f"rainfix_mspr2_{run}.nc"
            if f.exists():
                import xarray as xr
                with xr.open_dataset(f) as ds:
                    self.cache[run] = {v: np.nan_to_num(ds[f"{v}_factor"].values, nan=1.0).astype("float32") for v in VARS}
            elif run.startswith("physics_"):
                raise SystemExit(f"!! rain fix on but {f} missing (6_apply/rain_sigma_factor.py)")
            else:
                self.cache[run] = None
        c = self.cache[run]
        return None if c is None else c[var]

    def __call__(self, run, var, arr, months, attrs=None, idx=None):
        """months: calendar month 1-12 per time step. idx=(iy, ix) for point extraction (arr (T, n))."""
        fac = self.factor(run, var)
        if fac is None or (attrs is not None and str(attrs.get("map_sigma_pr", "none")) != "none"):
            return arr
        m = np.asarray(months) - 1
        if idx is not None:
            f = fac[:, idx[0], idx[1]][m]
        else:
            f = fac[m][(slice(None),) + tuple(slice(0, s) for s in arr.shape[1:])]
        return (arr * f).astype(arr.dtype, copy=False)
