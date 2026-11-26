"""
Static terrain predictors for the physics-constrained spatial downscaler.

These are the fields that carry the SUB-GRID information. The GCM supplies the
large-scale state; what distinguishes one 0.1 deg cell from its neighbours
inside the same GCM cell is almost entirely the surface - elevation, roughness,
slope, aspect, land/sea. So these are the inputs the network needs in order to
have anything to say at the fine scale, and two of them (`elev_anom`,
`elev_coarse`) are also the terms the lapse-rate constraint is written in.

Key quantity: `elev_anom = elev_fine - elev_coarse`, the departure of a target
cell's elevation from the mean elevation of the GCM-scale block containing it.
WRF's `real.exe` adjusts a coarse temperature field onto finer topography with
a standard-atmosphere lapse rate (see WRF/dyn_em/module_initialize_real.F,
"Standard atmosphere -6.5 K/km lapse rate for the extrapolation"). The same
relation, applied to `elev_anom`, is the physics constraint on downscaled
temperature:

    T_fine - T_coarse  ~  -GAMMA * elev_anom

Nothing here depends on the GCM or on time, so it is computed once and cached.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import xarray as xr

logger = logging.getLogger("MSAPE-ML-SP.PIML.terrain")

# Standard-atmosphere lapse rate, K per metre (WRF uses -6.5 K/km).
GAMMA_STD = 6.5e-3


@dataclass
class GridSpec:
    """The 0.1 deg target grid."""
    lat: np.ndarray
    lon: np.ndarray

    @property
    def shape(self) -> Tuple[int, int]:
        return len(self.lat), len(self.lon)

    @property
    def dlat(self) -> float:
        return float(abs(self.lat[1] - self.lat[0]))

    @property
    def dlon(self) -> float:
        return float(abs(self.lon[1] - self.lon[0]))

    @property
    def dlat_signed(self) -> float:
        """
        Spacing WITH its sign: negative when latitude descends with index.

        The unsigned spacing is fine for a distance; it is wrong for a
        gradient. numpy.gradient differentiates with respect to the INDEX, so
        on a north-to-south grid d/d(index) is minus d/d(north). Dividing by
        an unsigned spacing would flip the sign of dh/dy, which flips aspect
        north for south and, once the wind is dotted into it, turns every
        windward slope into a leeward one. Hence signed, everywhere a
        gradient is taken.
        """
        return float(self.lat[1] - self.lat[0])

    @property
    def dlon_signed(self) -> float:
        return float(self.lon[1] - self.lon[0])

    @classmethod
    def from_file(cls, path: str) -> "GridSpec":
        ds = xr.open_dataset(path)
        try:
            la = [c for c in ds.coords if "lat" in c.lower()][0]
            lo = [c for c in ds.coords if "lon" in c.lower()][0]
            return cls(np.asarray(ds[la].values, dtype=float),
                       np.asarray(ds[lo].values, dtype=float))
        finally:
            ds.close()


def _block_stats(dem_lat: np.ndarray, dem_lon: np.ndarray, dem: np.ndarray,
                 grid: GridSpec) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Aggregate a fine DEM onto the target grid by exact cell assignment.

    The DEM grid is not aligned with the target grid (ETOPO starts at
    4.0042 N, the target at 4.50 N), so `coarsen` would silently mis-register
    the two. Each DEM point is instead assigned to the target cell whose
    centre it is nearest, and cells with no DEM point are returned as NaN
    rather than zero - the DEM stops at 23.99 N while the target grid runs to
    25.0 N, and a silent zero there would read as sea level.

    Returns (mean, std, count) on the target grid.
    """
    nlat, nlon = grid.shape
    ilat = np.rint((dem_lat - grid.lat[0]) / (grid.lat[1] - grid.lat[0])).astype(int)
    ilon = np.rint((dem_lon - grid.lon[0]) / (grid.lon[1] - grid.lon[0])).astype(int)
    ok_lat = (ilat >= 0) & (ilat < nlat)
    ok_lon = (ilon >= 0) & (ilon < nlon)

    IL = np.broadcast_to(ilat[:, None], dem.shape)
    IO = np.broadcast_to(ilon[None, :], dem.shape)
    M = np.broadcast_to(ok_lat[:, None], dem.shape) & \
        np.broadcast_to(ok_lon[None, :], dem.shape) & np.isfinite(dem)

    flat = (IL[M] * nlon + IO[M]).astype(np.int64)
    vals = dem[M].astype(np.float64)
    n = np.bincount(flat, minlength=nlat * nlon).astype(np.float64)
    s = np.bincount(flat, weights=vals, minlength=nlat * nlon)
    s2 = np.bincount(flat, weights=vals ** 2, minlength=nlat * nlon)

    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, s / n, np.nan)
        var = np.where(n > 0, s2 / n - mean ** 2, np.nan)
    std = np.sqrt(np.clip(var, 0, None))
    return (mean.reshape(nlat, nlon), std.reshape(nlat, nlon),
            n.reshape(nlat, nlon))


def _block_mean_coarse(field: np.ndarray, factor: int) -> np.ndarray:
    """
    Mean over non-overlapping factor x factor blocks, broadcast back to the
    fine grid. This is the GCM-scale field the fine grid must be consistent
    with; the same operator is reused by the conservation constraint, so the
    two are guaranteed to speak about the same blocks. Edge blocks that do not
    divide evenly are averaged over what they contain.
    """
    nlat, nlon = field.shape
    out = np.full_like(field, np.nan, dtype=float)
    for i0 in range(0, nlat, factor):
        for j0 in range(0, nlon, factor):
            blk = field[i0:i0 + factor, j0:j0 + factor]
            if np.isfinite(blk).any():
                out[i0:i0 + factor, j0:j0 + factor] = np.nanmean(blk)
    return out


def _terrain_gradient(elev: np.ndarray, grid: GridSpec
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """
    dh/dx (eastward) and dh/dy (northward), both in metres per metre.

    These are the components the orographic forcing needs: w = u.grad(h) is
    built from them directly, so they are stored rather than reconstructed
    from slope and aspect (which would lose the sign convention at exactly
    the step where the sign is the whole point).

    Spacing is signed (see GridSpec.dlat_signed) and the longitudinal spacing
    shrinks with cos(lat), so it is computed per row rather than once.
    """
    R = 6_371_000.0
    dy_m = np.deg2rad(grid.dlat_signed) * R
    dx_m = (np.deg2rad(grid.dlon_signed) * R
            * np.cos(np.deg2rad(grid.lat))[:, None])
    g_lat, g_lon = np.gradient(elev)
    with np.errstate(invalid="ignore", divide="ignore"):
        dhdy = g_lat / dy_m
        dhdx = np.where(np.abs(dx_m) > 1.0, g_lon / dx_m, np.nan)
    return dhdx, dhdy


def _slope_aspect(dhdx: np.ndarray, dhdy: np.ndarray
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Slope (radians) and aspect decomposed into sin/cos.

    Aspect is returned as its sine and cosine rather than as an angle: the
    angle is discontinuous at north (0 and 2*pi are the same direction), and
    a network fed the raw angle would see a cliff there.

    Aspect is the direction the slope FACES, i.e. the downslope direction
    -grad(h), measured counter-clockwise from east, so aspect_cos = 1 is an
    east-facing slope and aspect_sin = 1 a north-facing one. (An earlier
    version negated only the y component, which put the documented convention
    and the arithmetic at odds; the features were still usable but they did
    not mean what the docstring said.)
    """
    slope = np.arctan(np.hypot(dhdx, dhdy))
    aspect = np.arctan2(-dhdy, -dhdx)
    return slope, np.sin(aspect), np.cos(aspect)


def _stencil_valid(covered: np.ndarray) -> np.ndarray:
    """
    Cells whose full 3x3 gradient stencil sits on covered DEM.

    A centred difference taken next to a hole reads the fill value, not the
    terrain. The DEM used here stops short of the northern edge of the target
    grid, so the row adjacent to the gap would otherwise acquire a gradient
    of about two kilometres per cell - an invented escarpment, finite and
    plausible-looking, in exactly the place a reviewer would ask about. Those
    cells are marked invalid so they are masked rather than learned from.
    """
    ok = covered.copy()
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            ok &= np.roll(np.roll(covered, di, axis=0), dj, axis=1)
    ok[0, :] = ok[-1, :] = False          # roll wraps; the true edge does not
    ok[:, 0] = ok[:, -1] = False
    return ok


def build_terrain(dem_path: str, grid_file: str, coarse_factor: int = 10,
                  out_path: Optional[str] = None) -> xr.Dataset:
    """
    Compute and optionally cache the static terrain predictors.

    coarse_factor is the number of target cells per side in a "GCM-scale"
    block (10 -> 1.0 deg, close to the 1.25-1.87 deg native spacing of the
    ensemble). It defines `elev_coarse`/`elev_anom` here and MUST match the
    factor used by the conservation constraint.
    """
    grid = GridSpec.from_file(grid_file)
    ds = xr.open_dataset(dem_path)
    try:
        name = [v for v in ds.data_vars][0]
        la = [c for c in ds.coords if "lat" in c.lower()][0]
        lo = [c for c in ds.coords if "lon" in c.lower()][0]
        dem = np.asarray(ds[name].values, dtype=float)
        dem_lat = np.asarray(ds[la].values, dtype=float)
        dem_lon = np.asarray(ds[lo].values, dtype=float)
    finally:
        ds.close()

    # ETOPO is topography AND bathymetry: the sea floor is negative, and
    # -2000 m off the Andaman coast is a real number in the file. Left in,
    # it does three wrong things at every coast. (1) A 1 deg block half
    # covered by sea has a block-mean elevation near -750 m, so a sea-level
    # coastal cell gets elev_anom ~ +750 m and the lapse prior wants it
    # ~5 K colder than its block. (2) The shelf break enters dh/dx as a
    # 1000 m drop over two cells, so w_oro on coastal land is dominated by
    # phantom uplift off the sea floor - larger than any real orographic
    # signal in the domain. (3) The stencil check does not see the coast as
    # a gap, so all of it passes as valid. Found in review, not by a test:
    # the synthetic DEM was 61% negative and every test passed.
    #
    # Sea is therefore NOT terrain here. Block statistics for elevation are
    # taken over LAND DEM points only; for the gradient, the sea surface is
    # a flat plane at 0 m, so the coast is a slope down to sea level and
    # nothing more.
    # Land is dem >= 0: the sea floor is negative everywhere except the
    # single coastline pixel at exactly 0, while delta land (Chao Phraya,
    # Mekong, Irrawaddy) sits at 0-3 m and a strict > 0 would drop delta
    # cells that carry observations.
    dem_land = np.where(dem >= 0.0, dem, np.nan)
    _, _, n_all = _block_stats(dem_lat, dem_lon, dem, grid)
    mean, std, n_land = _block_stats(dem_lat, dem_lon, dem_land, grid)
    covered = n_all > 0                       # any DEM point at all
    is_land = n_land > 0                      # at least one land point
    with np.errstate(invalid="ignore", divide="ignore"):
        land_frac = np.where(covered, n_land / np.maximum(n_all, 1), np.nan)
    # A covered cell with no land point is sea surface: 0 m, no relief. It
    # stays a defined number (not NaN) so that a coastal patch is not full
    # of holes in the static channels; land_frac = 0 is what tells the
    # network it is water. Cells the DEM does not cover at all stay NaN.
    mean = np.where(covered & ~is_land, 0.0, mean)
    std = np.where(covered & ~is_land, 0.0, std)
    if not covered.all():
        rows = np.where(~covered.any(axis=1))[0]
        logger.warning(
            "DEM does not cover %d of %d target cells (%.1f%%)%s; those cells "
            "carry NaN terrain and must be masked, not zero-filled",
            int((~covered).sum()), covered.size,
            100 * (~covered).mean(),
            f", including whole rows {rows.min()}-{rows.max()} "
            f"(lat {grid.lat[rows.min()]:.2f}-{grid.lat[rows.max()]:.2f})"
            if rows.size else "")

    # Block mean over LAND cells only. The lapse-rate relation is between a
    # land cell and the land around it; a block half covered by sea would
    # otherwise centre its anomaly on 0 m water and call every hill in it
    # anomalously high. A block with no land at all has no meaningful
    # coarse elevation and is left NaN (nothing is ever trained there).
    elev_coarse = _block_mean_coarse(np.where(is_land, mean, np.nan),
                                     coarse_factor)
    elev_anom = mean - elev_coarse

    # Gradient on "elevation with the sea at 0 m": valid wherever the DEM
    # covers the stencil, land or sea, so coastal cells keep their slope
    # (the coast is where orographic rain matters most). Masked only where
    # the DEM itself is absent.
    grad_ok = _stencil_valid(covered)
    elev_for_grad = np.where(covered & is_land, mean, 0.0)
    elev_for_grad = np.where(np.isfinite(elev_for_grad), elev_for_grad, 0.0)
    dhdx, dhdy = _terrain_gradient(elev_for_grad, grid)
    slope, asp_sin, asp_cos = _slope_aspect(dhdx, dhdy)
    for a in (dhdx, dhdy, slope, asp_sin, asp_cos):
        a[~grad_ok] = np.nan
    if grad_ok.sum() < covered.sum():
        logger.info(
            "gradient masked on %d further cells adjacent to DEM gaps or the "
            "domain edge (%.2f%% of the grid); elevation there is still valid",
            int(covered.sum() - grad_ok.sum()),
            100 * (covered.sum() - grad_ok.sum()) / covered.size)

    out = xr.Dataset(
        {
            "elev":        (("lat", "lon"), mean.astype("float32")),
            "elev_subgrid_std": (("lat", "lon"), std.astype("float32")),
            "elev_coarse": (("lat", "lon"), elev_coarse.astype("float32")),
            "elev_anom":   (("lat", "lon"), elev_anom.astype("float32")),
            "slope":       (("lat", "lon"), slope.astype("float32")),
            "aspect_sin":  (("lat", "lon"), asp_sin.astype("float32")),
            "aspect_cos":  (("lat", "lon"), asp_cos.astype("float32")),
            "dhdx":        (("lat", "lon"), dhdx.astype("float32")),
            "dhdy":        (("lat", "lon"), dhdy.astype("float32")),
            "land_frac":   (("lat", "lon"), land_frac.astype("float32")),
            "dem_valid":   (("lat", "lon"), covered),
            "land_valid":  (("lat", "lon"), is_land),
            "grad_valid":  (("lat", "lon"), grad_ok),
        },
        coords={"lat": grid.lat, "lon": grid.lon},
        attrs={
            "coarse_factor": coarse_factor,
            "gamma_std_K_per_m": GAMMA_STD,
            "source_dem": os.path.basename(dem_path),
            "note": "elev_anom = elev - elev_coarse; the lapse-rate constraint "
                    "is written on elev_anom",
            "gradient": "dhdx eastward, dhdy northward, m per m; "
                        "w_oro = u*dhdx + v*dhdy (see piml/orographic.py)",
            "aspect_convention": "downslope direction, CCW from east",
            "sea": "bathymetry excluded: elev/elev_anom over land DEM points "
                   "only (NaN where a cell has no land); gradient taken with "
                   "the sea surface at 0 m",
        },
    )
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        out.to_netcdf(out_path)
        logger.info("terrain statics written to %s", out_path)
    return out
