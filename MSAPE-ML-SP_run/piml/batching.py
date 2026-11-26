"""
Batch assembly for the physics core - numpy only.

Kept free of TensorFlow on purpose: the parallel loader runs this in worker
PROCESSES, and importing TensorFlow in each of them costs seconds and
hundreds of MB apiece for nothing.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

TARGETS = ("tas", "tasmax", "tasmin", "pr")

PHYS_FROM_AUX = ("tas", "tasmax", "tasmin", "pr", "huss", "psl", "w_oro",
                 "elev", "elev_anom")
# physical inputs used only when the run has them (older runs do not)
# v7c: daily 1-deg block anomalies of the driver (3_inputs/build_block_anomalies.py)
ANOM = tuple(f"a_{v}" for v in ("tas", "tasmax", "tasmin", "pr", "huss", "psl", "uas", "vas"))
OPTIONAL_PHYS = ("S_kuo",) + ANOM + ("cell_id", "block_id", "month", "z_drv")   # z_drv: v7h driver height
# v7 place-and-season channels: which cell and block of the block-aligned grid,
# and which calendar month (0-11). Index channels, not fields: never normalised,
# never seen by the trunk, only used to look up the learned tables.
PLACE_SEASON = ("cell_id", "block_id", "month")


# v7f (Oct 23): the coarse driver fields, bilinearly interpolated to 0.1 deg, carry curvature kinks along their native
# grid lines (MERRA-2 0.5 x 0.625 deg; each GCM its own); a light Gaussian blur of these channels removes them before
# the model sees them (regional means kept). Terrain-derived channels (w_oro, steadiness), and a_* are not touched (S_kuo is, from v7g).
# v7g (Oct 23): S_kuo added - it is constant per 1-deg block and left the strongest block lines (excess curvature
# 5.1 on block rows); only the scratch v7f test used driver_sigma before this change
DRIVER_CHANNELS = ("tas", "tasmax", "tasmin", "pr", "huss", "psl", "uas", "vas", "S_kuo", "z_drv")
# v7h (Oct 25 audit): z_drv, the driver's own surface height, is blurred exactly like the driver fields it belongs to.


def smooth_driver(P: np.ndarray, channels, sigma: float, land: np.ndarray = None) -> np.ndarray:
    """P (T, C, H, W) predictor stack in `channels` order; Gaussian blur (cells, 'nearest' edges) of the driver channels.

    land (H, W) bool, v7h (Oct 25 audit): LAND-ONLY blur on land cells - normalised convolution G(x*L)/G(L) - so sea
    values cannot leak into narrow land (southern peninsula: +0.21 K tas, +0.39 K tasmin from the sea-including blur);
    sea cells keep the plain blur. None = plain blur everywhere (v7f/v7g)."""
    if not sigma or sigma <= 0:
        return P
    from scipy.ndimage import gaussian_filter
    idx = [i for i, c in enumerate(channels) if c in DRIVER_CHANNELS]
    if not idx:
        return P
    out = P.copy()
    sub = out[:, idx].astype("float64")
    if not np.isfinite(sub).all():
        raise ValueError("smooth_driver: non-finite driver values (the driver must be defined everywhere)")
    g = lambda x: gaussian_filter(x, sigma=(0, 0, sigma, sigma), mode="nearest")
    plain = g(sub)
    if land is not None:
        L = np.asarray(land, bool)
        if L.shape != sub.shape[-2:]:
            raise ValueError(f"smooth_driver: land mask {L.shape} != field {sub.shape[-2:]}")
        Lf = L.astype("float64")[None, None]
        den = g(np.broadcast_to(Lf, sub.shape[:1] + (1,) + L.shape).copy())
        num = g(sub * Lf)
        plain = np.where(L[None, None] & (den > 1e-6), num / np.maximum(den, 1e-12), plain)
    out[:, idx] = plain.astype(P.dtype)
    return out


def place_ids(nlat: int, nlon: int, cf: int) -> np.ndarray:
    """(2, nlat, nlon) float32: cell index i*Wb + j and block index
    (i//cf)*(Wb//cf) + j//cf on the block-aligned grid (Hb, Wb) = whole cf-blocks
    from the origin, the grid the conservation layer and the evaluation use.
    Cells outside it are NaN, so the batch masks them out of the loss."""
    hb, wb = (nlat // cf) * cf, (nlon // cf) * cf
    i, j = np.meshgrid(np.arange(nlat), np.arange(nlon), indexing="ij")
    inside = (i < hb) & (j < wb)
    cell = np.where(inside, i * wb + j, np.nan)
    block = np.where(inside, (i // cf) * (wb // cf) + j // cf, np.nan)
    return np.stack([cell, block], 0).astype("float32")


def place_grid(nlat: int, nlon: int, cf: int) -> dict:
    """Table sizes for place_ids (recorded in the run stamp)."""
    hb, wb = (nlat // cf) * cf, (nlon // cf) * cf
    return {"grid": [hb, wb], "n_cells": hb * wb, "n_blocks": (hb // cf) * (wb // cf),
            "full_grid": [nlat, nlon], "coarse_factor": cf}


def month_channel(months: np.ndarray, h: int, w: int) -> np.ndarray:
    """(T, 1, h, w) float32 calendar month 0-11 (months given 1-12)."""
    m = np.asarray(months, "float32") - 1.0
    if m.min() < 0 or m.max() > 11:
        raise ValueError(f"months must be 1-12, got {m.min() + 1}..{m.max() + 1}")
    return np.broadcast_to(m[:, None, None, None], (len(m), 1, h, w)).astype("float32")


def phys_keys(aux_channels: Sequence[str]) -> tuple:
    """Keys of the `phys` dict for these AUX channels, in a fixed order."""
    return (PHYS_FROM_AUX + tuple(c for c in OPTIONAL_PHYS if c in aux_channels)
            + ("land",))


def to_physics_batch(X: np.ndarray, Y: np.ndarray, A: np.ndarray,
                     aux_channels: Sequence[str],
                     targets: Sequence[str] = TARGETS,
                     x_channels: Optional[Sequence[str]] = None,
                     hide_from_trunk: Sequence[str] = ()):
    """
    Batch for PhysicsDownscaler: normalised `fields` for the trunk, and a
    `phys` dict of PHYSICAL-unit inputs the WRF operators consume.

    Units are the pipeline's: K, mm/day, kg/kg, Pa, m/s, m. A cell is masked
    out of the loss - and out of every block mean - if any target OR any
    physical input is non-finite there, because a NaN through the physics is
    a NaN in every gradient.
    """
    def cl(a):
        return np.ascontiguousarray(np.moveaxis(a, 1, -1))

    Xl, Yl, Al = cl(X), cl(Y), cl(A)
    if hide_from_trunk:
        # Physics-strict mode: these channels are withheld from the network
        # so the effect they carry can enter ONLY through the physics
        # operators (they remain in `phys`, which is read from AUX). Without
        # this the trunk sees w_oro directly and reproduces any orographic
        # pattern through the free redistribution factor, and the physics
        # pathway eps*S is switched off as redundant (MERRA-2 run, Sep 23:
        # eps -> 0.009 by epoch 4).
        if x_channels is None:
            raise ValueError("hide_from_trunk needs x_channels (names of X's columns)")
        keep = [i for i, c in enumerate(x_channels) if c not in set(hide_from_trunk)]
        Xl = Xl[..., keep]
    finite_x = np.isfinite(Xl).all(axis=-1, keepdims=True)
    fields = np.concatenate([np.nan_to_num(Xl, nan=0.0, posinf=0.0, neginf=0.0),
                             finite_x.astype("float32")], axis=-1)

    missing = [c for c in PHYS_FROM_AUX + ("land_frac",) if c not in aux_channels]
    if missing:
        raise KeyError(f"physics core needs {missing} among the AUX channels; "
                       f"have {list(aux_channels)}")
    phys, ok = {}, np.ones(Xl.shape[:-1] + (1,), bool)
    for c in phys_keys(aux_channels)[:-1]:
        i = aux_channels.index(c)
        v = Al[..., i:i + 1]
        ok &= np.isfinite(v)
        phys[c] = np.nan_to_num(v, nan=0.0).astype("float32")
    lf = Al[..., aux_channels.index("land_frac"):aux_channels.index("land_frac") + 1]
    obs_ok = np.isfinite(Yl).all(axis=-1, keepdims=True)
    land = ok & (np.nan_to_num(lf, nan=0.0) > 0.0)
    land = (land & obs_ok).astype("float32")
    phys["land"] = land

    obs, mask = {}, {}
    for i, v in enumerate(targets):
        o = Yl[..., i:i + 1]
        obs[v] = np.nan_to_num(o, nan=0.0).astype("float32")
        mask[v] = (np.isfinite(o) & (land > 0)).astype("float32")
    return ({"fields": fields.astype("float32"), "phys": phys},
            {"obs": obs, "mask": mask})


