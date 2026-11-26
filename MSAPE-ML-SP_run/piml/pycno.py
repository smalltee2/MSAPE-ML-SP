"""
Mass-conserving smooth reconstruction of the block-mean part of a downscaled field (Oct 23, option A).

The physics core holds every 1-degree block mean exactly, and its block-scale terms are constant inside a block,
so the block-mean part of its output is a staircase: steps at every block edge (5_evaluate/diag_blockiness.py:
rain edge ratio 2.5 vs 1.05 in CHIRPS). This module replaces ONLY that staircase by a smooth surface that keeps
every block mean exactly - Tobler's pycnophylactic interpolation (Tobler, 1979, J. Am. Stat. Assoc.;
reference to be verified before citing) - and leaves the within-block detail untouched:

    temperature (additive):        X' = X + (S - B)         with   mean_land(S | block) = B        for every block
    rain (multiplicative, >= 0):   P' = P * S / B           with   sum(P * S / B | block) = sum(P | block)

B is the block mean (over land cells) of the field, expanded to the grid; S is the smooth surface, found by
iterating "smooth, then re-impose the block constraint" (the constraint is applied last, so it holds to float
precision). For rain the constraint is weighted by the field itself, so dry cells stay dry and the block total is
exact; blocks with no rain (B < eps) are left unchanged. Cells outside the land mask are never changed.
"""
from __future__ import annotations

import numpy as np

EPS_P = 1e-3        # mm/day: blocks drier than this keep their (near-zero) rain unchanged


def _blocks(x, f):
    T, H, W = x.shape
    return x.reshape(T, H // f, f, W // f, f)


def block_sum(x, f):
    return _blocks(x, f).sum((2, 4))


def expand(b, f):
    return np.repeat(np.repeat(b, f, 1), f, 2)


def _smooth(x, valid):
    """3x3 mean over VALID cells (land), edges and sea excluded from the stencil; sea cells get their value from
    the nearest-in-stencil land cells so the surface continues across coasts without pulling towards zero."""
    w = valid.astype(x.dtype)
    xw = x * w
    num = np.zeros_like(x); den = np.zeros_like(x)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            a = np.roll(np.roll(xw, di, 1), dj, 2); b = np.roll(np.roll(w, di, 1), dj, 2)
            if di == -1: a[:, -1, :] = 0; b[:, -1, :] = 0
            if di == 1:  a[:, 0, :] = 0;  b[:, 0, :] = 0
            if dj == -1: a[:, :, -1] = 0; b[:, :, -1] = 0
            if dj == 1:  a[:, :, 0] = 0;  b[:, :, 0] = 0
            num += a; den += b
    with np.errstate(invalid="ignore", divide="ignore"):
        s = num / den
    return np.where(den > 0, s, x)


def pycno_surface(B, w, valid, f, n_iter=60, multiplicative=False):
    """
    Smooth surface S (T, H, W) with the weighted block mean of S equal to B in every block.
      B      (T, hb, wb)  target block values (nan where the block has no weight)
      w      (T, H, W)    constraint weights >= 0 (land mask for temperature, the rain field for rain)
      valid  (T, H, W)    cells that take part (land); others are returned as nan
    Additive adjustment (temperature) or multiplicative (rain, keeps S > 0).
    """
    Bn = np.where(np.isfinite(B), B, 0.0)
    S = expand(Bn, f).astype("float64")
    wsum = block_sum(w, f)
    ok = (wsum > 0) & np.isfinite(B)
    if multiplicative:
        ok &= B > EPS_P
    for _ in range(n_iter):
        S = _smooth(S, valid)
        wm = np.where(ok, block_sum(w * S, f) / np.where(wsum > 0, wsum, 1.0), np.nan)
        if multiplicative:
            k = np.where(ok, Bn / np.where(wm > 0, wm, 1.0), 1.0)
            S = S * expand(k, f)
        else:
            S = S + expand(np.where(ok, Bn - wm, 0.0), f)
    S = np.where(expand(ok, f), S, expand(Bn, f))          # blocks without a constraint: unchanged staircase
    return np.where(valid, S, np.nan)


def smooth_temperature(X, land, f, n_iter=60):
    """X (T, H, W) with nan outside land; returns X + (S - B), block means over land kept exactly."""
    valid = np.isfinite(X) & land
    w = valid.astype("float64")
    Xz = np.where(valid, X, 0.0).astype("float64")
    wsum = block_sum(w, f)
    with np.errstate(invalid="ignore", divide="ignore"):
        B = np.where(wsum > 0, block_sum(Xz, f) / wsum, np.nan)
    S = pycno_surface(B, w, valid, f, n_iter)
    out = Xz + S - expand(np.where(np.isfinite(B), B, 0.0), f)
    return np.where(valid, out, np.nan).astype(X.dtype)


def smooth_rain(P, land, f, n_iter=60):
    """P (T, H, W) >= 0 with nan outside land; returns P * S / B, block totals kept exactly, P' >= 0."""
    valid = np.isfinite(P) & land
    Pz = np.where(valid, np.maximum(P, 0.0), 0.0).astype("float64")
    w = valid.astype("float64")
    wsum = block_sum(w, f)
    with np.errstate(invalid="ignore", divide="ignore"):
        B = np.where(wsum > 0, block_sum(Pz, f) / wsum, np.nan)
    S = pycno_surface(B, Pz, valid, f, n_iter, multiplicative=True)
    Bx = expand(np.where(np.isfinite(B), B, 0.0), f)
    with np.errstate(invalid="ignore", divide="ignore"):
        fac = np.where(Bx > EPS_P, S / Bx, 1.0)
    out = Pz * fac
    return np.where(valid, out, np.nan).astype(P.dtype)
