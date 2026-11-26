"""
Quantile anchoring of the stochastic rain of a GCM-driven run (rain-tail task A8 = rd8, Nov 15; Tum's decision Nov 15).

Block anchoring (6_apply/anchor_blocks.py) moves the block x month MEAN of a GCM-driven run to the mean the same trained
run gives under MERRA-2 and leaves the daily distribution alone. Under MRI-ESM2-0 that distribution has fewer and heavier
rain days than under MERRA-2 (5_evaluate/diag_a8_driver_shape.txt), so the wet-day amount QDM fitted on MERRA-2
(piml/raintail.py) leaves a tail excess. Here the same anchoring idea is applied to the wet-day amount quantiles of the
draw: per cell x calendar month (3-month window, the TAU of piml/raintail.py)

    g(tau) = log[ Q_ref(tau) / Q_gcm(tau) ]

Q_ref = quantiles of the run's own MERRA-2-driven training draw (4_train/fit_raintail_refq.py, 1981-2009, the draw the
QDM factors were fitted on), Q_gcm = quantiles of the anchored GCM-driven historical draw over the same years. g is
smoothed over cells exactly as the QDM factors and ADDED to their log factor, so at application (quantile delta mapping
within each window, apply_wet_qdm unchanged) the historical draw takes the amount distribution the QDM was fitted for and
the change of each quantile between periods is kept. No observation enters g. Wet-day occurrence is not touched.
"""
from __future__ import annotations

import warnings

import numpy as np

from .raintail import TAU, WET, window


def wet_quantiles(S: np.ndarray, months: np.ndarray, chunk: int = 4000) -> np.ndarray:
    """S (T, N) draw, months (T,) 0-11 -> (12, len(TAU), N) quantiles of the wet-day amounts (>= WET) in the 3-month
    window of each calendar month; NaN where a cell has no wet day in the window."""
    Q = np.full((12, TAU.size, S.shape[1]), np.nan, "float32")
    for m in range(12):
        w = np.flatnonzero(window(months, m))
        for i in range(0, S.shape[1], chunk):
            x = np.asarray(S[w, i:i + chunk], dtype="float32")
            x = np.where(x >= WET, x, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                Q[m, :, i:i + chunk] = np.nanquantile(x, TAU, axis=0)
    return Q


def log_ratio(Qnum: np.ndarray, Qden: np.ndarray) -> np.ndarray:
    """log(Qnum / Qden), 0 where either is missing or not positive (as fit_wet_qdm)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(Qnum / Qden)
    return np.where(np.isfinite(r), r, 0.0).astype("float32")


def smooth_cells(lf: np.ndarray, idx: np.ndarray, grid, sigma: float = 2.0, min_weight: float = 0.0):
    """The cell smoothing of piml.raintail.fit_wet_qdm (Gaussian, land-normalised, optional extension to cells whose
    blur land weight >= min_weight) for a (12, K, len(idx)) field -> (field on out_idx, out_idx)."""
    from scipy.ndimage import gaussian_filter
    hb, wb = (int(g) for g in grid)
    if not sigma:
        return lf, idx
    land = np.zeros(hb * wb, "float32"); land[idx] = 1
    L = gaussian_filter(land.reshape(hb, wb), sigma, mode="nearest").ravel()
    out_idx = np.union1d(idx, np.flatnonzero(L >= min_weight)) if min_weight > 0 else idx
    out = np.zeros((12, lf.shape[1], out_idx.size), "float32")
    for m in range(12):
        for k in range(lf.shape[1]):
            g = np.zeros(hb * wb, "float32"); g[idx] = lf[m, k]
            out[m, k] = (gaussian_filter(g.reshape(hb, wb), sigma, mode="nearest").ravel() / np.maximum(L, 1e-6))[out_idx]
    return out, out_idx
