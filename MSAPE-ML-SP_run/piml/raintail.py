"""
Wet-day amount quantile-delta adjustment of the stochastic rain (rain-tail task A3/A5, Nov 4; TASK_rainfix_2026-11-03.md).

The Bernoulli-gamma draw around the physics mean (piml/raindist.py, evaluate_piml.Arm.sample_pr) has too heavy an upper
tail (2010-2014: p99 +10 %, Rx1day +15 % vs CHIRPS for v7i). This is a post-processing step of Step 10, not physics:

FIT (training years, a run's own draws): per cell x calendar month, over a 3-month window (m-1, m, m+1), the quantiles at
TAU of the WET-DAY amounts (>= 1 mm) of the draw (Qm) and of CHIRPS (Qo); log factor log(Qo / Qm), smoothed over cells
(Gaussian, sigma 2 cells, land-normalised, as the rain tables at inference).
APPLY (any period; quantile delta mapping, Cannon et al. 2015, doi:10.1175/JCLI-D-14-00754.1): the non-exceedance tau of
each wet draw among the SAME period's wet draws in its cell's 3-month window, x' = max(x * f(tau), 1 mm), so a change in
each quantile between periods is kept; dry draws (< 1 mm) are unchanged, so the wet-day frequency stays the distribution's.
Then the amount above 1 mm is scaled per cell x month so that the period mean of the adjusted draw equals the period mean
of the deterministic rain P_out (the physics mean is not changed).
"""
from __future__ import annotations

import numpy as np

TAU = np.concatenate([np.linspace(0.0, 0.9, 91), 1 - np.geomspace(0.1, 5e-4, 40)[1:]]).astype("float64")
WET = 1.0


def window(months: np.ndarray, m: int) -> np.ndarray:
    return np.isin(months, [(m - 1) % 12, m, (m + 1) % 12])


def fit_wet_qdm(S: np.ndarray, O: np.ndarray, months: np.ndarray, idx: np.ndarray, grid, sigma: float = 2.0,
                min_weight: float = 0.0):
    """S, O (T, N) draw and CHIRPS on the N cells idx of the (hb, wb) grid; months (T,) 0-11 -> (log factor
    (12, len(TAU), M), cell index (M,)). With min_weight > 0 the smoothed field also covers grid cells outside idx whose
    land weight of the blur is >= min_weight (coastal cells the evaluation scores but the training mask leaves out)."""
    from scipy.ndimage import gaussian_filter
    hb, wb = grid
    lf = np.zeros((12, TAU.size, idx.size), "float32")
    for m in range(12):
        w = window(months, m)
        Sw = np.asarray(S[w]); Sw = np.where(Sw >= WET, Sw, np.nan)
        Ow = np.asarray(O[w]); Ow = np.where(Ow >= WET, Ow, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                Qm = np.nanquantile(Sw, TAU, axis=0); Qo = np.nanquantile(Ow, TAU, axis=0)
            r = np.log(Qo / Qm)
        lf[m] = np.where(np.isfinite(r), r, 0.0)
        del Sw, Ow
    if not sigma:
        return lf, idx
    land = np.zeros(hb * wb, "float32"); land[idx] = 1
    L = gaussian_filter(land.reshape(hb, wb), sigma, mode="nearest").ravel()
    out_idx = np.union1d(idx, np.flatnonzero(L >= min_weight)) if min_weight > 0 else idx
    out = np.zeros((12, TAU.size, out_idx.size), "float32")
    for m in range(12):
        for k in range(TAU.size):
            g = np.zeros(hb * wb, "float32"); g[idx] = lf[m, k]
            out[m, k] = (gaussian_filter(g.reshape(hb, wb), sigma, mode="nearest").ravel() / np.maximum(L, 1e-6))[out_idx]
    return out, out_idx


def apply_wet_qdm(S: np.ndarray, P: np.ndarray, months: np.ndarray, lf: np.ndarray) -> np.ndarray:
    """S draw, P deterministic mean (T, N), NaN = not scored; months (T,) 0-11; lf (12, len(TAU), N). Returns the adjusted
    draw (NaN where S is NaN). The mean constraint uses the cells' finite days of P and S together."""
    X = np.array(S, dtype="float32", copy=True)
    for m in range(12):
        sel = np.flatnonzero(months == m)
        if not sel.size:
            continue
        W = S[window(months, m)]
        Sm = S[sel]
        for j in range(Sm.shape[1]):
            wj = W[:, j]
            ww = np.sort(wj[np.isfinite(wj) & (wj >= WET)])
            wet = np.isfinite(Sm[:, j]) & (Sm[:, j] >= WET)
            if ww.size == 0 or not wet.any():
                continue
            tau = np.searchsorted(ww, Sm[wet, j], side="right") / ww.size
            X[sel[wet], j] = np.maximum(Sm[wet, j] * np.exp(np.interp(tau, TAU, lf[m, :, j])), WET)
        Xm = X[sel]; Pm = P[sel]
        ok = np.isfinite(Xm) & np.isfinite(Pm)
        tot_p = np.where(ok, Pm, 0).sum(0)
        low = np.where(ok, np.minimum(Xm, WET), 0).sum(0)
        exc = np.where(ok & (Xm >= WET), Xm - WET, 0).sum(0)
        s = np.clip((tot_p - low) / np.maximum(exc, 1e-6), 0.0, None)
        X[sel] = np.where(np.isfinite(Xm) & (Xm >= WET), WET + (Xm - WET) * s[None], Xm)
    return X
