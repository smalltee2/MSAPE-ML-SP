"""
Block-scale bias correction of the DRIVING precipitation (numpy only).

The physics core conserves the driver's 1-deg block rain (times a bounded
learned factor): P_out block mean = bm(P_c), P_c = pr_driver * exp(b_P).
Every configuration so far has therefore inherited MERRA-2's block rain
errors. Held-out 2010-2014 / in-sample 2005-2009: MERRA-2 is 30 % / 39 % drier
than CHIRPS, and a learned factor squeezed through a 1x1 conv on pooled
features could not close it (v2: -17 / -25 %; v3 with a block-budget loss:
-12 / -20 %, and the loss it could not satisfy degraded temperature).

The standard remedy is to correct the driver at the scale it is trusted,
BEFORE the spatial downscaling - the "BC" of BCSD (Wood et al. 2004,
Climatic Change 62:189-216, doi:10.1023/B:CLIM.0000013685.99609.9e), and for
projections its trend-preserving form, quantile delta mapping (Cannon et
al. 2015, J. Climate 28:6938-6959, doi:10.1175/JCLI-D-14-00754.1). Here:

  ratio  R(block, month) = sum obs / sum driver over the training years;
         corrects the mean only.
  qm     empirical quantile mapping of the daily block-mean rain, per block
         and calendar month (+/- `window` months pooled), with wet-day
         frequency adaptation: driver values at or below the driver quantile
         matching the observed dry fraction are set to 0, the wet part is
         mapped quantile to quantile, and values beyond the fitted range are
         scaled by the top-quantile ratio. Corrects mean, wet-day frequency
         and intensity distribution; leaves the TIMING (daily correlation)
         unchanged, since the map is monotone.

Both act on 1-deg land-block means only. The 0.1-deg driver field is then
multiplied by corrected/raw of its own block, so the within-block shape of
the bilinear field is untouched and nothing of the observed sub-grid
climatology is copied in.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

DRY_MM = 0.1       # block-mean day counted dry below this (mm/day)
NQ = 100           # quantile levels for the wet-day map


# --------------------------------------------------------------------------
def block_means(x: np.ndarray, land: np.ndarray, f: int, min_cells: int = 5
                ) -> np.ndarray:
    """(T, H, W) -> (T, H//f, W//f) land-masked block means; NaN where a block
    has fewer than `min_cells` valid land cells that day."""
    T, H, W = x.shape
    H, W = (H // f) * f, (W // f) * f
    x = x[:, :H, :W]
    m = land[:H, :W][None] & np.isfinite(x)
    s = np.where(m, x, 0.0).reshape(T, H // f, f, W // f, f).sum((2, 4), dtype=np.float64)
    n = m.reshape(T, H // f, f, W // f, f).sum((2, 4))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n >= min_cells, s / np.maximum(n, 1), np.nan)


def _months_in_window(m: int, window: int):
    return [((m + k) % 12) for k in range(-window, window + 1)]


# --------------------------------------------------------------------------
def fit_ratio(O: np.ndarray, M: np.ndarray, month: np.ndarray,
              clip: Tuple[float, float] = (0.2, 5.0)) -> Dict[str, np.ndarray]:
    """O, M (T, nb...) block series over the training days; month (T,) 0..11."""
    sh = O.shape[1:]
    R = np.ones((12,) + sh)
    for mm in range(12):
        s = month == mm
        ok = np.isfinite(O[s]) & np.isfinite(M[s])
        so = np.where(ok, O[s], 0).sum(0); sm = np.where(ok, M[s], 0).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            R[mm] = np.where(sm > 0, so / sm, 1.0)
    return {"method": np.array("ratio"), "R": np.clip(R, *clip)}


def fit_qm(O: np.ndarray, M: np.ndarray, month: np.ndarray, window: int = 1,
           nq: int = NQ, dry: float = DRY_MM) -> Dict[str, np.ndarray]:
    """Per block and calendar month (pooled over +/- window months)."""
    T = O.shape[0]
    Of, Mf = O.reshape(T, -1), M.reshape(T, -1)
    nb = Of.shape[1]
    lv = (np.arange(nq) + 0.5) / nq
    qo = np.full((12, nb, nq), np.nan); qm = np.full((12, nb, nq), np.nan)
    thr = np.full((12, nb), np.inf); top = np.ones((12, nb))
    for mm in range(12):
        s = np.isin(month, _months_in_window(mm, window))
        for b in range(nb):
            o, m = Of[s, b], Mf[s, b]
            ok = np.isfinite(o) & np.isfinite(m)
            o, m = o[ok], m[ok]
            if len(o) < 60:
                continue
            p_dry = float(np.mean(o < dry))
            # driver threshold that reproduces the observed dry fraction
            t = float(np.quantile(m, p_dry)) if p_dry > 0 else -np.inf
            ow, mw = o[o >= dry], m[m > t]
            if len(ow) < 20 or len(mw) < 20:
                continue
            thr[mm, b] = t
            qo[mm, b] = np.quantile(ow, lv)
            qm[mm, b] = np.quantile(mw, lv)
            top[mm, b] = qo[mm, b, -1] / max(qm[mm, b, -1], 1e-6)
    sh = O.shape[1:]
    return {"method": np.array("qm"), "qo": qo.reshape((12,) + sh + (nq,)),
            "qm": qm.reshape((12,) + sh + (nq,)), "thr": thr.reshape((12,) + sh),
            "top": top.reshape((12,) + sh), "window": np.array(window)}


def apply(params: Dict[str, np.ndarray], M: np.ndarray, month: np.ndarray) -> np.ndarray:
    """Corrected block series, same shape as M (T, nb...)."""
    meth = str(params["method"])
    if meth == "ratio":
        return M * params["R"][month]
    T = M.shape[0]
    sh = M.shape[1:]
    Mf = M.reshape(T, -1)
    qo = params["qo"].reshape(12, -1, params["qo"].shape[-1])
    qm = params["qm"].reshape(12, -1, params["qm"].shape[-1])
    thr = params["thr"].reshape(12, -1); top = params["top"].reshape(12, -1)
    out = Mf.copy()
    for mm in np.unique(month):
        s = month == mm
        for b in range(Mf.shape[1]):
            if not np.isfinite(qo[mm, b, 0]):
                continue                                  # unfitted: leave raw
            x = Mf[s, b]
            y = np.interp(x, qm[mm, b], qo[mm, b])        # clamps at both ends
            hi = x > qm[mm, b, -1]
            y = np.where(hi, x * top[mm, b], y)           # beyond range: top ratio
            lo = x < qm[mm, b, 0]                         # between thr and first quantile
            y = np.where(lo, x * qo[mm, b, 0] / max(qm[mm, b, 0], 1e-6), y)
            y = np.where(x <= thr[mm, b], 0.0, y)         # dry-day adaptation
            out[s, b] = np.where(np.isfinite(x), y, np.nan)
    return out.reshape((T,) + sh)


def block_factor(raw: np.ndarray, corrected: np.ndarray, max_factor: float = 20.0
                 ) -> np.ndarray:
    """corrected / raw per block-day; 1 where the raw block is ~0 or NaN
    (a zero block cannot be scaled - QM leaves it at 0 anyway)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where((raw > 1e-4) & np.isfinite(corrected), corrected / raw, 1.0)
    return np.clip(np.nan_to_num(f, nan=1.0), 0.0, max_factor)


def expand(fb: np.ndarray, f: int, H: int, W: int) -> np.ndarray:
    """(T, nby, nbx) -> (T, H, W): each block's factor over its cells; the
    partial rows/columns beyond the last whole block take the nearest block."""
    e = np.repeat(np.repeat(fb, f, 1), f, 2)
    pad = ((0, 0), (0, H - e.shape[1]), (0, W - e.shape[2]))
    return np.pad(e, pad, mode="edge")
