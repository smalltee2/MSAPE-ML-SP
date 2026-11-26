"""
Kuo-type convective rain source from resolved moisture-flux convergence.

    MFC  = -div(q V)                         10-m wind, 2-m specific humidity
    S_k  = rho * H * max(MFC, 0) * 86400 * g(RH)          [mm/day]
    g    = clip((RH - 0.7) / 0.3, 0, 1)      same humidity gate as the
                                             orographic source (wrf_physics)

Kuo (1974, J. Atmos. Sci. 31:1232-1240,
doi:10.1175/1520-0469(1974)031<1232:FSOTPO>2.0.CO;2): convective rain is
supplied by the moisture the resolved flow converges into the column.
Moisture-flux convergence as the large-scale predictor of convection:
Banacos & Schultz (2005, Wea. Forecasting 20:351-366, doi:10.1175/WAF858.1).

Computed on the 1-deg BLOCK grid (the scale of the driving model and of the
conservation constraint; a divergence needs neighbouring blocks, so it
cannot be taken inside a training patch) and written block-constant on the
0.1-deg grid. The physics core multiplies it by a learned efficiency
eps_k in [0, 1] and adds it to the block rain it conserves.

Tested before it was built (5_evaluate/diag_convergence.py, Sep 27):
MERRA-2 vs CHIRPS held out 2010-2014, the missing rain rises monotonically
with S (1.4 -> 5.9 mm/day by decile); O ~ c*M + eps*S beats O ~ c*M by
dR2 +0.027 (JJAS +0.043), eps 0.51 (JJAS 0.73, DJF 0.24).

numpy only.
"""
from __future__ import annotations

import numpy as np

R_EARTH = 6.371e6
RD = 287.0
H_LAYER = 1000.0      # m, nominal moist inflow layer (mm/day conversion only;
RH_CRIT = 0.7         # the learned efficiency absorbs its exact value)


def rh_bolton(q, T, p):
    """RH from specific humidity, T [K], p [Pa]; Bolton (1980) e_s as in WRF
    phys/module_sf_sfclay.F (piml/wrf_physics.esat), numpy version."""
    es = 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65))
    qs = 0.622 * es / (p - 0.378 * es)
    return np.clip(q / qs, 0.0, 1.5)


def mfc(q, u, v, lat_b, dlon_deg, dlat_deg):
    """-div(qV) on a regular lat-lon block grid, arrays (T, ny, nx) -> 1/s.
    Returns (total, convergence part -q div V, advection part -V.grad q).

    dlat_deg / dlon_deg are SIGNED grid spacings (lat[1]-lat[0] etc.):
    np.gradient differentiates with respect to the index, so on a grid stored
    north-to-south d/d(index) = -d/d(north) and an unsigned spacing would
    flip the sign of d(qv)/dy - turning convergence into divergence. The
    MSAPE grids are ascending, where signed and unsigned agree; the sign is
    carried so that a descending grid cannot silently give the wrong answer."""
    dy = R_EARTH * np.deg2rad(dlat_deg)
    dx = R_EARTH * np.cos(np.deg2rad(lat_b))[None, :, None] * np.deg2rad(dlon_deg)
    dqu_dx = np.gradient(q * u, axis=2) / dx
    dqv_dy = np.gradient(q * v, axis=1) / dy
    div_v = np.gradient(u, axis=2) / dx + np.gradient(v, axis=1) / dy
    conv = -q * div_v
    tot = -(dqu_dx + dqv_dy)
    return tot, conv, tot - conv


def kuo_source(m_fc, rho, rh):
    """mm/day of potential convective rain from positive moisture convergence."""
    g = np.clip((rh - RH_CRIT) / (1.0 - RH_CRIT), 0.0, 1.0)
    return rho * H_LAYER * np.maximum(m_fc, 0.0) * 86400.0 * g


def surface_pressure(psl, z, T):
    """v7h (Oct 25 audit): psl [Pa] -> pressure at height z [m] (hypsometric, layer-mean temperature T + 0.5*6.5e-3*z).
    The Kuo source used psl for density and RH, which over 1-2 km terrain overstates RH by 10-25 %."""
    Tm = T + 0.5 * 6.5e-3 * z
    return psl * np.exp(-9.80665 * z / (RD * Tm))


def block_kuo(u, v, q, T, p, lat, lon, f, z=None):
    """0.1-deg daily fields (T, H, W) -> Kuo source (T, H, W), block-constant.
    Dynamics use every cell of a block (land and sea: convergence over the
    coast matters); partial rows/columns beyond the last whole block take the
    nearest block's value."""
    from .block_bc import block_means, expand
    H, W = u.shape[1:]
    allc = np.ones((H, W), bool)
    ub, vb, qb, Tb, pb = (block_means(x, allc, f, min_cells=1) for x in (u, v, q, T, p))
    if z is not None:                       # v7h: surface pressure at the driver's block-mean surface height
        zb = block_means(np.asarray(z, "float64")[None], allc, f, min_cells=1)[0]
        pb = surface_pressure(pb, zb[None], Tb)
    Hc = (H // f) * f
    lat_b = np.asarray(lat)[:Hc].reshape(-1, f).mean(1)
    dlat = float((lat[1] - lat[0]) * f); dlon = float((lon[1] - lon[0]) * f)   # signed
    tot, _, _ = mfc(qb, ub, vb, lat_b, dlon, dlat)
    S = kuo_source(tot, pb / (RD * Tb), rh_bolton(qb, Tb, pb))
    return expand(np.nan_to_num(S, nan=0.0).astype("float32"), f, H, W)
