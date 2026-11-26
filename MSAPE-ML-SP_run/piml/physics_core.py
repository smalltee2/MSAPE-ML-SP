"""
The physics core: WRF equations as the forward model, the network as the
estimator of their free parameters.

    coarse GCM state + terrain  --WRF operators-->  fine fields
                 ^
                 |  bounded physical parameters
              network

What the network is allowed to decide, and the physical range it is held to:

    s        in [0, 1]      effective lapse rate Gamma = Gamma_m + s (Gamma_d - Gamma_m)
                            between the saturated-adiabatic (WRF constants, from
                            T and p) and the dry-adiabatic (g/cp) limits
    eps      in [0, 1]      precipitation efficiency: fraction of the potential
                            orographic condensation that reaches the ground
    m        in [m_lo, m_hi] windward/lee modulation of the large-scale rain
    f_up,f_dn in [f_lo,f_hi] scaling of the GCM's diurnal half-ranges
    b_T      in +/- bT_max  BLOCK-scale temperature bias correction (K)
    b_P      in +/- ln(bP)  BLOCK-scale precipitation bias correction (log ratio)
    eps_k    in [0, 1]      Kuo convective efficiency: fraction of the moisture
                            converged into the column that rains out (use_kuo)
    p_wet    in (0, 1)      wet-day probability  } Bernoulli-gamma rain distribution
    alpha    in [0.3, 5]    gamma shape          } around the physics mean (bgamma mode)

What is computed, not learned:

    p_sfc     hypsometric pressure on the fine terrain          (real.exe)
    T_f       T_c' - Gamma * dz                                  (real.exe)
    q_f, RH   saturation adjustment of the conserved vapour     (microphysics)
    C_w, S    Smith-Barstad orographic condensation from u.grad(h)
    T_max/min ordering by construction (non-negative half-ranges)
    block conservation of the corrected coarse means             (exact, a layer)

The block-scale corrections are the ONLY non-physical component and they are
block-smooth by construction (pooled to the coarse grid before being applied),
so they cannot carry sub-grid structure. Everything at the sub-grid scale
comes through the physics. That separation is what lets the paper report
"what the physics did" and "what was corrected" as two numbers.

Place and season (v7, `place_season`): the v5 corrections b_T, b_P, eps_k were
computed by the network from the day's state, so a warmer GCM climate received
a larger correction and part of its warming was removed (-16..-23 %). In v7 they
are learned TABLES indexed by 1-degree block and calendar month - no input from
the state at all - and three sub-grid maps are learned per cell and month:

    c_T      in +/- cT_max    temperature offset, zero block mean over land
    g_up,g_dn in +/- ln 2     log factors on the diurnal half-ranges
    g_m      in +/- ln 3      log factor on the rain redistribution m (m is
                              renormalised to unit block mean afterwards)

The maps cannot move a block mean (zero / unit block mean), so the block-scale
GCM signal reaches the output untouched; the network keeps only the physical
parameters (s, eps, m, f_up, f_dn, r_T, p_wet, alpha). Post-hoc test of such
maps on v5 output: 5_evaluate/diag_static_maps.py.

v7c (Oct 20, option C; flags in the place_season dict, absent = v7 behaviour):
    anom_channels  the block corrections gain a WEATHER term computed only from the driver's daily block
                   anomalies (3_inputs/build_block_anomalies.py: departures from its own 31-day running mean):
                   b_T += dT_max tanh(.), b_P += ln 2 tanh(.), eps_k logit += (.). A shift of the climate level
                   leaves the anomalies, hence the correction, unchanged: it cannot absorb a warming signal, but
                   it can remove part of the driver's day-to-day block error (v7 passed it through, slope 1.00).
    hr_unit_mean   the half-range maps exp(g_up), exp(g_dn) are renormalised to unit block mean over land, like
                   m0, so they redistribute the diurnal range inside a block and cannot shift block tasmax/tasmin
                   (v7 tasmin block-climatology error 0.73 K2 vs 0.21 in v5, in-sample).
    pwet_table     a cell x month offset on the wet-day probability logit (v7 under-predicted wet days).

v7d (Oct 23, option B): smooth_blocks - smooth block reconstruction built in at training (see PhysicsCore.__init__):
    the 1-degree block means are kept approximately (not exactly), and the output carries no block steps.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from . import wrf_physics as W

TARGETS = ("tas", "tasmax", "tasmin", "pr")

# physical inputs the core needs, in physical units, fine grid, (B,H,W,1)
PHYSICAL_INPUTS = ("tas", "tasmax", "tasmin", "pr", "huss", "psl",
                   "w_oro", "elev", "elev_anom", "land")


def _bounded(z: tf.Tensor, lo: float, hi: float) -> tf.Tensor:
    return lo + (hi - lo) * tf.sigmoid(z)


def _block_mean(x: tf.Tensor, m: tf.Tensor, f: int) -> tf.Tensor:
    """Masked block mean, broadcast back to the fine grid. (B,H,W,1)."""
    num = tf.nn.avg_pool2d(x * m, f, f, "VALID")
    den = tf.nn.avg_pool2d(m, f, f, "VALID")
    bm = tf.math.divide_no_nan(num, den)
    return tf.repeat(tf.repeat(bm, f, axis=1), f, axis=2)


def _gauss_kernel(sigma: float, radius: int):
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2); k = k / k.sum()
    return tf.constant(k, tf.float32)


def _blur(x: tf.Tensor, sigma: float) -> tf.Tensor:
    """Separable Gaussian blur, 'SAME' with edge replication (positive weights: a positive field stays positive)."""
    r = int(math.ceil(3 * sigma)); k = _gauss_kernel(sigma, r)
    x = tf.pad(x, [[0, 0], [r, r], [r, r], [0, 0]], mode="SYMMETRIC")
    c = tf.shape(x)[-1]
    kh = tf.tile(tf.reshape(k, [1, 2 * r + 1, 1, 1]), [1, 1, c, 1])
    kv = tf.tile(tf.reshape(k, [2 * r + 1, 1, 1, 1]), [1, 1, c, 1])
    x = tf.nn.depthwise_conv2d(x, kh, [1, 1, 1, 1], "VALID")
    return tf.nn.depthwise_conv2d(x, kv, [1, 1, 1, 1], "VALID")


def _smooth_block_mean(x: tf.Tensor, m: tf.Tensor, f: int, sigma: float = 0.0) -> tf.Tensor:
    """Masked block means interpolated BILINEARLY between block centres (Oct 22, option 2: inference-time smooth
    block reconstruction against the 1-degree block edges). Land-weighted: resize(sum)/resize(count), so blocks
    without land drop out instead of pulling neighbours to zero; constant beyond the outer centres. Where no land
    block is near (count ~ 0) the plain block mean is kept. Block means are then preserved approximately, not exactly."""
    num = tf.nn.avg_pool2d(x * m, f, f, "VALID")
    den = tf.nn.avg_pool2d(m, f, f, "VALID")
    size = tf.shape(x)[1:3]
    un = tf.image.resize(num, size, method="bilinear")
    ud = tf.image.resize(den, size, method="bilinear")
    if sigma > 0:            # v7e (Oct 23): Gaussian blur removes the bilinear kinks at the block centres
        un = _blur(un, sigma); ud = _blur(ud, sigma)
    sm = tf.math.divide_no_nan(un, ud)
    return tf.where(ud > 1e-6, sm, _block_mean(x, m, f))


class PhysicsCore(layers.Layer):
    """Trunk features + physical inputs -> physically computed fields."""

    def __init__(self, coarse_factor: int = 10,
                 m_range: Tuple[float, float] = (0.2, 3.0),
                 f_range: Tuple[float, float] = (0.3, 3.0),
                 bT_max: float = 5.0, bP_max_ratio: float = 3.0,
                 rh_crit: float = 0.7, residual_max_K: float = 0.0,
                 pr_likelihood: str = "log_mse",
                 alpha_range: Tuple[float, float] = (0.3, 5.0),
                 use_kuo: bool = False, place_season: Optional[dict] = None,
                 cT_max: float = 5.0, **kw):
        super().__init__(**kw)
        self.f = int(coarse_factor)
        # v7 tables (see module docstring). Created only when used, so v5 runs
        # load unchanged. place_season = batching.place_grid(...) of the run.
        self.ps = dict(place_season) if place_season else None
        # Smooth block reconstruction (_smooth_block_mean): every block mean the core uses - the conservation layer,
        # the m / half-range / c_T normalisations, the reference elevation (dz = z - smooth(z)) - and the block-constant
        # terms b_T, b_P, P_kuo are interpolated bilinearly between block centres. Oct 22 (option 2): switched on at
        # inference only, on runs trained with steps -> skill lost. Oct 23 (option B, Tum): TRAINED with it
        # (place_season["smooth_blocks"] = True, v7d), so block means are conserved approximately and the output has
        # no 1-degree steps. evaluate/apply --smooth-blocks still overrides to True.
        self.smooth_blocks = bool(self.ps and self.ps.get("smooth_blocks", False))
        self.smooth_sigma = float(self.ps.get("smooth_sigma", 0.0)) if self.ps else 0.0   # v7e: cells; 0 = bilinear only
        # v7g (Oct 23): the cell x month maps are used through a Gaussian blur of the whole table field (map_sigma
        # cells), so marks of the fixed 60-cell training patches cannot settle into them; 0 = off
        self.map_sigma = float(self.ps.get("map_sigma", 0.0)) if self.ps else 0.0
        # Oct 30 (Tum, option 1): inference-only blur for the RAIN tables (ps_cell column 3 = m, ps_dist, ps_pwet);
        # None = same as map_sigma. The trained sigma 1 leaves 1-deg east-west edges in m (diag_trace_stripes.py);
        # sigma 2 on every table removes them but blurs the temperature maps c_T, g_up, g_dn (compare_mapsigma.py)
        self.map_sigma_pr = None
        # v7h (Oct 25 audit): lapse from the driver's own surface height z_drv (phys["z_drv"]), not from the DEM's
        # block land mean; the block mean of the lapse term then moves the conserved block mean too (datum gap)
        self.datum = bool(self.ps and self.ps.get("driver_datum", False))
        # v7i (Oct 26): v7h used the trunk's lapse gamma (via s) for the datum term, so a warmer state changed BLOCK
        # means: +4 K test 3.71-3.80 K through. datum_gamma (K/m) makes the height correction pure geometry at a fixed
        # lapse (WRF real.exe extrapolates with 6.5e-3); the trunk's gamma then acts only on the sub-grid anomaly
        self.datum_gamma = float(self.ps.get("datum_gamma", 0.0)) if self.ps else 0.0
        # v7h: p_wet, alpha from the deterministic rain + cell x month table (piml/raindist.py), not from the trunk
        self.pwet_mode = (self.ps or {}).get("pwet_mode", "trunk")
        if self.pwet_mode not in ("trunk", "det_pr"):
            raise ValueError(f"pwet_mode {self.pwet_mode!r}")
        self.cT_max = float(cT_max)
        # Nov 22 (TASK_attribution A1): application-only ablation of the learned sub-grid terms, set from outside
        # (apply_piml.py / evaluate_piml.py --ablate). Subset of {"cT", "rT", "g", "m0"}; empty = the trained model.
        self.ablate = frozenset()
        self.m_range, self.f_range = m_range, f_range
        self.bT_max = float(bT_max)
        self.lnbP = math.log(float(bP_max_ratio))
        self.rh_crit = float(rh_crit)
        self.r_max = float(residual_max_K)
        # sub-grid parameter fields: s, eps, m, f_up, f_dn, (r_T)
        self.param = layers.Conv2D(6, 1, padding="same", name="params",
                                   bias_initializer=keras.initializers.Constant(
                                       [0.0, -1.0, 0.0, 0.0, 0.0, 0.0]))
        # block-scale corrections: pooled to the coarse grid first (v5), or
        # block x month tables (v7: b_T, b_P, eps_k logit; eps_k starts at 0.5
        # as in v5)
        if self.ps:
            self.nb, self.nc = int(self.ps["n_blocks"]), int(self.ps["n_cells"])
            self.ps_block = self.add_weight(name="ps_block", shape=(12 * self.nb, 3),
                                            initializer="zeros")
            self.ps_cell = self.add_weight(name="ps_cell", shape=(12 * self.nc, 4),
                                           initializer="zeros")
            self.anom = tuple(self.ps.get("anom_channels") or ())
            self.hr_unit = bool(self.ps.get("hr_unit_mean", False))
            self.pwet_tab = bool(self.ps.get("pwet_table", False))
            self.dT_max = float(self.ps.get("dT_max", 2.0))
            if self.anom:
                # small block-scale net on the pooled anomalies (3x3 = neighbouring blocks); last layer zero, so
                # training starts from the v7 table-only corrections
                self.anom_a = layers.Conv2D(16, 3, padding="same", activation="swish", name="anom_a")
                self.anom_b = layers.Conv2D(3, 3, padding="same", name="anom_b", kernel_initializer="zeros")
            if self.pwet_tab:
                self.ps_pwet = self.add_weight(name="ps_pwet", shape=(12 * self.nc, 1), initializer="zeros")
        else:
            self.bias = layers.Conv2D(2, 1, padding="same", name="block_bias",
                                      kernel_initializer="zeros")
        # Rain DISTRIBUTION around the physics mean (Bernoulli-gamma): wet-day
        # probability and gamma shape. Created only in that mode so runs
        # trained with the log1p-MSE loss load unchanged. Initial shape 0.8,
        # typical of tropical daily rain.
        if pr_likelihood not in ("log_mse", "bgamma"):
            raise ValueError(f"pr_likelihood {pr_likelihood!r}")
        self.pr_likelihood = pr_likelihood
        self.alpha_range = tuple(alpha_range)
        # Kuo convective source (piml/convective.py): block rain gains
        # eps_k * S_kuo, rain the driver's own convection did not produce.
        # Block-scale, like S itself; starts at 0.5 (diag_convergence: fitted
        # 0.51 all-year, 0.73 JJAS, 0.24 DJF). Created only when used, so
        # runs without it load unchanged.
        self.use_kuo = bool(use_kuo)
        if self.use_kuo and not self.ps:
            self.kuo = layers.Conv2D(1, 1, padding="same", name="kuo_eff",
                                     kernel_initializer="zeros")
        if pr_likelihood == "bgamma" and self.pwet_mode == "det_pr":
            from .raindist import DetPrDist
            if not self.ps:
                raise ValueError("pwet_mode det_pr needs the place-and-season tables")
            self.ps_dist = self.add_weight(name="ps_dist", shape=(12 * self.nc, 2), initializer="zeros")
            self.det_dist = DetPrDist(alpha_range=alpha_range, mu_max=float(self.ps.get("mu_wet_max", 150.0)),
                                      name="det_dist")
        elif pr_likelihood == "bgamma":
            a0 = (0.8 - alpha_range[0]) / (alpha_range[1] - alpha_range[0])
            self.dist = layers.Conv2D(2, 1, padding="same", name="pr_dist",
                                      bias_initializer=keras.initializers.Constant(
                                          [0.0, math.log(a0 / (1 - a0))]))

    def _smooth_table(self, table, sigma=None):
        """(12*nc, C) cell x month table -> the same table blurred over the (hb, wb) grid (sigma cells, default map_sigma)."""
        sigma = self.map_sigma if sigma is None else sigma
        if not sigma:
            return table
        hb, wb = self.ps["grid"]
        c = table.shape[-1]
        t = tf.reshape(table, [12, hb, wb, c])
        return tf.reshape(_blur(t, sigma), [12 * hb * wb, c])

    def _smooth_cell_table(self, table):
        """ps_cell: temperature columns 0-2 at map_sigma, the m column 3 at map_sigma_pr (when set)."""
        if self.map_sigma_pr is None or self.map_sigma_pr == self.map_sigma:
            return self._smooth_table(table)
        return tf.concat([self._smooth_table(table[:, :3]), self._smooth_table(table[:, 3:], self.map_sigma_pr)], -1)

    def _lookup(self, table, idx, n, phys):
        """Rows month*n + idx of a (12n, C) table -> (B,H,W,C)."""
        for k in ("month", "cell_id", "block_id"):
            if k not in phys:
                raise KeyError(f"place_season run but the batch has no {k} channel "
                               "(PatchDataset(place_season=True) / Arm.predict(months=...))")
        k = (tf.cast(tf.round(phys["month"][..., 0]), tf.int32) * n
             + tf.cast(tf.round(idx[..., 0]), tf.int32))
        return tf.gather(table, tf.clip_by_value(k, 0, 12 * n - 1))

    def _bm(self, x, land):
        return (_smooth_block_mean(x, land, self.f, self.smooth_sigma) if self.smooth_blocks
                else _block_mean(x, land, self.f))

    def call(self, feat: tf.Tensor, phys: Dict[str, tf.Tensor]):
        f = self.f
        land = phys["land"]
        z, dz = phys["elev"], phys["elev_anom"]

        # ---------------- block-scale corrections (the learned bias) ------
        if self.ps:
            # place and season only: a table row per block and month
            bt = self._lookup(self.ps_block, phys["block_id"], self.nb, phys)
            ct = self._lookup(self._smooth_cell_table(self.ps_cell), phys["cell_id"], self.nc, phys)
            b = bt[..., 0:2]
            if self.anom:
                miss = [k for k in self.anom if k not in phys]
                if miss:
                    raise KeyError(f"v7c run but the batch has no {miss} (anomaly_file / build_block_anomalies.py)")
                x = tf.nn.avg_pool2d(tf.concat([phys[k] for k in self.anom], -1), f, f, "VALID")
                dz_a = self.anom_b(self.anom_a(x))
                dz_a = tf.repeat(tf.repeat(dz_a, f, axis=1), f, axis=2)
            else:
                dz_a = None
        else:
            pooled = tf.nn.avg_pool2d(feat, f, f, "VALID")
            b = self.bias(pooled)
            b = tf.repeat(tf.repeat(b, f, axis=1), f, axis=2)
        b_T = self.bT_max * tf.tanh(b[..., 0:1])
        b_P = self.lnbP * tf.tanh(b[..., 1:2])
        if self.ps and dz_a is not None:
            b_T = b_T + self.dT_max * tf.tanh(dz_a[..., 0:1])
            b_P = b_P + math.log(2.0) * tf.tanh(dz_a[..., 1:2])
        # FROZEN block corrections (application only, 6_apply/apply_piml.py
        # --frozen): the learned b_T, b_P (and eps_k below) depend on the
        # day's state, so a warmer GCM climate receives a larger correction
        # and part of its warming is removed (projections, Oct 8: -15..-23 %).
        # Holding them at their training climatology (block x calendar month,
        # apply_piml.py --blockcorr-clim) keeps the correction a function of place
        # and season only; everything sub-grid stays state-dependent. Keys
        # absent -> the trained behaviour, unchanged.
        if "bT_fix" in phys:
            b_T = phys["bT_fix"]
            b_P = phys["bP_fix"]
        if self.smooth_blocks:                     # block-constant corrections -> smooth between block centres
            b_T = self._bm(b_T, land)
            b_P = self._bm(b_P, land)
            dz = z - self._bm(z, land)             # elevation anomaly from a smooth reference surface
        T_c = phys["tas"] + b_T
        Tmax_c = phys["tasmax"] + b_T
        Tmin_c = phys["tasmin"] + b_T
        P_c = phys["pr"] * tf.exp(b_P)
        if self.use_kuo:
            if "S_kuo" not in phys:
                raise KeyError("use_kuo=True but the batch has no S_kuo channel "
                               "(build it with 3_inputs/build_convective.py)")
            if self.ps:
                eps_k = tf.sigmoid(bt[..., 2:3] + (dz_a[..., 2:3] if dz_a is not None else 0.0))
            else:
                ek = tf.sigmoid(self.kuo(pooled))
                eps_k = tf.repeat(tf.repeat(ek, f, axis=1), f, axis=2)
            if "ek_fix" in phys:
                eps_k = phys["ek_fix"]
            P_kuo = eps_k * tf.nn.relu(phys["S_kuo"])
            if self.smooth_blocks:
                P_kuo = self._bm(P_kuo, land)
            P_c = P_c + P_kuo
        else:
            eps_k = tf.zeros_like(P_c); P_kuo = tf.zeros_like(P_c)

        # ---------------- sub-grid parameters -----------------------------
        pz = self.param(feat)
        s = tf.sigmoid(pz[..., 0:1])
        eps = tf.sigmoid(pz[..., 1:2])
        m = _bounded(pz[..., 2:3], *self.m_range)
        f_up = _bounded(pz[..., 3:4], *self.f_range)
        f_dn = _bounded(pz[..., 4:5], *self.f_range)
        r_T = self.r_max * tf.tanh(pz[..., 5:6])
        if "rT" in self.ablate:                     # A1 V2: trunk temperature residual off
            r_T = tf.zeros_like(r_T)
        if "rT_fix" in phys:                        # A2: r_T taken from another (e.g. unwarmed) input
            r_T = phys["rT_fix"]
        if self.ps:
            # sub-grid place-and-season maps (zero / unit block mean)
            c_T = self.cT_max * tf.tanh(ct[..., 0:1])
            c_T = tf.where(land > 0, c_T - self._bm(c_T, land), tf.zeros_like(c_T))
            g_up = tf.exp(math.log(2.0) * tf.tanh(ct[..., 1:2]))
            g_dn = tf.exp(math.log(2.0) * tf.tanh(ct[..., 2:3]))
            if self.hr_unit:
                g_up = tf.where(land > 0, tf.math.divide_no_nan(g_up, self._bm(g_up, land)), tf.ones_like(g_up))
                g_dn = tf.where(land > 0, tf.math.divide_no_nan(g_dn, self._bm(g_dn, land)), tf.ones_like(g_dn))
            if "cT" in self.ablate:                 # A1 V1: cell x month temperature map off
                c_T = tf.zeros_like(c_T)
            if "g" in self.ablate:                  # A1 V3: cell x month half-range factors = 1
                g_up = tf.ones_like(g_up); g_dn = tf.ones_like(g_dn)
            f_up = f_up * g_up
            f_dn = f_dn * g_dn
            m0 = tf.exp(math.log(3.0) * tf.tanh(ct[..., 3:4]))
            if "m0" in self.ablate:                 # A1 V4: cell x month rain redistribution factor = 1
                m0 = tf.ones_like(m0)
            m = m * m0
        else:
            c_T = tf.zeros_like(r_T); m0 = tf.ones_like(r_T)

        # ---------------- WRF operators -----------------------------------
        # pressure at the block's (land) mean elevation, then on the terrain
        z_c = self._bm(z, land)
        p_c = W.psfc_from_psl(phys["psl"], z_c, T_c)
        gamma_m = W.moist_adiabatic_lapse(T_c, p_c)
        gamma = gamma_m + s * (W.C.gamma_dry - gamma_m)
        if self.datum:
            if "z_drv" not in phys:
                raise KeyError("driver_datum run but the batch has no z_drv channel (3_inputs/build_driver_orog.py)")
            if self.datum_gamma:                                     # v7i: geometry at a fixed lapse, state-free
                T_ref = W.lapse_adjust(T_c, z - phys["z_drv"], self.datum_gamma)
                T_f = T_ref - (gamma - self.datum_gamma) * dz + r_T + c_T   # trunk lapse: sub-grid anomaly only
            else:                                                    # v7h
                T_ref = W.lapse_adjust(T_c, z - phys["z_drv"], gamma)   # driver lapsed from ITS height to the cell
                T_f = T_ref + r_T + c_T
        else:
            T_ref = T_c
            T_f = W.lapse_adjust(T_c, dz, gamma) + r_T + c_T
        p_f = W.psfc_from_psl(phys["psl"], z, T_f)

        q_f, _cond = W.saturation_adjust(phys["huss"], T_f, p_f)
        rh_f = W.relative_humidity(q_f, T_f, p_f)
        C_w = W.uplift_sensitivity(T_f, p_f, q_f, gamma)
        S = W.orographic_source(phys["w_oro"], C_w, rh_f, self.rh_crit)
        # m is a pure REDISTRIBUTION of the large-scale rain inside the
        # block (unit block mean over land). Without this, the conservation
        # layer below makes (m, eps) identifiable only in ratio - scaling
        # both by a block constant leaves the output unchanged - and the
        # reported efficiency would be arbitrary. Found by the identifiability
        # test: eps came back 0.66 for a truth of 0.50 until m was pinned.
        m = tf.math.divide_no_nan(m, self._bm(m, land))
        m = tf.where(land > 0, m, tf.ones_like(m))
        P_raw = P_c * m + eps * S

        if "fup_fix" in phys:                       # A2: half-range factors taken from another (e.g. unwarmed) input
            f_up = phys["fup_fix"]
            f_dn = phys["fdn_fix"]
        # diurnal half-ranges from the GCM's own, scaled; ordering by construction
        half_up = tf.nn.relu(Tmax_c - T_c) * f_up
        half_dn = tf.nn.relu(T_c - Tmin_c) * f_dn

        # ---------------- conservation as a LAYER --------------------------
        # block means of the outputs equal the corrected coarse means exactly
        # (over land): additive for temperature, multiplicative for rain.
        T_out = T_f - self._bm(T_f, land) + self._bm(T_ref, land)
        Pb = self._bm(P_raw, land)
        P_out = P_raw * tf.math.divide_no_nan(self._bm(P_c, land), Pb)
        P_out = tf.where(Pb > 1e-6, P_out, P_c)

        fields = {"tas": T_out,
                  "tasmax": T_out + half_up,
                  "tasmin": T_out - half_dn,
                  "pr": P_out}
        if self.pr_likelihood == "bgamma" and self.pwet_mode == "det_pr":
            tab = self._lookup(self._smooth_table(self.ps_dist, self.map_sigma_pr), phys["cell_id"], self.nc, phys)
            p_wet, alpha = self.det_dist(P_out, tab)
        elif self.pr_likelihood == "bgamma":
            dz_ = self.dist(feat)
            zw = dz_[..., 0:1]
            if self.ps and self.pwet_tab:
                zw = zw + self._lookup(self._smooth_table(self.ps_pwet, self.map_sigma_pr), phys["cell_id"], self.nc, phys)
            p_wet = tf.sigmoid(zw)
            alpha = _bounded(dz_[..., 1:2], *self.alpha_range)
        else:
            p_wet = tf.zeros_like(P_out); alpha = tf.zeros_like(P_out)

        params = {"s": s, "gamma": gamma, "p_wet": p_wet, "alpha": alpha, "gamma_m": gamma_m, "eps": eps,
                  "m": m, "f_up": f_up, "f_dn": f_dn, "b_T": b_T, "b_P": b_P,
                  "S_pot": S, "rh": rh_f, "C_w": C_w, "r_T": r_T,
                  "eps_kuo": eps_k, "P_kuo": P_kuo, "c_T": c_T, "m0": m0}
        if self.datum and self.datum_gamma:     # Nov 22 (A1 decomposition): the additive terms of Eq. 12, diagnostics only
            params["T_datum"] = T_ref
            params["T_lapse"] = -(gamma - self.datum_gamma) * dz
            params["T_f"] = T_f
        return fields, params


def build_trunk(n_channels: int, width: int = 64,
                dilations=(1, 2, 4, 1), name: str = "trunk") -> keras.Model:
    """Dilated residual trunk, resolution preserved (RF 35 cells, measured)."""
    inp = keras.Input(shape=(None, None, n_channels), name="fields")
    x = layers.Conv2D(width, 3, padding="same", activation="swish")(inp)
    for i, d in enumerate(dilations):
        y = layers.Conv2D(width, 3, padding="same", dilation_rate=d,
                          activation="swish", name=f"dil{i}_{d}a")(x)
        y = layers.Conv2D(width, 3, padding="same", dilation_rate=d,
                          name=f"dil{i}_{d}b")(y)
        x = layers.Activation("swish")(layers.Add()([x, y]))
    return keras.Model(inp, x, name=name)


class PhysicsDownscaler(keras.Model):
    """Trunk -> PhysicsCore, with the physics-parameter priors in train_step."""

    def __init__(self, n_channels: int, coarse_factor: int = 10,
                 scale: Optional[Dict[str, float]] = None, width: int = 64,
                 w_lapse_prior: float = 0.01, w_bias_l2: float = 0.01,
                 residual_max_K: float = 0.0,
                 m_range: Tuple[float, float] = (0.2, 3.0),
                 pr_likelihood: str = "log_mse", w_pr_nll: float = 1.0,
                 w_pr_mass: float = 0.0, pr_mass_scale: float = 10.0,
                 w_pr_budget: float = 0.0, use_kuo: bool = False,
                 place_season: Optional[dict] = None, w_pr_tail: float = 0.0,
                 pr_tail_q: Optional[np.ndarray] = None, pr_tail_stopgrad: bool = False, **kw):
        super().__init__(**kw)
        self.trunk = build_trunk(n_channels, width=width)
        # A4t (Nov 6, rain-tail task): batch-level calibration of the heavy-rain exceedance in the TRAINING loss,
        # (log sum_model p Q(alpha, q / theta) - log sum_obs 1[obs > q])^2 with q = CHIRPS 1981-2009 wet-day q99 per
        # cell x month (3_inputs/build_pr_tail_q99.py). theta depends on P_out, so the gradient reaches the core rain.
        # A constant, not a weight: inference and saved weights are unchanged; 0 = v7i.
        self.w_pr_tail = float(w_pr_tail) if pr_likelihood == "bgamma" else 0.0
        self.pr_tail_stopgrad = bool(pr_tail_stopgrad)   # Nov 7 a4u: tail term reshapes p/alpha only, not the mean
        self.pr_tail_q = (tf.constant(np.asarray(pr_tail_q, "float32").reshape(-1, 1))
                          if self.w_pr_tail > 0 else None)
        if self.w_pr_tail > 0 and pr_tail_q is None:
            raise ValueError("w_pr_tail > 0 needs pr_tail_q (12 * n_cells table)")
        self.core = PhysicsCore(coarse_factor=coarse_factor,
                                residual_max_K=residual_max_K, m_range=m_range,
                                pr_likelihood=pr_likelihood, use_kuo=use_kuo,
                                place_season=place_season)
        self.pr_likelihood = pr_likelihood
        self.w_pr_nll = float(w_pr_nll)
        self.w_pr_mass = float(w_pr_mass)          # block rain budget (bgamma only)
        self.pr_mass_scale = float(pr_mass_scale)  # mm/day, training-period pr std
        self.w_pr_budget = float(w_pr_budget)      # batch rain total (bgamma only)
        self.scale = scale or {"tas": 3.0, "tasmax": 3.0, "tasmin": 3.0, "pr": 1.0}
        self.w_lapse_prior = float(w_lapse_prior)
        self.w_bias_l2 = float(w_bias_l2)
        self._m = {k: keras.metrics.Mean(name=k) for k in
                   ("total", "data", "lapse_prior", "bias_l2",
                    "gamma_mean_Kkm", "eps_mean", "bT_mean_K")
                   + (("pr_term", "p_wet_mean", "alpha_mean")
                      if pr_likelihood == "bgamma" else ())
                   + (("pr_mass",) if pr_likelihood == "bgamma" and w_pr_mass > 0 else ())
                   + (("pr_budget",) if pr_likelihood == "bgamma" and w_pr_budget > 0 else ())
                   + (("pr_tail", "pr_tail_ratio") if pr_likelihood == "bgamma" and w_pr_tail > 0 else ())
                   + (("eps_kuo_mean", "kuo_share") if use_kuo else ())}

    def call(self, inputs, training=False):
        feat = self.trunk(inputs["fields"], training=training)
        return self.core(feat, inputs["phys"])

    @property
    def metrics(self):
        return list(self._m.values())

    def compute_losses(self, fields, params, y):
        from .losses import bgamma_nll, block_mass_loss, budget_loss, data_loss
        if self.pr_likelihood == "bgamma":
            lt = data_loss({k: v for k, v in fields.items() if k != "pr"},
                           y["obs"], y["mask"], self.scale)
            lpr = bgamma_nll(fields["pr"], params["p_wet"], params["alpha"],
                             y["obs"]["pr"], y["mask"]["pr"])
            ld = lt + self.w_pr_nll * lpr
            if self.w_pr_mass > 0:
                lmass = block_mass_loss(fields["pr"], y["obs"]["pr"], y["mask"]["pr"],
                                        self.core.f, self.pr_mass_scale)
                ld = ld + self.w_pr_mass * lmass
            if self.w_pr_budget > 0:
                lbud = budget_loss(fields["pr"], y["obs"]["pr"], y["mask"]["pr"])
                ld = ld + self.w_pr_budget * lbud
            if self.w_pr_tail > 0:
                q = params["_tail_q"]
                mk = tf.cast(y["mask"]["pr"], fields["pr"].dtype) * tf.cast(q < 1e5, fields["pr"].dtype)
                pc_ = tf.clip_by_value(params["p_wet"], 1e-3, 1 - 1e-3); ac_ = tf.maximum(params["alpha"], 1e-3)
                pm_ = tf.stop_gradient(fields["pr"]) if self.pr_tail_stopgrad else fields["pr"]
                th = tf.maximum(pm_, 0.05) / (pc_ * ac_)
                em = tf.reduce_sum(pc_ * tf.math.igammac(ac_, tf.minimum(q, 1e4) / th) * mk)
                eo = tf.reduce_sum(tf.cast(y["obs"]["pr"] > q, fields["pr"].dtype) * mk)
                ltail = tf.square(tf.math.log(em + 1.0) - tf.math.log(eo + 1.0))
                ld = ld + self.w_pr_tail * ltail
                tail_ratio = (em + 1.0) / (eo + 1.0)
        else:
            ld = data_loss(fields, y["obs"], y["mask"], self.scale)
        # Weak prior: the effective lapse rate should sit near WRF's standard
        # -6.5 K/km unless the data say otherwise. Written on gamma itself,
        # normalised by gamma_std, land cells only.
        land = y["mask"]["tas"]
        g_dev = (params["gamma"] - W.C.gamma_std) / W.C.gamma_std
        lp = tf.math.divide_no_nan(tf.reduce_sum(tf.square(g_dev) * land),
                                   tf.reduce_sum(land))
        # Weak L2 on the block-scale bias corrections: the physics should do
        # the work; the correction should be as small as the data allow.
        bl2 = (tf.reduce_mean(tf.square(params["b_T"] / self.core.bT_max))
               + tf.reduce_mean(tf.square(params["b_P"] / self.core.lnbP)))
        total = ld + self.w_lapse_prior * lp + self.w_bias_l2 * bl2
        diag = {
            "total": total, "data": ld, "lapse_prior": lp, "bias_l2": bl2,
            "gamma_mean_Kkm": 1000.0 * tf.math.divide_no_nan(
                tf.reduce_sum(params["gamma"] * land), tf.reduce_sum(land)),
            "eps_mean": tf.math.divide_no_nan(
                tf.reduce_sum(params["eps"] * land), tf.reduce_sum(land)),
            "bT_mean_K": tf.math.divide_no_nan(
                tf.reduce_sum(params["b_T"] * land), tf.reduce_sum(land)),
        }
        if self.pr_likelihood == "bgamma":
            diag["pr_term"] = lpr
            if self.w_pr_mass > 0:
                diag["pr_mass"] = lmass
            if self.w_pr_budget > 0:
                diag["pr_budget"] = lbud
            if self.w_pr_tail > 0:
                diag["pr_tail"] = ltail
                diag["pr_tail_ratio"] = tail_ratio
            diag["p_wet_mean"] = tf.math.divide_no_nan(
                tf.reduce_sum(params["p_wet"] * land), tf.reduce_sum(land))
            diag["alpha_mean"] = tf.math.divide_no_nan(
                tf.reduce_sum(params["alpha"] * land), tf.reduce_sum(land))
        if self.core.use_kuo:
            diag["eps_kuo_mean"] = tf.math.divide_no_nan(
                tf.reduce_sum(params["eps_kuo"] * land), tf.reduce_sum(land))
            # fraction of the conserved block rain supplied by the Kuo term
            diag["kuo_share"] = tf.math.divide_no_nan(
                tf.reduce_sum(params["P_kuo"] * land),
                tf.reduce_sum(fields["pr"] * land))
        return total, diag

    def train_step(self, batch):
        x, y = batch
        with tf.GradientTape() as tape:
            fields, params = self(x, training=True)
            if self.w_pr_tail > 0:
                params = dict(params, _tail_q=self.core._lookup(self.pr_tail_q, x["phys"]["cell_id"], self.core.nc, x["phys"]))
            total, diag = self.compute_losses(fields, params, y)
        g = tape.gradient(total, self.trainable_variables)
        self.optimizer.apply_gradients(zip(g, self.trainable_variables))
        for k, mtr in self._m.items():
            mtr.update_state(diag[k])
        return {k: mtr.result() for k, mtr in self._m.items()}

    def test_step(self, batch):
        x, y = batch
        fields, params = self(x, training=False)
        if self.w_pr_tail > 0:
            params = dict(params, _tail_q=self.core._lookup(self.pr_tail_q, x["phys"]["cell_id"], self.core.nc, x["phys"]))
        _, diag = self.compute_losses(fields, params, y)
        for k, mtr in self._m.items():
            mtr.update_state(diag[k])
        return {k: mtr.result() for k, mtr in self._m.items()}
