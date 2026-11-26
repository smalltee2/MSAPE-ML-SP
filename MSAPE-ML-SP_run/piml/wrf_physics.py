"""
WRF parameterisations as differentiable operators.

Every constant and formula in this module is taken from the WRF 4.0 source
in this repository, and each function cites the file it comes from. These are
NOT loss terms and NOT input features: they are the forward operators through
which the network's outputs become temperature and precipitation. The network
predicts bounded physical parameters (an effective lapse rate, a precipitation
efficiency, ...); these functions turn the coarse GCM state, the terrain and
those parameters into the fine-scale fields. That is what "integrating the
parameterisation directly into the machine learning" means here - the
physics is the model, the network fits its free parameters.

Sources (WRF/ in this repo):
  share/module_model_constants.F   g, r_d, cp, r_v, XLV, EP_2, SVP1-3, SVPT0
  phys/module_sf_sfclay.F:455       E1 = SVP1*EXP(SVP2*(T-SVPT0)/(T-SVP3))
                                    (Bolton 1980 saturation vapour pressure,
                                    kPa - the form WRF's surface layer uses)
  dyn_em/module_initialize_real.F:6011  standard-atmosphere -6.5 K/km
                                    temperature extrapolation onto terrain
  dyn_em/module_initialize_real.F:7677  gamma = 6.5E-3, gammarg = gamma*Rd/g
                                    (hypsometric sea-level <-> surface pressure)
  phys/module_mp_*.F                saturation adjustment: vapour above
                                    q_sat(T,p) condenses (the microphysics
                                    step that makes orographic rain)

All functions take and return tf.Tensors in SI units (K, Pa, kg/kg, m, m/s)
and are differentiable, so gradients flow from the observed fields back
through the physics to the network's parameters.
"""
from __future__ import annotations

from dataclasses import dataclass

import tensorflow as tf


@dataclass(frozen=True)
class WRFConstants:
    """share/module_model_constants.F (WRF 4.0)."""
    g: float = 9.81            # m s-2
    r_d: float = 287.0         # J kg-1 K-1
    cp: float = 7.0 * 287.0 / 2.0   # = 1004.5, WRF's cp = 7*r_d/2
    r_v: float = 461.6
    xlv: float = 2.5e6         # J kg-1, latent heat of vaporisation
    p1000mb: float = 100000.0
    svp1: float = 0.6112       # kPa
    svp2: float = 17.67
    svp3: float = 29.65        # K
    svpt0: float = 273.15      # K
    gamma_std: float = 6.5e-3  # K m-1, module_initialize_real.F:7677

    @property
    def ep_2(self) -> float:          # R_d / R_v = 0.622
        return self.r_d / self.r_v

    @property
    def gamma_dry(self) -> float:     # g / cp = 9.76e-3 K/m
        return self.g / self.cp

    @property
    def gammarg(self) -> float:       # gamma * Rd / g, real.exe:7683
        return self.gamma_std * self.r_d / self.g


C = WRFConstants()


# ---------------------------------------------------------------------------
# moisture
# ---------------------------------------------------------------------------
def esat(T: tf.Tensor) -> tf.Tensor:
    """
    Saturation vapour pressure [Pa] over water.

    phys/module_sf_sfclay.F:455 - E1 = SVP1*EXP(SVP2*(T-SVPT0)/(T-SVP3)), in
    kPa; converted to Pa here. Bolton (1980).
    """
    return 1000.0 * C.svp1 * tf.exp(C.svp2 * (T - C.svpt0) / (T - C.svp3))


def qsat(T: tf.Tensor, p: tf.Tensor) -> tf.Tensor:
    """Saturation specific humidity [kg/kg]: q_s = eps e_s / (p - (1-eps) e_s)."""
    es = esat(T)
    return C.ep_2 * es / (p - (1.0 - C.ep_2) * es)


def relative_humidity(q: tf.Tensor, T: tf.Tensor, p: tf.Tensor) -> tf.Tensor:
    return tf.clip_by_value(q / qsat(T, p), 0.0, 1.5)


def saturation_adjust(q: tf.Tensor, T: tf.Tensor, p: tf.Tensor):
    """
    WRF microphysics saturation adjustment: vapour in excess of q_sat(T, p)
    condenses. Returns (q_after, condensate) in kg/kg. The latent-heat
    feedback on T is neglected here (it is what makes the full scheme
    iterative); at the daily-mean, 10 km scale this is a second-order term
    and is absorbed by the learned lapse-rate parameter.
    """
    qs = qsat(T, p)
    cond = tf.nn.relu(q - qs)
    return q - cond, cond


# ---------------------------------------------------------------------------
# hydrostatics and lapse rates
# ---------------------------------------------------------------------------
def psfc_from_psl(psl: tf.Tensor, z: tf.Tensor, T_sfc: tf.Tensor) -> tf.Tensor:
    """
    Surface pressure on terrain of height z from sea-level pressure.

    Standard-atmosphere hypsometric relation with gamma = 6.5 K/km, the same
    construction as dyn_em/module_initialize_real.F:7677 (gamma, gammarg):
        p_sfc = p_sl * (T_sfc / (T_sfc + gamma z)) ** (g / (R_d gamma))
    T_sfc + gamma z is the sea-level temperature implied by the surface one.
    """
    T_sl = T_sfc + C.gamma_std * z
    return psl * tf.pow(T_sfc / T_sl, 1.0 / C.gammarg)


def moist_adiabatic_lapse(T: tf.Tensor, p: tf.Tensor) -> tf.Tensor:
    """
    Saturated-adiabatic lapse rate [K/m], from WRF's constants:

        Gamma_m = g (1 + L q_s / (R_d T)) / (c_p + L^2 q_s eps / (R_d T^2))

    ~4-5 K/km in the warm, moist tropical boundary layer, rising toward the
    dry value aloft/in dry air. It is the LOWER physical bound on the lapse
    rate the network may choose: air cannot cool more slowly than a saturated
    parcel on ascent (barring inversions, handled separately for tasmin).
    """
    qs = qsat(T, p)
    num = C.g * (1.0 + C.xlv * qs / (C.r_d * T))
    den = C.cp + (C.xlv ** 2) * qs * C.ep_2 / (C.r_d * T * T)
    return num / den


def lapse_adjust(T_coarse: tf.Tensor, dz: tf.Tensor, gamma: tf.Tensor) -> tf.Tensor:
    """
    dyn_em/module_initialize_real.F:6011 - extrapolate temperature onto
    terrain with a lapse rate: T(z + dz) = T(z) - gamma * dz.
    `gamma` may be a field (the network's effective lapse rate); WRF's
    real.exe uses the constant 6.5e-3.
    """
    return T_coarse - gamma * dz


def air_density(p: tf.Tensor, T: tf.Tensor, q: tf.Tensor) -> tf.Tensor:
    """rho = p / (R_d T_v), T_v = T (1 + (1/eps - 1) q)."""
    Tv = T * (1.0 + (1.0 / C.ep_2 - 1.0) * q)
    return p / (C.r_d * Tv)


# ---------------------------------------------------------------------------
# orographic precipitation
# ---------------------------------------------------------------------------
def uplift_sensitivity(T: tf.Tensor, p: tf.Tensor, q: tf.Tensor,
                       gamma_env: tf.Tensor) -> tf.Tensor:
    """
    Condensed water per unit ascent, C_w [kg m-3], Smith & Barstad (2004):

        C_w = rho_s q_s Gamma_m / gamma_env

    the column-integrated condensation rate for a saturated column lifted at
    w, assuming vapour falls off with height on the moist scale. Each factor
    is the WRF one: rho from the ideal gas law with WRF's R_d, q_s from
    Bolton, Gamma_m from WRF constants. gamma_env is the environmental lapse
    rate - the same field the temperature adjustment uses, so the two
    physics paths cannot disagree about the atmosphere.
    """
    rho = air_density(p, T, q)
    qs = qsat(T, p)
    gm = moist_adiabatic_lapse(T, p)
    return rho * qs * gm / tf.maximum(gamma_env, 1e-3)


def orographic_source(w: tf.Tensor, C_w: tf.Tensor, rh: tf.Tensor,
                      rh_crit: float = 0.7) -> tf.Tensor:
    """
    Potential orographic precipitation [mm/day] from terrain-forced ascent.

        S = C_w * max(w, 0) * f(RH) * 86400

    w > 0 is upslope flow (piml.orographic, positive = ascent). Descent does
    not produce negative rain; the lee-side drying is a multiplicative
    modulation the network supplies, bounded so P >= 0 (piml.physics_core).
    f(RH) ramps from 0 at rh_crit to 1 at saturation: linear theory assumes a
    saturated column, and unsaturated air must first be lifted to saturation.
    The efficiency with which this potential becomes rain that reaches the
    ground is the network's parameter, in [0, 1].
    """
    f = tf.clip_by_value((rh - rh_crit) / (1.0 - rh_crit), 0.0, 1.0)
    return C_w * tf.nn.relu(w) * f * 86400.0
