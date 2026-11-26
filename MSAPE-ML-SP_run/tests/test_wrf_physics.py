"""
Closed-form checks of the WRF operators and the physics core.

Each value below is either a textbook number (standard atmosphere, Bolton
1980) or an identity the operator must satisfy exactly. If one of these
fails, the network is being trained through the wrong physics, however good
the loss curve looks.
"""
import os, sys
import numpy as np
import pytest
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
tf = pytest.importorskip("tensorflow")
from piml import wrf_physics as W                      # noqa: E402
from piml.physics_core import PhysicsCore, PhysicsDownscaler   # noqa: E402

t = lambda v: tf.constant(v, tf.float32)


def test_constants_are_wrf():
    """share/module_model_constants.F"""
    assert W.C.g == 9.81 and W.C.r_d == 287.0 and W.C.r_v == 461.6
    assert abs(W.C.cp - 1004.5) < 0.1 and W.C.xlv == 2.5e6
    assert (W.C.svp1, W.C.svp2, W.C.svp3, W.C.svpt0) == (0.6112, 17.67, 29.65, 273.15)
    assert abs(W.C.ep_2 - 0.6218) < 1e-3
    assert abs(W.C.gamma_dry * 1000 - 9.77) < 0.02          # g/cp


def test_bolton_saturation_vapour_pressure():
    """module_sf_sfclay.F:455 - 611.2 Pa at 0 C, ~3535 Pa at 300 K."""
    assert abs(float(W.esat(t(273.15))) - 611.2) < 0.1
    assert abs(float(W.esat(t(300.0))) - 3535.0) < 5.0


def test_saturation_specific_humidity():
    assert abs(float(W.qsat(t(300.0), t(1.0e5))) - 0.0223) < 3e-4


def test_moist_adiabatic_lapse_is_between_limits_and_tropical():
    gm = float(W.moist_adiabatic_lapse(t(300.0), t(1.0e5)))
    assert 3.4e-3 < gm < 4.2e-3                 # ~3.7 K/km at 27 C, 1000 hPa
    assert gm < W.C.gamma_std < W.C.gamma_dry   # moist < 6.5 < dry
    cold = float(W.moist_adiabatic_lapse(t(250.0), t(5.0e4)))
    assert cold > gm                            # tends toward dry when cold/dry


def test_hypsometric_surface_pressure_matches_standard_atmosphere():
    """real.exe:7677 construction: 1000 m in the ISA -> 89 875 Pa."""
    p = float(W.psfc_from_psl(t(101325.0), t(1000.0), t(288.15 - 6.5)))
    assert abs(p - 89875.0) < 60.0
    assert float(W.psfc_from_psl(t(101325.0), t(0.0), t(288.15))) == pytest.approx(101325.0, rel=1e-6)


def test_lapse_adjust_is_real_exe_extrapolation():
    """real.exe:6011 - 500 m higher at 6.5 K/km is 3.25 K colder."""
    assert float(W.lapse_adjust(t(300.0), t(500.0), t(W.C.gamma_std))) == pytest.approx(296.75)


def test_saturation_adjustment_condenses_only_the_excess():
    q_after, cond = W.saturation_adjust(t(0.030), t(300.0), t(1.0e5))
    qs = float(W.qsat(t(300.0), t(1.0e5)))
    assert float(q_after) == pytest.approx(qs, rel=1e-5)
    assert float(cond) == pytest.approx(0.030 - qs, rel=1e-4)
    q2, c2 = W.saturation_adjust(t(0.010), t(300.0), t(1.0e5))
    assert float(c2) == 0.0 and float(q2) == pytest.approx(0.010)


def test_uplift_sensitivity_is_smith_barstad_magnitude():
    """C_w ~ 0.01-0.02 kg m-3 for a warm saturated tropical column."""
    cw = float(W.uplift_sensitivity(t(300.0), t(1.0e5), t(0.0223), t(W.C.gamma_std)))
    assert 0.010 < cw < 0.020
    # descent produces no rain; unsaturated air produces none below rh_crit
    assert float(W.orographic_source(t(-0.05), t(cw), t(1.0))) == 0.0
    assert float(W.orographic_source(t(0.05), t(cw), t(0.5))) == 0.0
    s = float(W.orographic_source(t(0.05), t(cw), t(1.0)))
    assert 40.0 < s < 90.0                      # mm/day potential at 5 cm/s ascent


def _phys(B=2, H=40, Wd=40, seed=0):
    rng = np.random.default_rng(seed)
    f = lambda a: tf.constant(np.asarray(a, "float32").reshape(B, H, Wd, 1))
    z = rng.uniform(0, 1500, (B, H, Wd)); land = np.ones((B, H, Wd))
    land[:, :, :10] = 0
    zb = z.reshape(B, 4, 10, 4, 10).mean((2, 4))
    dz = z - np.repeat(np.repeat(zb, 10, 1), 10, 2)
    tas = 26 + 273.15 + rng.normal(0, 1, (B, H, Wd))
    return {"tas": f(tas), "tasmax": f(tas + 6), "tasmin": f(tas - 5),
            "pr": f(rng.gamma(1.5, 3, (B, H, Wd))), "huss": f(np.full((B, H, Wd), 0.018)),
            "psl": f(np.full((B, H, Wd), 100900.0)), "w_oro": f(rng.normal(0, 0.03, (B, H, Wd))),
            "elev": f(z), "elev_anom": f(dz), "land": f(land)}


def test_core_guarantees_ordering_positivity_and_block_conservation():
    tf.random.set_seed(0)
    core = PhysicsCore(coarse_factor=10)
    phys = _phys()
    feat = tf.random.normal((2, 40, 40, 16)) * 3.0
    fields, params = core(feat, phys)
    tas, tmax, tmin, pr = (fields[k].numpy() for k in ("tas", "tasmax", "tasmin", "pr"))
    assert (tmin <= tas).all() and (tas <= tmax).all() and (pr >= 0).all()
    land = phys["land"].numpy() > 0
    # block means over land equal the CORRECTED coarse means, exactly
    def bm(x):
        x = np.where(land, x, np.nan)
        return np.nanmean(x.reshape(2, 4, 10, 4, 10, 1), axis=(2, 4))
    T_c = (phys["tas"] + params["b_T"]).numpy()
    P_c = (phys["pr"] * tf.exp(params["b_P"])).numpy()
    a, b = bm(tas), bm(T_c)
    assert np.isnan(a[:, :, 0]).all()                       # all-sea blocks: undefined
    assert np.allclose(a[:, :, 1:], b[:, :, 1:], atol=1e-3)
    a, b = bm(pr), bm(P_c)
    assert np.allclose(a[:, :, 1:], b[:, :, 1:], rtol=1e-4)
    # parameters inside their physical ranges
    g = params["gamma"].numpy(); gm = params["gamma_m"].numpy()
    assert (g >= gm - 1e-9).all() and (g <= W.C.gamma_dry + 1e-9).all()
    assert (0 <= params["eps"].numpy()).all() and (params["eps"].numpy() <= 1).all()
    assert abs(params["b_T"].numpy()).max() <= 5.0 + 1e-6
    # the bias correction is BLOCK-smooth: constant inside every 10x10 block
    bT = params["b_T"].numpy().reshape(2, 4, 10, 4, 10, 1)
    assert np.allclose(bT, bT[:, :, :1, :, :1, :])


def test_gradients_reach_the_physical_parameters():
    """The data must be able to move s, eps, m and the bias - through the physics."""
    tf.random.set_seed(1)
    core = PhysicsCore(coarse_factor=10)
    phys = _phys(seed=3)
    feat = tf.Variable(tf.random.normal((2, 40, 40, 16)))
    with tf.GradientTape() as tape:
        fields, _ = core(feat, phys)
        loss = tf.reduce_mean(tf.square(fields["tas"] - phys["tas"] + 1.0)) \
             + tf.reduce_mean(tf.square(fields["pr"] - phys["pr"] * 1.3))
    grads = tape.gradient(loss, core.trainable_variables + [feat])
    assert all(g is not None and np.isfinite(g.numpy()).all() for g in grads)
    assert any(float(tf.reduce_max(tf.abs(g))) > 0 for g in grads)


def test_lapse_prior_is_zero_at_wrf_standard_rate():
    """With gamma == 6.5 K/km everywhere the prior term must vanish."""
    m = PhysicsDownscaler(n_channels=4, coarse_factor=10, width=8)
    phys = _phys(seed=5)
    fields, params = m.core(tf.zeros((2, 40, 40, 8)), phys)
    params = dict(params); params["gamma"] = tf.fill(params["gamma"].shape, W.C.gamma_std)
    y = {"obs": {k: phys[k] for k in ("tas", "tasmax", "tasmin", "pr")},
         "mask": {k: phys["land"] for k in ("tas", "tasmax", "tasmin", "pr")}}
    _, diag = m.compute_losses(fields, params, y)
    assert float(diag["lapse_prior"]) < 1e-10


def test_frozen_block_corrections_replace_the_learned_ones():
    """apply_piml --frozen: given bT_fix / bP_fix / ek_fix the block means
    follow the driver plus the FIXED correction, whatever the features say;
    without the keys the trained behaviour is unchanged."""
    tf.random.set_seed(0)
    core = PhysicsCore(coarse_factor=10, use_kuo=True)
    phys = _phys()
    phys["S_kuo"] = tf.constant(np.full((2, 40, 40, 1), 2.0, "float32"))
    feat = tf.random.normal((2, 40, 40, 16)) * 3.0
    f0, p0 = core(feat, phys)
    fix = {"bT_fix": tf.constant(np.full((2, 40, 40, 1), -0.7, "float32")),
           "bP_fix": tf.constant(np.full((2, 40, 40, 1), np.log(1.4), "float32")),
           "ek_fix": tf.constant(np.full((2, 40, 40, 1), 0.3, "float32"))}
    f1, p1 = core(feat * 5.0, {**phys, **fix})          # very different features
    land = phys["land"].numpy() > 0

    def bm(x):
        x = np.where(land, x, np.nan)
        return np.nanmean(x.reshape(2, 4, 10, 4, 10, 1), axis=(2, 4))[:, :, 1:]
    assert np.allclose(p1["b_T"].numpy(), -0.7) and np.allclose(p1["eps_kuo"].numpy(), 0.3)
    assert np.allclose(bm(f1["tas"].numpy()), bm(phys["tas"].numpy() - 0.7), atol=1e-3)
    P_c = phys["pr"].numpy() * 1.4 + 0.3 * 2.0
    assert np.allclose(bm(f1["pr"].numpy()), bm(P_c), rtol=1e-4)
    # no keys -> learned corrections, as trained
    f2, p2 = core(feat, phys)
    assert np.allclose(f2["tas"].numpy(), f0["tas"].numpy()) and not np.allclose(p0["b_T"].numpy(), -0.7)
