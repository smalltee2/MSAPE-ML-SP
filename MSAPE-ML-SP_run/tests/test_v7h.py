"""v7h (Oct 25 audit): driver-height lapse (datum), land-only driver blur, rain distribution from the deterministic rain
with a bounded tail, Kuo source at surface pressure. Each test pins the property the fix is for."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))

from piml.batching import smooth_driver  # noqa: E402
from piml.convective import surface_pressure  # noqa: E402


def test_land_only_blur_keeps_sea_out_of_a_narrow_peninsula():
    H = W = 60
    land = np.zeros((H, W), bool); land[:, 28:32] = True
    P = np.zeros((1, 2, H, W)); P[:, 0] = np.where(land, 20.0, 28.0); P[:, 1] = 5.0
    plain = smooth_driver(P, ("tas", "elev"), 5)
    lo = smooth_driver(P, ("tas", "elev"), 5, land)
    assert plain[0, 0][land].mean() > 24                     # the old blur pulls ~5 K of sea air into the strip
    assert np.allclose(lo[0, 0][land], 20.0)                 # land-only: none
    assert np.allclose(lo[0, 0][~land], plain[0, 0][~land])  # sea cells: plain blur
    assert (lo[:, 1] == 5.0).all()                           # non-driver channel untouched


def test_surface_pressure_hypsometric():
    p0 = surface_pressure(np.array(101325.0), np.array(0.0), np.array(300.0))
    p15 = surface_pressure(np.array(101325.0), np.array(1500.0), np.array(300.0))
    assert p0 == 101325.0 and 0.83 < p15 / 101325.0 < 0.85   # ~1500 m: ~16 % lower


tf = pytest.importorskip("tensorflow")
from test_v7c import ALL, F, _bm, _model, _phys  # noqa: E402


def _with_zdrv(ph, zd):
    ph = dict(ph); ph["z_drv"] = np.broadcast_to(zd, ph["elev"].shape).astype("float32").copy(); return ph


def _model_z(flags):
    """_model for runs that need z_drv in the batch (built with it)."""
    from piml.batching import place_grid
    from piml.physics_core import PhysicsDownscaler
    tf.keras.utils.set_random_seed(1)
    m = PhysicsDownscaler(n_channels=3, coarse_factor=F, pr_likelihood="bgamma", use_kuo=True,
                          place_season=dict(place_grid(20, 20, F), **flags), residual_max_K=2.0)
    fields = np.random.default_rng(2).normal(0, 1, (2, 20, 20, 3)).astype("float32")
    ph = _phys()
    m({"fields": fields, "phys": _with_zdrv(ph, ph["elev"])})
    rng = np.random.default_rng(3)
    for w in m.core.weights:
        if any(n in w.path for n in ("ps_block", "ps_cell", "ps_pwet", "anom_b")):
            w.assign(rng.normal(0, 0.5, w.shape).astype("float32"))
    return m, fields


def test_datum_lapse_equals_old_when_driver_height_is_block_mean():
    """With z_drv = the block land-mean height the v7h lapse must reproduce the v7g one exactly."""
    m0, fields = _model(ALL)
    m1, _ = _model_z(dict(ALL, driver_datum=True))
    m1.set_weights(m0.get_weights())
    ph = _phys(); e = ph["elev"]; B = e.shape[0]
    zbm = np.repeat(np.repeat(e.reshape(B, 2, F, 2, F, 1).mean((2, 4)), F, 1), F, 2)
    f0, _ = m0({"fields": fields, "phys": ph})
    f1, _ = m1({"fields": fields, "phys": _with_zdrv(ph, zbm)})
    for k in ("tas", "tasmax", "tasmin", "pr"):
        assert np.allclose(np.asarray(f0[k]), np.asarray(f1[k]), atol=1e-4), k


def test_datum_moves_block_mean_by_the_lapse_of_the_height_gap():
    """Driver valid 500 m BELOW the land: block mean tas falls by ~gamma * 500 m (moist..dry lapse, 3.5-9.8 K/km)."""
    m, fields = _model_z(dict(ALL, driver_datum=True))
    ph = _phys(); e = ph["elev"]; B = e.shape[0]
    zbm = np.repeat(np.repeat(e.reshape(B, 2, F, 2, F, 1).mean((2, 4)), F, 1), F, 2)
    fa, pa = m({"fields": fields, "phys": _with_zdrv(ph, zbm)})
    fb, _ = m({"fields": fields, "phys": _with_zdrv(ph, zbm - 500.0)})
    d = _bm(fb["tas"][..., 0]) - _bm(fa["tas"][..., 0])
    g = _bm(np.asarray(pa["gamma"])[..., 0])
    assert np.allclose(d, -g * 500.0, atol=1e-3)
    assert (d < -1.7).all() and (d > -4.9).all()


def test_datum_needs_the_channel():
    m, fields = _model_z(dict(ALL, driver_datum=True))
    with pytest.raises(Exception, match="z_drv"):
        m({"fields": fields, "phys": _phys()})


def test_det_pr_distribution_bounds():
    """p_wet, alpha depend on the deterministic rain and the table only (no trunk input by construction); the
    conditional wet-day mean P/p never exceeds mu_max unless the daily mean itself does (then p = 1 - 1e-3)."""
    m, fields = _model(dict(ALL, pwet_table=False, pwet_mode="det_pr", mu_wet_max=150.0))
    f0, p0 = m({"fields": fields, "phys": _phys(0.0)})
    mean = np.asarray(f0["pr"])[..., 0]; pw = np.asarray(p0["p_wet"])[..., 0]
    assert (mean / pw <= 150.0 + 1e-3).all()
    from piml.raindist import DetPrDist
    d = DetPrDist(mu_max=150.0)
    P = tf.constant(np.array([0.0, 1.0, 10.0, 100.0, 400.0], "float32").reshape(1, 5, 1, 1))
    p, a = d(P, tf.zeros((1, 5, 1, 2)))
    p = np.asarray(p).ravel(); a = np.asarray(a).ravel()
    assert (np.diff(p) >= 0).all()                           # wetter mean -> more likely wet (k_p >= 0)
    Pv = np.asarray(P).ravel()
    assert (Pv / p <= np.maximum(150.0, Pv / (1 - 1e-3)) + 1e-3).all() and (a >= 0.3).all() and (a <= 5.0).all()
    assert p[-1] > 0.998                                      # mean 400 > mu_max: wet for certain


def test_det_pr_mean_has_no_gradient_from_the_distribution():
    from piml.raindist import DetPrDist
    d = DetPrDist()
    P = tf.Variable(np.full((1, 3, 3, 1), 5.0, "float32"))
    with tf.GradientTape() as t:
        p, a = d(P, tf.zeros((1, 3, 3, 2)))
        s = tf.reduce_sum(p) + tf.reduce_sum(a)
    assert t.gradient(s, P) is None                          # the mean stays physics-controlled


def test_sampler_truncation():
    sys.path.insert(0, os.path.join(ROOT, "5_evaluate"))
    from evaluate_piml import Arm
    arm = Arm.__new__(Arm); arm.pr_trunc = {"q": 0.999, "cap_mm": 600}
    rng = np.random.default_rng(0)
    mean = np.full((200, 50), 40.0); par = {"p_wet": np.full_like(mean, 1e-3), "alpha": np.full_like(mean, 0.3)}
    x = arm.sample_pr(mean, par, rng)
    assert x.max() <= 600.0
    arm.pr_trunc = None
    y = arm.sample_pr(mean, par, np.random.default_rng(0))
    assert y.max() > 600.0                                   # without it the tail runs away (the v7g failure)


def test_v7i_datum_passes_a_uniform_warming_through_exactly():
    """Oct 26: with the v7h datum term the trunk's lapse (state-dependent s) moved block means, so the +4 K test let
    only 3.71-3.80 K through. v7i (datum_gamma, fixed 6.5 K/km): block means must move by exactly +4 K even when the
    trunk sees another state and the driver sits 300 m below the land."""
    flags = dict(ALL, driver_datum=True, datum_gamma=6.5e-3)
    m, fields = _model_z(flags)
    ph0 = _phys(0.0); ph4 = _phys(4.0); e = ph0["elev"]
    f0, _ = m({"fields": fields, "phys": _with_zdrv(ph0, e - 300.0)})
    f4, _ = m({"fields": fields * 2 - 1, "phys": _with_zdrv(ph4, e - 300.0)})
    assert np.allclose(_bm(f4["tas"][..., 0]) - _bm(f0["tas"][..., 0]), 4.0, atol=1e-3)


def test_v7i_datum_reduces_to_v7g_when_driver_height_is_block_mean():
    m0, fields = _model(ALL)
    m1, _ = _model_z(dict(ALL, driver_datum=True, datum_gamma=6.5e-3))
    m1.set_weights(m0.get_weights())
    ph = _phys(); e = ph["elev"]; B = e.shape[0]
    zbm = np.repeat(np.repeat(e.reshape(B, 2, F, 2, F, 1).mean((2, 4)), F, 1), F, 2)
    f0, _ = m0({"fields": fields, "phys": ph})
    f1, _ = m1({"fields": fields, "phys": _with_zdrv(ph, zbm)})
    for k in ("tas", "tasmax", "tasmin", "pr"):
        # same algebra, other float32 evaluation order: tas ~6 ulp at 300 K, rain ~7e-5 relative via the saturation exp
        assert np.allclose(np.asarray(f0[k]), np.asarray(f1[k]), rtol=2e-4, atol=1e-3), k


def test_v7i_datum_shift_is_fixed_lapse_geometry():
    """Driver 500 m below the land: block-mean tas falls by exactly 6.5 K/km x 500 m = 3.25 K, whatever the state."""
    m, fields = _model_z(dict(ALL, driver_datum=True, datum_gamma=6.5e-3))
    ph = _phys(); e = ph["elev"]; B = e.shape[0]
    zbm = np.repeat(np.repeat(e.reshape(B, 2, F, 2, F, 1).mean((2, 4)), F, 1), F, 2)
    fa, _ = m({"fields": fields, "phys": _with_zdrv(ph, zbm)})
    fb, _ = m({"fields": fields, "phys": _with_zdrv(ph, zbm - 500.0)})
    assert np.allclose(_bm(fb["tas"][..., 0]) - _bm(fa["tas"][..., 0]), -3.25, atol=1e-3)
