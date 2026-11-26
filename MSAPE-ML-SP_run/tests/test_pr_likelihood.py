"""
Tests for the Bernoulli-gamma rain likelihood (piml.losses.bgamma_nll).

1. The NLL is the textbook density, term by term (against scipy).
2. THE REASON IT EXISTS: fitted to skewed, unpredictable daily rain, the
   likelihood recovers the true mean of the rain it scores, while the old
   log1p-MSE settles far below it - the 43-47 % dry bias seen on 2010-2014.
3. Both architectures build, train a step with finite loss, keep their
   parameters in range, and a log_mse model is unchanged (old runs load).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
tf = pytest.importorskip("tensorflow")
stats = pytest.importorskip("scipy.stats")

from piml.losses import bgamma_nll  # noqa: E402


def test_nll_matches_scipy():
    rng = np.random.default_rng(0)
    n = 500
    obs = np.where(rng.random(n) < 0.5, 0.0, rng.gamma(0.8, 12.0, n)).astype("float32")
    mean = rng.uniform(0.5, 20, n).astype("float32")
    p = rng.uniform(0.05, 0.95, n).astype("float32")
    a = rng.uniform(0.4, 3.0, n).astype("float32")
    theta = mean / (p * a)
    wet = obs >= 1.0
    ref = np.where(wet, -(np.log(p) + stats.gamma.logpdf(np.maximum(obs, 1.0), a, scale=theta)),
                   -np.log(1 - p)).mean()
    got = float(bgamma_nll(*(tf.constant(v) for v in (mean, p, a, obs)), tf.ones(n)))
    assert got == pytest.approx(ref, rel=1e-4)


def _fit(loss_fn, obs, steps=1500):
    z = tf.Variable([0.0, 0.0, 0.0])            # log mean, logit p, log alpha
    opt = tf.keras.optimizers.Adam(0.05)
    y = tf.constant(obs)
    for _ in range(steps):
        with tf.GradientTape() as t:
            l = loss_fn(tf.exp(z[0]), tf.sigmoid(z[1]), tf.exp(z[2]), y)
        opt.apply_gradients([(t.gradient(l, z), z)])
    return float(tf.exp(z[0]))


def test_likelihood_recovers_mean_log_mse_does_not():
    """A constant prediction for i.i.d. monsoon-like daily rain: the NLL
    optimum is the mean of the rain it scores; log1p-MSE's is far lower."""
    rng = np.random.default_rng(1)
    obs = np.where(rng.random(20000) < 0.45, rng.gamma(0.7, 18.0, 20000), 0.0).astype("float32")
    target = float(np.mean(np.where(obs >= 1.0, obs, 0.0)))   # rain on wet days
    ones = tf.ones_like(tf.constant(obs))
    m_nll = _fit(lambda m, p, a, y: bgamma_nll(m * ones, p * ones, a * ones, y, ones), obs)
    m_mse = _fit(lambda m, p, a, y: tf.reduce_mean(tf.square(tf.math.log1p(m) - tf.math.log1p(y))), obs)
    assert m_nll == pytest.approx(target, rel=0.03)
    assert m_mse < 0.4 * target            # the dry bias the likelihood removes


def _phys_batch(B=2, H=20, W=20, c=5, seed=0):
    rng = np.random.default_rng(seed)
    z = lambda: rng.normal(size=(B, H, W, 1)).astype("float32")
    phys = {"tas": 300 + z(), "tasmax": 305 + z(), "tasmin": 295 + z(),
            "pr": np.abs(5 * z()), "huss": np.full((B, H, W, 1), 0.015, "float32"),
            "psl": np.full((B, H, W, 1), 1.01e5, "float32"), "w_oro": 0.05 * z(),
            "elev": np.abs(300 * z()), "elev_anom": 100 * z(),
            "land": np.ones((B, H, W, 1), "float32")}
    obs = {"tas": 300 + z(), "tasmax": 305 + z(), "tasmin": 295 + z(),
           "pr": np.where(rng.random((B, H, W, 1)) < 0.5, 0, np.abs(10 * z())).astype("float32")}
    x = {"fields": rng.normal(size=(B, H, W, c)).astype("float32"), "phys": phys}
    y = {"obs": obs, "mask": {k: np.ones((B, H, W, 1), "float32") for k in obs}}
    return x, y


def test_physics_downscaler_bgamma_trains():
    from piml.physics_core import PhysicsDownscaler
    x, y = _phys_batch()
    m = PhysicsDownscaler(n_channels=5, coarse_factor=10, width=8, pr_likelihood="bgamma")
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    h = m.fit(tf.data.Dataset.from_tensors((x, y)).repeat(3), epochs=1, steps_per_epoch=3, verbose=0)
    assert np.isfinite(h.history["total"][-1]) and "pr_term" in h.history
    fields, params = m(x)
    p, a = params["p_wet"].numpy(), params["alpha"].numpy()
    assert (p > 0).all() and (p < 1).all() and (a >= 0.3).all() and (a <= 5.0).all()
    # the mean is still the physics core's conserved field
    bm = lambda v: v.reshape(2, 2, 10, 2, 10).mean((2, 4))
    Pc = x["phys"]["pr"][..., 0] * np.exp(params["b_P"].numpy()[..., 0])
    assert np.allclose(bm(fields["pr"].numpy()[..., 0]), bm(Pc), rtol=1e-4, atol=1e-4)


def test_log_mse_models_unchanged():
    from piml.physics_core import PhysicsDownscaler
    m = PhysicsDownscaler(n_channels=5, coarse_factor=10, width=8)
    x, _ = _phys_batch()
    m(x)
    assert not any("pr_dist" in v.path for v in m.weights)
    assert len(m.metrics) == 7


def test_cnn_bgamma_trains():
    from piml.network import Downscaler
    B, H, W = 2, 20, 20
    rng = np.random.default_rng(2)
    x = {"fields": rng.normal(size=(B, H, W, 5)).astype("float32"),
         "elev_anom": rng.normal(size=(B, H, W, 1)).astype("float32") * 100,
         "baseline": 300 + rng.normal(size=(B, H, W, 1)).astype("float32")}
    obs = {"tas": 300 + rng.normal(size=(B, H, W, 1)).astype("float32")}
    obs["tasmax"], obs["tasmin"] = obs["tas"] + 4, obs["tas"] - 4
    obs["pr"] = np.where(rng.random((B, H, W, 1)) < 0.5, 0, 8.0).astype("float32")
    y = {"obs": obs, "mask": {k: np.ones((B, H, W, 1), "float32") for k in obs}, "ref": obs}
    m = Downscaler(5, mu_tas=300, sd_tas=3, pr_scale=10, width=8, pr_likelihood="bgamma")
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    h = m.fit(tf.data.Dataset.from_tensors((x, y)).repeat(2), epochs=1, steps_per_epoch=2, verbose=0)
    assert np.isfinite(h.history["total"][-1])
    out = m(x)
    assert {"p_wet", "alpha"} <= set(out)


def test_block_mass_loss_pins_totals():
    """Zero for matching block means (whatever the sub-grid pattern), and its
    gradient raises a field that is too dry."""
    from piml.losses import block_mass_loss
    rng = np.random.default_rng(3)
    obs = rng.gamma(0.7, 10.0, size=(2, 20, 20, 1)).astype("float32")
    ones = tf.ones_like(obs)
    # same block means, different sub-grid pattern -> zero
    bm = obs.reshape(2, 2, 10, 2, 10, 1).mean((2, 4), keepdims=True)
    flat = np.broadcast_to(bm, (2, 2, 10, 2, 10, 1)).reshape(obs.shape)
    assert float(block_mass_loss(tf.constant(flat), obs, ones, 10, 10.0)) < 1e-10
    dry = tf.Variable(0.7 * obs)
    with tf.GradientTape() as t:
        l = block_mass_loss(dry, obs, ones, 10, 10.0)
    assert float(l) > 0 and float(tf.reduce_sum(t.gradient(l, dry))) < 0   # descent -> wetter


def test_cosine_learning_rate():
    from piml.training import _lr
    assert _lr(1e-3, None) == 1e-3
    s = _lr(1e-3, 1000)
    assert float(s(0)) == pytest.approx(1e-3) and float(s(1000)) == pytest.approx(1e-5, rel=1e-3)


def test_physics_mass_term_logged():
    from piml.physics_core import PhysicsDownscaler
    x, y = _phys_batch()
    m = PhysicsDownscaler(n_channels=5, coarse_factor=10, width=8, pr_likelihood="bgamma",
                          w_pr_mass=1.0, pr_mass_scale=10.0)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    h = m.fit(tf.data.Dataset.from_tensors((x, y)).repeat(2), epochs=1, steps_per_epoch=2, verbose=0)
    assert "pr_mass" in h.history and np.isfinite(h.history["pr_mass"][-1])


def test_budget_loss():
    from piml.losses import budget_loss
    o = tf.constant(np.full((2, 10, 10, 1), 4.0, "float32")); m = tf.ones_like(o)
    assert float(budget_loss(o, o, m)) == pytest.approx(0.0)
    assert float(budget_loss(0.8 * o, o, m)) == pytest.approx(0.04, rel=1e-5)
    assert float(budget_loss(o, tf.zeros_like(o), m)) == 0.0          # dry batch: no term


def test_block_qm_restores_distribution_and_keeps_zeros():
    from piml import block_bc as B
    rng = np.random.default_rng(5)
    T, nb = 365 * 20, 4
    month = np.tile(np.arange(12).repeat(31), 20)[:T]
    O = np.where(rng.random((T, nb)) < 0.4, rng.gamma(0.6, 15, (T, nb)), 0.0)
    M = 0.5 * O ** 0.8 + np.abs(rng.normal(0, 0.3, (T, nb)))
    p = B.fit_qm(O[: T // 2], M[: T // 2], month[: T // 2])
    C = B.apply(p, M, month)
    te = slice(T // 2, None)
    assert abs(C[te].sum() / O[te].sum() - 1) < 0.05
    assert abs((C[te] >= 1).mean() - (O[te] >= 1).mean()) < 0.02
    assert np.all(C[te][M[te] <= p["thr"][month[te]]] == 0)
    r = B.fit_ratio(O, M, month)
    assert abs(B.apply(r, M, month).sum() / O.sum() - 1) < 0.02
    fb = B.block_factor(M[:5].reshape(5, 2, 2), C[:5].reshape(5, 2, 2))
    e = B.expand(fb, 10, 25, 21)
    assert e.shape == (5, 25, 21) and np.allclose(e[:, 24, 20], fb[:, 1, 1])
