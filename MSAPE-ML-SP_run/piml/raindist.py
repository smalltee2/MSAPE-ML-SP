"""
Bernoulli-gamma rain distribution driven by the DETERMINISTIC rain (v7h, Oct 25 audit, Tum's choice).

Before (v7-v7g) the wet-day probability p and gamma shape alpha came from the trunk, i.e. from the absolute normalised
state (tas, huss, ...). Under SSP5-8.5 that state leaves the training range and p rose (MRI, unseeded run, 1995-2014
-> 2081-2100: pr_stoch wet days 30.8 -> 34.3 %) while the GCM and the deterministic core rain had FEWER wet days
(52.6 -> 50.5 %); the mean-conserving sampler then spread the same rain over more days and turned the core's
intensification (deterministic Rx1day +10.3 %, SDII +12.3 %) into a decrease (pr_stoch Rx1day -7.6 %, SDII -3.4 %).

Here p and alpha depend only on PLACE and SEASON (a cell x month table) and on the day's deterministic rain mean P:

    u      = log(P + 0.1)                                   (P without gradient: the mean stays physics-controlled)
    logit p = b_p + t_p[cell, month] + k_p * u,  k_p = softplus(.) >= 0     wetter mean -> more likely wet
    p      = max(p, P / mu_max)                             conditional wet-day mean P/p <= mu_max
    alpha  = bounded(b_a + t_a[cell, month] + k_a * u, alpha_range)

Two global slopes (k_p, k_a); everything else is a table. A change in the climate reaches p and alpha only through
P, the field the physics core produces from the driver.
"""
from __future__ import annotations

import math

import tensorflow as tf
from tensorflow import keras


def softplus_inv(x: float) -> float:
    return math.log(math.expm1(x))


class DetPrDist(keras.layers.Layer):
    """p_wet, alpha from the deterministic rain mean and a (12*nc, 2) cell x month table (looked up by the caller)."""

    def __init__(self, alpha_range=(0.3, 5.0), mu_max: float = 150.0, p0: float = 0.3, alpha0: float = 0.8,
                 k_p0: float = 0.5, **kw):
        super().__init__(**kw)
        self.alpha_range = tuple(alpha_range)
        self.mu_max = float(mu_max)
        a0 = (alpha0 - alpha_range[0]) / (alpha_range[1] - alpha_range[0])
        self.b = self.add_weight(name="dist_bias", shape=(2,), initializer=keras.initializers.Constant(
            [math.log(p0 / (1 - p0)), math.log(a0 / (1 - a0))]))
        self.k_p_raw = self.add_weight(name="k_p_raw", shape=(), initializer=keras.initializers.Constant(softplus_inv(k_p0)))
        self.k_a = self.add_weight(name="k_a", shape=(), initializer="zeros")

    def call(self, mean, tab):
        P = tf.stop_gradient(tf.maximum(mean, 0.0))
        u = tf.math.log(P + 0.1)
        zp = self.b[0] + tab[..., 0:1] + tf.nn.softplus(self.k_p_raw) * u
        p = tf.maximum(tf.sigmoid(zp), P / self.mu_max)
        p = tf.clip_by_value(p, 1e-3, 1.0 - 1e-3)
        lo, hi = self.alpha_range
        alpha = lo + (hi - lo) * tf.sigmoid(self.b[1] + tab[..., 1:2] + self.k_a * u)
        return p, alpha
