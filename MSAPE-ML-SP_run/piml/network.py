"""
The joint four-variable downscaling network.

One network, four outputs. tas, tasmax, tasmin and pr are not four separate
problems: they are four views of the same atmospheric state over the same
terrain on the same day, and training them separately is what allows a
downscaler to return a daily minimum above its own daily maximum. Sharing the
trunk also shares the sub-grid structure the terrain implies, which is the
information the whole method exists to add.

Architecture
------------
Fully convolutional, no pooling, dilated. Downscaling is a LOCAL operator:
what distinguishes one 0.1 deg cell from its neighbour inside the same GCM
box is that cell's terrain and the flow crossing it, not conditions 500 km
away. Pooling would destroy exactly the fine structure being predicted, and
the usual U-Net upsampling reintroduces it as checkerboard artefacts. Instead
the receptive field is grown with dilations 1-2-4-1. Each stage holds two
3x3 convolutions, so the field spans 1 + 2 + 4*(1+2+4+1) = 35 cells - about
three GCM-scale blocks, enough to see a whole block and its neighbours, and
deliberately no more. A wider field is not free: it lets the network reach
for distant information that a local downscaling operator should not be
using, and that will not generalise to a future climate. (Measured, not
assumed - `tests` grows the field from a single output cell's gradient.)

Hard constraints
----------------
The head does not predict four independent numbers. It predicts a
temperature and two NON-NEGATIVE offsets, so

    tasmin = tas - softplus(.)  <=  tas  <=  tas + softplus(.) = tasmax

holds by construction - at initialisation, at every step of training, on
every future scenario, for every cell. There is no weight to tune and no
violation rate to report, because the violating states are not in the
network's range. Precipitation passes through softplus for the same reason:
negative rainfall is not penalised, it is unrepresentable.

This is the difference from the framework this replaces. There, physical
quantities were computed and appended as predictor columns; a tree ensemble
consumed them like any other feature and nothing prevented it from returning
tasmin > tasmax or negative rain. Here the physics shapes what CAN be
produced.
"""
from __future__ import annotations

import logging
import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .losses import GAMMA_STD, block_mean, total_loss

logger = logging.getLogger("MSAPE-ML-SP.PIML.network")

TARGETS = ("tas", "tasmax", "tasmin", "pr")


class PhysicalHead(layers.Layer):
    """
    Maps trunk features to four physically admissible fields.

    Outputs are produced in PHYSICAL units, not standardised ones. The
    ordering tasmin <= tas <= tasmax is a statement about degrees; enforcing
    it on values standardised by four different means and standard deviations
    would enforce a different, meaningless inequality.
    """

    def __init__(self, mu_tas: float, sd_tas: float, pr_scale: float,
                 pr_bias_init: float = -1.0, **kw):
        super().__init__(**kw)
        self.mu_tas = float(mu_tas)
        self.sd_tas = float(sd_tas)
        self.pr_scale = float(pr_scale)
        self.pr_bias_init = float(pr_bias_init)
        self.proj = layers.Conv2D(
            4, 1, padding="same", name="head_proj",
            bias_initializer=keras.initializers.Constant(
                [0.0, -1.0, -1.0, pr_bias_init]))

    def call(self, x, baseline: Optional[tf.Tensor] = None):
        z = self.proj(x)
        z_tas, z_up, z_dn, z_pr = (z[..., 0:1], z[..., 1:2],
                                   z[..., 2:3], z[..., 3:4])
        tas = self.mu_tas + self.sd_tas * z_tas
        if baseline is not None:
            # Residual formulation: the network corrects the large-scale field
            # instead of rebuilding it. It makes the identity map reachable at
            # initialisation, which matters because a downscaler that starts
            # by destroying the GCM signal may never recover it.
            tas = baseline + self.sd_tas * z_tas
        return {
            "tas":    tas,
            "tasmax": tas + tf.nn.softplus(z_up) * self.sd_tas,
            "tasmin": tas - tf.nn.softplus(z_dn) * self.sd_tas,
            "pr":     tf.nn.softplus(z_pr) * self.pr_scale,
        }

    def get_config(self):
        c = super().get_config()
        c.update(mu_tas=self.mu_tas, sd_tas=self.sd_tas,
                 pr_scale=self.pr_scale, pr_bias_init=self.pr_bias_init)
        return c


def build_trunk(n_channels: int, width: int = 64,
                dilations: Sequence[int] = (1, 2, 4, 1),
                name: str = "trunk") -> keras.Model:
    """Dilated residual trunk, resolution preserved end to end."""
    inp = keras.Input(shape=(None, None, n_channels), name="fields")
    x = layers.Conv2D(width, 3, padding="same", activation="swish")(inp)
    for i, d in enumerate(dilations):
        y = layers.Conv2D(width, 3, padding="same", dilation_rate=d,
                          activation="swish", name=f"dil{i}_{d}a")(x)
        y = layers.Conv2D(width, 3, padding="same", dilation_rate=d,
                          name=f"dil{i}_{d}b")(y)
        x = layers.Activation("swish")(layers.Add()([x, y]))
    return keras.Model(inp, x, name=name)


class Downscaler(keras.Model):
    """Trunk + physical head, with the physics terms in `train_step`."""

    def __init__(self, n_channels: int, mu_tas: float, sd_tas: float,
                 pr_scale: float, coarse_factor: int = 10,
                 scale: Optional[Dict[str, float]] = None,
                 w_cons: float = 0.1, w_lapse: float = 0.1,
                 width: int = 64, pr_likelihood: str = "log_mse",
                 w_pr_nll: float = 1.0, w_pr_mass: float = 0.0,
                 w_pr_budget: float = 0.0, place_season: Optional[dict] = None,
                 cT_max: float = 5.0, **kw):
        super().__init__(**kw)
        self.trunk = build_trunk(n_channels, width=width)
        self.head = PhysicalHead(mu_tas, sd_tas, pr_scale)
        # v7: the same place-and-season information the physics core gets, as
        # a per-cell x month table (the CNN has no block layer, so a cell table
        # also carries the block level): tas offset (+/- cT_max K), log factors
        # on the two half-range offsets (+/- ln 2) and on rain (+/- ln 3).
        self.ps = dict(place_season) if place_season else None
        self.cT_max = float(cT_max)
        if self.ps:
            self.nc = int(self.ps["n_cells"])
            self.ps_cell = self.add_weight(name="ps_cell", shape=(12 * self.nc, 4),
                                           initializer="zeros")
        # Same rain likelihood as the physics arm, so the ablation compares
        # architectures and not loss functions (see losses.bgamma_nll).
        self.pr_likelihood = pr_likelihood
        self.w_pr_nll = float(w_pr_nll)
        self.w_pr_mass = float(w_pr_mass) if pr_likelihood == "bgamma" else 0.0
        self.pr_mass_scale = float(pr_scale)
        self.w_pr_budget = float(w_pr_budget) if pr_likelihood == "bgamma" else 0.0
        # v7h (Oct 25 audit): same rain distribution as the physics arm - p_wet, alpha from the deterministic rain
        # and a cell x month table (piml/raindist.py), not from the trunk's absolute state
        self.pwet_mode = (self.ps or {}).get("pwet_mode", "trunk")
        if pr_likelihood == "bgamma" and self.pwet_mode == "det_pr":
            from .raindist import DetPrDist
            if not self.ps:
                raise ValueError("pwet_mode det_pr needs the place-and-season tables")
            self.ps_dist = self.add_weight(name="ps_dist", shape=(12 * self.nc, 2), initializer="zeros")
            self.det_dist = DetPrDist(mu_max=float(self.ps.get("mu_wet_max", 150.0)), name="det_dist")
        elif pr_likelihood == "bgamma":
            self.dist = layers.Conv2D(2, 1, padding="same", name="pr_dist",
                                      bias_initializer=keras.initializers.Constant(
                                          [0.0, -2.13]))
        self.coarse_factor = int(coarse_factor)
        self.scale = scale or {"tas": sd_tas, "tasmax": sd_tas,
                               "tasmin": sd_tas, "pr": 1.0}
        self.w_cons = float(w_cons)
        self.w_lapse = float(w_lapse)
        self._m = {k: keras.metrics.Mean(name=k)
                   for k in ("total", "data", "conservation", "lapse")}

    def call(self, inputs, training=False):
        x = inputs["fields"]
        base = inputs.get("baseline")
        feat = self.trunk(x, training=training)
        out = self.head(feat, baseline=base)
        if self.ps:
            for k in ("cell_id", "month"):
                if k not in inputs:
                    raise KeyError(f"place_season run but the batch has no {k}")
            k = (tf.cast(tf.round(inputs["month"][..., 0]), tf.int32) * self.nc
                 + tf.cast(tf.round(inputs["cell_id"][..., 0]), tf.int32))
            ct = tf.gather(self.ps_cell, tf.clip_by_value(k, 0, 12 * self.nc - 1))
            up, dn = out["tasmax"] - out["tas"], out["tas"] - out["tasmin"]
            tas = out["tas"] + self.cT_max * tf.tanh(ct[..., 0:1])
            out = {"tas": tas,
                   "tasmax": tas + up * tf.exp(math.log(2.0) * tf.tanh(ct[..., 1:2])),
                   "tasmin": tas - dn * tf.exp(math.log(2.0) * tf.tanh(ct[..., 2:3])),
                   "pr": out["pr"] * tf.exp(math.log(3.0) * tf.tanh(ct[..., 3:4]))}
        if self.pr_likelihood == "bgamma" and self.pwet_mode == "det_pr":
            out = dict(out)
            out["p_wet"], out["alpha"] = self.det_dist(out["pr"], tf.gather(self.ps_dist, tf.clip_by_value(k, 0, 12 * self.nc - 1)))
        elif self.pr_likelihood == "bgamma":
            d = self.dist(feat)
            out = dict(out)
            out["p_wet"] = tf.sigmoid(d[..., 0:1])
            out["alpha"] = 0.3 + 4.7 * tf.sigmoid(d[..., 1:2])     # [0.3, 5]
        return out

    def _terms(self, pred, x, y):
        fields = {k: pred[k] for k in TARGETS}
        dist = (pred["p_wet"], pred["alpha"]) if self.pr_likelihood == "bgamma" else None
        return total_loss(fields, y["obs"], y["mask"], y["ref"], x["elev_anom"],
                          self.coarse_factor, self.scale,
                          w_cons=self.w_cons, w_lapse=self.w_lapse,
                          dist=dist, w_pr_nll=self.w_pr_nll,
                          w_pr_mass=self.w_pr_mass, pr_mass_scale=self.pr_mass_scale,
                          w_pr_budget=self.w_pr_budget)

    @property
    def metrics(self):
        return list(self._m.values())

    def train_step(self, batch):
        x, y = batch
        with tf.GradientTape() as tape:
            pred = self(x, training=True)
            terms = self._terms(pred, x, y)
        g = tape.gradient(terms["total"], self.trainable_variables)
        self.optimizer.apply_gradients(zip(g, self.trainable_variables))
        for k, m in self._m.items():
            m.update_state(terms[k])
        return {k: m.result() for k, m in self._m.items()}

    def test_step(self, batch):
        x, y = batch
        pred = self(x, training=False)
        terms = self._terms(pred, x, y)
        for k, m in self._m.items():
            m.update_state(terms[k])
        return {k: m.result() for k, m in self._m.items()}


# ---------------------------------------------------------------------------
# inference-time guarantees
# ---------------------------------------------------------------------------
def delta_block_targets(model_hist_clim: Dict[str, np.ndarray],
                        gcm_hist_clim: Dict[str, np.ndarray],
                        gcm_scen: Dict[str, np.ndarray],
                        multiplicative: Sequence[str] = ("pr",),
                        min_ratio_base: float = 0.1) -> Dict[str, np.ndarray]:
    """
    Block-mean targets that carry the GCM's CHANGE, not its level.

    The network is trained against observations, so it learns a bias
    correction: the block means of its historical output are the observed
    ones, not the GCM's. Snapping a projection to the GCM's raw block means
    would undo that correction and hand the product the GCM's historical
    bias back - several kelvin and tens of percent for these members over
    Mainland Southeast Asia. What must be preserved is the signal:

        additive        T_target = T_model_hist_clim + (T_gcm_scen - T_gcm_hist_clim)
        multiplicative  P_target = P_model_hist_clim * (P_gcm_scen / P_gcm_hist_clim)

    all at block scale, the same delta construction the rest of this
    project uses. Inputs are block-mean arrays (B, h, w, 1) already
    evaluated for the matching calendar month / day-of-year window; this
    function does not decide the climatology window, it only applies the
    delta. The pr ratio's denominator is floored at `min_ratio_base` mm/day
    so a dry-season GCM month cannot turn into a 100x multiplier.
    """
    out = {}
    for v in gcm_scen:
        if v in multiplicative:
            base = np.maximum(gcm_hist_clim[v], min_ratio_base)
            out[v] = model_hist_clim[v] * (gcm_scen[v] / base)
        else:
            out[v] = model_hist_clim[v] + (gcm_scen[v] - gcm_hist_clim[v])
    return out


def enforce_conservation(pred: Dict[str, np.ndarray],
                         target_block: Dict[str, np.ndarray],
                         factor: int,
                         valid: Optional[np.ndarray] = None,
                         multiplicative: Sequence[str] = ("pr",),
                         max_ratio: float = 5.0,
                         ) -> Tuple[Dict[str, np.ndarray], Dict[str, dict]]:
    """
    Force block means onto `target_block`, exactly, after prediction.

    The training-time term is a penalty; penalties leave a residual. For
    the projection product that residual is not acceptable: if the block
    mean drifts from the driving signal, the signal-preservation test
    measures the drift rather than the method. So the guarantee is applied
    here as an exact correction - additive for temperature, multiplicative
    for precipitation.

    `target_block` must come from `delta_block_targets`, NOT from the raw
    GCM: see that function for why. `valid` is the land/observed mask
    (B, H, W, 1); block means are taken over valid cells only, because the
    network is unconstrained over the sea (no targets there) and averaging
    its sea output into a coastal block would push that garbage onto land.

    Returns (adjusted, diagnostics). The pr ratio is capped at `max_ratio`
    and the cap is REPORTED per variable, not hidden: a block the network
    predicts dry on a day the driver has wet is a disagreement the method
    should surface, not a factor of 1e4 it should apply.
    """
    out, diag = {}, {}
    if valid is None:
        valid = np.ones(next(iter(pred.values())).shape, dtype=bool)
    valid = valid.astype(bool)
    for v, p in pred.items():
        if v not in target_block:
            out[v] = p
            continue
        pb = _block_mean_np(np.where(valid, p, np.nan), factor)
        tb = target_block[v]
        if v in multiplicative:
            with np.errstate(invalid="ignore", divide="ignore"):
                r = np.where(pb > 1e-6, tb / pb, 1.0)
            capped = np.isfinite(r) & (r > max_ratio)
            r = np.clip(np.nan_to_num(r, nan=1.0), 0.0, max_ratio)
            out[v] = p * _expand(r, factor, p.shape)
            diag[v] = {"blocks_capped_frac": float(capped.mean()),
                       "ratio_median": float(np.nanmedian(r))}
        else:
            d = np.nan_to_num(tb - pb, nan=0.0)
            out[v] = p + _expand(d, factor, p.shape)
            diag[v] = {"shift_mean_K": float(d.mean()),
                       "shift_absmax_K": float(np.abs(d).max())}
    return out, diag


def _block_mean_np(x: np.ndarray, f: int) -> np.ndarray:
    """nanmean over f x f blocks: (B, H, W, C) -> (B, H//f, W//f, C)."""
    b, h, w = x.shape[0], x.shape[1] // f, x.shape[2] // f
    with np.errstate(invalid="ignore"):
        return np.nanmean(
            x[:, :h * f, :w * f].reshape(b, h, f, w, f, -1), axis=(2, 4))


def _expand(c: np.ndarray, f: int, shape) -> np.ndarray:
    e = np.repeat(np.repeat(c, f, axis=1), f, axis=2)
    pad = [(0, 0), (0, shape[1] - e.shape[1]), (0, shape[2] - e.shape[2]),
           (0, 0)]
    return np.pad(e, pad, mode="edge") if any(p[1] for p in pad) else e


def ordering_violations(pred: Dict[str, np.ndarray]) -> Dict[str, float]:
    """
    Fraction of cells violating tasmin <= tas <= tasmax and pr >= 0.

    Expected to be exactly zero for this architecture. Reported anyway, and
    reported as a number rather than asserted away: a guard that silently
    repairs its input is how a broken model goes on looking healthy, which
    this project has already paid for once.
    """
    out = {}
    if all(k in pred for k in ("tas", "tasmax", "tasmin")):
        n = pred["tas"].size
        out["tasmax<tas"] = float((pred["tasmax"] < pred["tas"]).sum()) / n
        out["tasmin>tas"] = float((pred["tasmin"] > pred["tas"]).sum()) / n
    if "pr" in pred:
        out["pr<0"] = float((pred["pr"] < 0).sum()) / pred["pr"].size
    return out
