"""
Physics constraints as loss terms.

This is where "physics-informed" is earned or not. The distinction that
reframed this project: putting physical VARIABLES into a feature matrix is
feature engineering; constraining the HYPOTHESIS SPACE so that physically
impossible fields cannot be learned is physics-informed machine learning.
Everything in this module is the latter.

Three kinds of constraint, in decreasing order of strength:

  HARD (piml.network.PhysicalHead) - impossible states are unrepresentable.
      tasmin <= tas <= tasmax and pr >= 0 hold by construction, for every
      sample, at initialisation, during training and at inference. No weight
      to tune and no violation to report.

  SOFT, EXACT (conservation) - a relation the downscaled field must satisfy
      to the accuracy the data allow. Penalised, not imposed, because the
      observations themselves carry error.

  SOFT, STATISTICAL (lapse rate) - a relation that holds in the mean but
      that individual days legitimately depart from. Penalised on the
      REGRESSION SLOPE across a patch, never on individual cells, so the
      network is pushed to get the mean sensitivity right while remaining
      free to represent inversions and humid-adiabatic days.

All terms are masked: observation grids contain NaN (sea, DEM gaps, missing
days) and an unmasked mean over them propagates NaN through the whole
gradient. Every reduction here is a sum over finite cells divided by the
count of finite cells, with an explicit zero when a batch contributes none.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import tensorflow as tf

# Standard-atmosphere lapse rate, K per metre (WRF's real.exe uses -6.5 K/km;
# WRF/dyn_em/module_initialize_real.F).
GAMMA_STD = 6.5e-3

EPS = 1e-6


# ---------------------------------------------------------------------------
# masked reductions
# ---------------------------------------------------------------------------
def masked_mean(x: tf.Tensor, mask: tf.Tensor) -> tf.Tensor:
    """Mean of x over mask==1, returning 0 when the mask is empty.

    The empty case is not hypothetical: a patch can be entirely sea, and a
    0/0 here would put NaN into the gradient of every weight in the network.
    """
    mask = tf.cast(mask, x.dtype)
    n = tf.reduce_sum(mask)
    return tf.math.divide_no_nan(tf.reduce_sum(x * mask), n)


def block_mean(x: tf.Tensor, factor: int) -> tf.Tensor:
    """Mean over non-overlapping factor x factor blocks. (B,H,W,C)->(B,h,w,C)."""
    return tf.nn.avg_pool2d(x, ksize=factor, strides=factor, padding="VALID")


def masked_block_mean(x: tf.Tensor, mask: tf.Tensor, factor: int):
    """
    Block mean over valid cells only, plus the per-block valid fraction.

    Averaging a block that is half sea against a GCM value that describes the
    whole block would compare two different things. The returned fraction
    lets the caller drop blocks that are too empty to mean anything.
    """
    mask = tf.cast(mask, x.dtype)
    num = block_mean(x * mask, factor)
    den = block_mean(mask, factor)
    return tf.math.divide_no_nan(num, den), den


# ---------------------------------------------------------------------------
# data term
# ---------------------------------------------------------------------------
def data_loss(pred: Dict[str, tf.Tensor], obs: Dict[str, tf.Tensor],
              mask: Dict[str, tf.Tensor], scale: Dict[str, float],
              huber_delta: float = 1.0,
              log_vars: Sequence[str] = ("pr",)) -> tf.Tensor:
    """
    Observation fit, standardised per variable so all four weigh comparably.

    Temperatures use Huber rather than squared error: a handful of days in
    the record are observation artefacts, and under MSE those days set the
    weights. Precipitation is compared on log1p, where its distribution is
    roughly symmetric - under raw MSE a network spends its capacity on a few
    extreme days and systematically under-predicts everything else, which is
    the classic drizzle-biased downscaler.
    """
    total = tf.constant(0.0, dtype=tf.float32)
    for v, p in pred.items():
        o, m = obs[v], mask[v]
        if v in log_vars:
            r = (tf.math.log1p(tf.nn.relu(p)) - tf.math.log1p(tf.nn.relu(o)))
        else:
            r = p - o
        r = r / scale[v]
        a = tf.abs(r)
        h = tf.where(a <= huber_delta, 0.5 * tf.square(r),
                     huber_delta * (a - 0.5 * huber_delta))
        total += masked_mean(h, m)
    return total


# ---------------------------------------------------------------------------
# precipitation likelihood (Bernoulli-gamma, mean-parameterised)
# ---------------------------------------------------------------------------
WET_MM = 1.0          # ETCCDI wet-day threshold, mm/day


def bgamma_nll(mean: tf.Tensor, p_wet: tf.Tensor, alpha: tf.Tensor,
               obs: tf.Tensor, mask: tf.Tensor, wet_mm: float = WET_MM,
               min_mean: float = 0.05) -> tf.Tensor:
    """
    Negative log-likelihood of daily rain under a Bernoulli-gamma model
    (Williams 1998; Cannon 2008; Bano-Medina et al. 2020 for perfect-prognosis
    downscaling), parameterised by its MEAN:

        P(wet) = p,   rain | wet ~ Gamma(shape alpha, scale theta),
        theta  = mean / (p * alpha)     so that   E[rain] = p * alpha * theta = mean

    WHY. The log1p-MSE it replaces is minimised by a value well BELOW the
    conditional mean when daily rain is skewed and largely unpredictable -
    held-out 2010-2014: every trained arm 43-47% drier than CHIRPS, heavy-rain
    percentiles ~55% low. A likelihood is minimised by the true distribution,
    whose mean is the conditional mean: totals become unbiased, and wet-day
    frequency and the intensity distribution are modelled explicitly instead
    of being smeared into drizzle.

    `mean` is the physics core's field - it carries the conservation layer,
    the lapse-adjusted moisture and the orographic source - so the network
    adds only the two shape parameters; the mean stays physics-controlled.
    Wet day: obs >= wet_mm. The amount term uses the gamma density of the
    observed wet-day total (support > 0, evaluated at y >= wet_mm).
    """
    p = tf.clip_by_value(p_wet, 1e-3, 1.0 - 1e-3)
    a = tf.maximum(alpha, 1e-3)
    mu_w = tf.maximum(mean, min_mean) / p
    theta = mu_w / a
    y = tf.maximum(obs, wet_mm)
    ll_wet = (tf.math.log(p) + (a - 1.0) * tf.math.log(y) - y / theta
              - a * tf.math.log(theta) - tf.math.lgamma(a))
    ll_dry = tf.math.log(1.0 - p)
    wet = tf.cast(obs >= wet_mm, mean.dtype)
    nll = -(wet * ll_wet + (1.0 - wet) * ll_dry)
    return masked_mean(nll, mask)


def block_mass_loss(pred: tf.Tensor, obs: tf.Tensor, mask: tf.Tensor,
                    factor: int, scale_mm: float,
                    min_valid_frac: float = 0.5) -> tf.Tensor:
    """
    Linear-space squared error of 1-deg BLOCK-MEAN daily rain (mm/day).

    WHY. With the Bernoulli-gamma likelihood alone the trained arms were
    still 21-25 % dry IN-SAMPLE (2005-2009, training years) - an estimator
    bias, not a change between periods. In the mean parameterisation the
    wet-day probability and the mean are coupled (theta = mean / (p alpha)),
    so where the mean cannot rise the optimiser lowers p to inflate the
    wet-day amount; p came out 0.28 against an observed wet fraction 0.34.
    A squared error in LINEAR units on block totals is minimised by the
    conditional mean of the block total, so it pins the water budget
    directly; the likelihood keeps shaping the distribution inside it.
    Block scale, not cell scale, because the daily sub-grid pattern of rain
    is essentially unpredictable (sub-grid r 0.15-0.24 for every method) and
    a cell-scale MSE would pull the field back toward drizzle.
    """
    pb, frac = masked_block_mean(pred, mask, factor)
    ob, _ = masked_block_mean(obs, mask, factor)
    keep = tf.cast(frac >= min_valid_frac, pred.dtype)
    return masked_mean(tf.square((pb - ob) / scale_mm), keep)


def budget_loss(pred: tf.Tensor, obs: tf.Tensor, mask: tf.Tensor) -> tf.Tensor:
    """
    Squared RELATIVE error of the batch's total rain: (sum pred / sum obs - 1)^2.

    Pins the water budget and nothing else. The block-budget MSE of v3
    (block_mass_loss) also pinned the budget but was dominated by DAILY timing
    errors of the driver, which the physics arms cannot fix (their block rain
    is the driver's times a bounded factor): its gradient only distorted the
    shared trunk and temperature got worse (Sep 25). A batch total carries
    only the systematic part, so the term is ~0 once the budget is right.
    """
    m = tf.cast(mask, pred.dtype)
    so = tf.reduce_sum(obs * m)
    ratio = tf.math.divide_no_nan(tf.reduce_sum(pred * m), so)
    return tf.where(so > 0, tf.square(ratio - 1.0), tf.zeros_like(so))


# ---------------------------------------------------------------------------
# constraint 1: large-scale conservation
# ---------------------------------------------------------------------------
def conservation_loss(pred: Dict[str, tf.Tensor], ref: Dict[str, tf.Tensor],
                      mask: Dict[str, tf.Tensor], factor: int,
                      scale: Dict[str, float],
                      min_valid_frac: float = 0.5,
                      multiplicative: Sequence[str] = ("pr",)) -> tf.Tensor:
    """
    The block mean of the downscaled field must match the coarse field.

    Downscaling adds sub-grid structure; it is not licensed to invent
    large-scale information. Aggregating the 0.1 deg output back over a
    GCM-scale block must return what the driving model said.

    `ref` is the coarse field the output is held to. During training with
    observed targets it is the OBSERVED block mean, so the term acts as an
    explicit re-weighting: it forbids the network from buying sub-grid detail
    with large-scale error, which an all-cells loss would happily allow. It
    does NOT inject new information at training time, and this module does not
    pretend otherwise - the hard guarantee that the product carries the GCM's
    climate-change signal is enforced at inference by
    piml.network.enforce_conservation, not here.

    Precipitation is compared as a ratio rather than a difference: rainfall
    errors are proportional, and an absolute penalty would ignore a factor-of-
    three error in a dry block while punishing a 10% error in a wet one.
    """
    total = tf.constant(0.0, dtype=tf.float32)
    for v, p in pred.items():
        if v not in ref:
            continue
        pb, frac = masked_block_mean(p, mask[v], factor)
        rb, _ = masked_block_mean(ref[v], mask[v], factor)
        keep = tf.cast(frac >= min_valid_frac, p.dtype)
        if v in multiplicative:
            d = tf.math.log1p(tf.nn.relu(pb)) - tf.math.log1p(tf.nn.relu(rb))
        else:
            d = (pb - rb) / scale[v]
        total += masked_mean(tf.square(d), keep)
    return total


# ---------------------------------------------------------------------------
# constraint 2: lapse rate on sub-grid elevation
# ---------------------------------------------------------------------------
def lapse_rate_loss(pred: Dict[str, tf.Tensor], elev_anom: tf.Tensor,
                    mask: Dict[str, tf.Tensor], factor: int,
                    variables: Sequence[str] = ("tas", "tasmax"),
                    gamma: float = GAMMA_STD,
                    relief_scale_m: float = 25.0) -> tf.Tensor:
    """
    Temperature must fall with sub-grid height at about the WRF lapse rate.

    WRF's real.exe extrapolates a coarse temperature field onto finer
    topography with the standard-atmosphere rate, -6.5 K/km. The same
    relation is what a downscaler must reproduce:

        T_fine - T_block  ~  -gamma * (h_fine - h_block)

    Imposed on the SLOPE of that relation across a patch, not cell by cell.
    A per-cell penalty would forbid the departures that are real physics -
    valley inversions, humid days where the effective rate is closer to
    -4 K/km, cold-air pooling - and a network punished for them learns a
    smooth, lifeless field. Constraining the regression slope leaves the
    day-to-day structure free while fixing the systematic sensitivity, which
    is the part that decides whether a 2000 m ridge is cold enough in 2090.

    `tasmin` is excluded by default and this is deliberate: nocturnal
    inversions genuinely reverse the sign of this relation in valleys, so
    imposing -6.5 K/km on daily minima would enforce the wrong physics
    exactly where the terrain matters most.

    Each patch's penalty is weighted by its relief, sxx / (sxx + n * s0^2)
    with s0 = `relief_scale_m`. A regression slope on a plain with +/-3 m of
    sub-grid relief is noise divided by a small number; penalising it toward
    -6.5 K/km would push the network to fabricate a temperature-height
    correlation where there is no height. The weight is ~1 where the RMS
    anomaly is well above s0 (the mountains, where the constraint is physics)
    and ~0 where it is well below (the deltas, where it would be fiction).
    """
    total = tf.constant(0.0, dtype=tf.float32)
    # Re-centre the anomaly on the SAME blocks the departure is taken over.
    # terrain.build_terrain already returns elev - elev_coarse, so this is a
    # no-op for correctly built statics; it is here so the term cannot be made
    # subtly wrong by a caller passing a raw elevation, which would bias the
    # fitted slope by the block-mean of the predictor instead of failing.
    # A NaN in the anomaly would poison the sums even on cells the mask
    # excludes, because 0 * NaN is NaN, not 0. The DEM has gaps, so this is
    # not hypothetical.
    elev_anom = tf.where(tf.math.is_finite(elev_anom), elev_anom,
                         tf.zeros_like(elev_anom))
    for v in variables:
        if v not in pred:
            continue
        p, m = pred[v], tf.cast(mask[v], pred[v].dtype)
        # Re-centre the anomaly with the SAME mask the departure uses. An
        # earlier version centred it over all cells while the regression ran
        # over observed cells only; on any partially-observed block (every
        # coast, every DEM edge) the two means differ, sxx gains n*abar^2,
        # the fitted slope is attenuated toward zero and the relief weight
        # is inflated exactly where the estimate is wrong. A field at
        # precisely -6.5 K/km scored 0.74 in a half-sea patch - against 1.0
        # for "no lapse at all". The tests used full masks and passed.
        ab, _ = masked_block_mean(elev_anom, m, factor)
        a = (elev_anom - tf.repeat(tf.repeat(ab, factor, axis=1),
                                   factor, axis=2)) * m
        pb, _ = masked_block_mean(p, m, factor)
        dep = p - tf.repeat(tf.repeat(pb, factor, axis=1), factor, axis=2)
        # least-squares slope of dep on a, over valid cells, per sample
        w = m
        sxy = tf.reduce_sum(w * a * dep, axis=[1, 2, 3])
        sxx = tf.reduce_sum(w * a * a, axis=[1, 2, 3])
        slope = tf.math.divide_no_nan(sxy, sxx)
        n_valid = tf.reduce_sum(w, axis=[1, 2, 3])
        relief_w = tf.math.divide_no_nan(
            sxx, sxx + n_valid * (relief_scale_m ** 2))
        total += tf.math.divide_no_nan(
            tf.reduce_sum(tf.square(slope + gamma) * relief_w),
            tf.reduce_sum(relief_w)) / (gamma ** 2)
    return total


# ---------------------------------------------------------------------------
# constraint 3: Clausius-Clapeyron  (NOT ENABLED - see note)
# ---------------------------------------------------------------------------
def clausius_clapeyron_loss(*_args, **_kwargs) -> tf.Tensor:
    """
    Deliberately not implemented yet.

    Clausius-Clapeyron says saturation vapour pressure rises ~7%/K, and
    observed extreme daily rainfall scales with temperature at roughly that
    rate. But it is a statement about the SCALING OF EXTREMES across a
    distribution, not a per-sample relation between today's rain and today's
    temperature - the two are negatively correlated on any given day, because
    wet days are cloudy and cool. A term written per sample would teach the
    network the opposite of the intended physics.

    Doing this correctly means penalising the regression of the high
    quantiles of pr on binned tas across a batch large enough to estimate
    them, which needs a different batch construction than the one used here.
    Left as a stub rather than shipped wrong; the constraint's absence is
    reported honestly instead of being faked.
    """
    raise NotImplementedError(
        "Clausius-Clapeyron scaling is a distributional constraint on "
        "extremes, not a per-sample one; see docstring before enabling")


# ---------------------------------------------------------------------------
def total_loss(pred, obs, mask, ref, elev_anom, factor, scale,
               w_data: float = 1.0, w_cons: float = 0.1,
               w_lapse: float = 0.1, dist: Optional[tuple] = None,
               w_pr_nll: float = 1.0, w_pr_mass: float = 0.0,
               pr_mass_scale: float = 10.0,
               w_pr_budget: float = 0.0) -> Dict[str, tf.Tensor]:
    """Weighted sum, returning every term so each can be logged separately.
    `dist` = (p_wet, alpha): pr is then scored by bgamma_nll, not log1p-MSE."""
    if dist is None:
        ld = data_loss(pred, obs, mask, scale)
    else:
        ld = data_loss({k: v for k, v in pred.items() if k != "pr"}, obs, mask, scale) \
            + w_pr_nll * bgamma_nll(pred["pr"], dist[0], dist[1], obs["pr"], mask["pr"])
        if w_pr_mass > 0:
            ld = ld + w_pr_mass * block_mass_loss(pred["pr"], obs["pr"], mask["pr"],
                                                  factor, pr_mass_scale)
        if w_pr_budget > 0:
            ld = ld + w_pr_budget * budget_loss(pred["pr"], obs["pr"], mask["pr"])
    lc = conservation_loss(pred, ref, mask, factor, scale)
    ll = lapse_rate_loss(pred, elev_anom, mask, factor)
    return {"data": ld, "conservation": lc, "lapse": ll,
            "total": w_data * ld + w_cons * lc + w_lapse * ll}
