"""piml/quantanchor.py (rain-tail A8): quantiles, smoothing identical to raintail.fit_wet_qdm, and the anchoring identity."""
import numpy as np

from piml.quantanchor import log_ratio, smooth_cells, wet_quantiles
from piml.raintail import TAU, apply_wet_qdm, fit_wet_qdm


def _draws(rng, T, N, scale, shape=0.7, p=0.4):
    return np.where(rng.random((T, N)) < p, rng.gamma(shape, scale, (T, N)), 0.0).astype("float32")


def test_fit_wet_qdm_reproduced():
    rng = np.random.default_rng(0)
    hb, wb = 6, 5
    idx = np.array([0, 1, 2, 5, 6, 7, 11, 12, 13, 17, 18, 22, 23, 28])
    T = 3 * 365
    months = (np.arange(T) // 31) % 12
    S = _draws(rng, T, idx.size, 14.0); O = _draws(rng, T, idx.size, 10.0, 0.9)
    for mw in (0.0, 0.05):
        lf, out = fit_wet_qdm(S, O, months, idx, (hb, wb), 2.0, min_weight=mw)
        r = log_ratio(wet_quantiles(O, months), wet_quantiles(S, months))
        lf2, out2 = smooth_cells(r, idx, (hb, wb), 2.0, mw)
        assert np.array_equal(out, out2)
        np.testing.assert_allclose(lf2, lf, atol=1e-6)


def test_anchor_moves_gcm_draw_to_reference_quantiles():
    rng = np.random.default_rng(1)
    T = 60 * 365
    months = (np.arange(T) // 31) % 12
    ref = _draws(rng, T, 3, 10.0, 0.9); gcm = _draws(rng, T, 3, 16.0, 0.6)
    g = log_ratio(wet_quantiles(ref, months), wet_quantiles(gcm, months))
    assert g.shape == (12, TAU.size, 3)
    X = apply_wet_qdm(gcm, gcm, months, g)             # mean constraint: keep the unadjusted monthly mean
    assert np.array_equal(X >= 1.0, gcm >= 1.0)        # occurrence untouched
    np.testing.assert_allclose(X.mean(0), gcm.mean(0), rtol=1e-3)
    k50, k99 = np.argmin(abs(TAU - 0.5)), np.argmin(abs(TAU - 0.99))

    def shape(D):                                      # tail shape above the wet threshold, mean over months and cells
        Q = wet_quantiles(D, months)
        return float(np.mean((Q[:, k99] - 1) / (Q[:, k50] - 1)))
    assert abs(shape(X) / shape(ref) - 1) < 0.05
    assert abs(shape(gcm) / shape(ref) - 1) > 0.25     # the unadjusted draw is far from the reference shape


def test_missing_quantiles_give_zero_factor():
    months = np.zeros(40, int)
    S = np.zeros((40, 2), "float32"); S[:5, 0] = 7.0
    Q = wet_quantiles(S, months)
    assert np.isnan(Q[0, :, 1]).all() and np.isfinite(Q[0, :, 0]).all()
    assert (log_ratio(Q, Q)[:, :, 1] == 0).all()
