"""
Physics tests for the PIML downscaler.

These are ASSERTIONS ABOUT PHYSICS, not smoke tests. Each one states a
relation the implementation must satisfy exactly, and checks it against an
analytic case where the answer is known in closed form. That is the point:
a downscaler that runs to completion and produces plausible-looking fields
is the specific failure this project has already paid for twice, so the
tests are written to fail loudly rather than to pass easily.

Run:  python -m pytest tests/test_piml_physics.py -v
      (or:  python tests/test_piml_physics.py)

The terrain/orographic tests need only numpy+xarray. The network tests need
TensorFlow and are skipped if it is unavailable.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from piml.terrain import (GridSpec, _slope_aspect, _stencil_valid,
                          _terrain_gradient, build_terrain)
from piml.patches import PatchSpec, enumerate_patches
from piml.orographic import orographic_uplift, wind_vector

tf = pytest.importorskip("tensorflow", reason="network tests need TensorFlow")
from piml import losses as L                                    # noqa: E402
from piml.network import (Downscaler, PhysicalHead, _block_mean_np,  # noqa: E402
                          build_trunk, delta_block_targets,
                          enforce_conservation, ordering_violations)
from tensorflow import keras                                    # noqa: E402

R = 6_371_000.0
F = 10                       # coarse factor: 10 x 0.1 deg = 1.0 deg


# ==========================================================================
# terrain
# ==========================================================================
def _plane(lat, lon, dzdx=1e-3, dzdy=2e-3):
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    return ((LON - lon[0]) * np.deg2rad(1.0) * R * np.cos(np.deg2rad(LAT)) * dzdx
            + (LAT - lat.min()) * np.deg2rad(1.0) * R * dzdy)


def test_gradient_matches_analytic_plane():
    lat = np.arange(5.0, 20.0, 0.1); lon = np.arange(95.0, 105.0, 0.1)
    dhdx, dhdy = _terrain_gradient(_plane(lat, lon), GridSpec(lat, lon))
    c = (slice(5, -5), slice(5, -5))
    assert np.isclose(np.nanmean(dhdx[c]), 1e-3, rtol=1e-3)
    assert np.isclose(np.nanmean(dhdy[c]), 2e-3, rtol=2e-2)   # cos(lat) curvature


def test_gradient_is_invariant_to_latitude_ordering():
    """
    The bug this guards: np.gradient differentiates w.r.t. the INDEX, so on a
    north-to-south grid d/d(index) = -d/d(north). Dividing by an unsigned
    spacing flips dh/dy, which - once the wind is dotted into it - turns every
    windward slope into a leeward one. Silent, and it would invert the sign of
    the orographic rainfall pattern across the whole domain.
    """
    lat = np.arange(5.0, 20.0, 0.1); lon = np.arange(95.0, 105.0, 0.1)
    h = _plane(lat, lon)
    c = (slice(5, -5), slice(5, -5))
    _, up = _terrain_gradient(h, GridSpec(lat, lon))
    _, dn = _terrain_gradient(h[::-1], GridSpec(lat[::-1], lon))
    assert np.isclose(np.nanmean(up[c]), np.nanmean(dn[c]), atol=1e-9)


def test_aspect_points_downslope():
    """Terrain rising east and north must FACE west-southwest."""
    lat = np.arange(5.0, 20.0, 0.1); lon = np.arange(95.0, 105.0, 0.1)
    dhdx, dhdy = _terrain_gradient(_plane(lat, lon), GridSpec(lat, lon))
    _, asp_sin, asp_cos = _slope_aspect(dhdx, dhdy)
    c = (slice(5, -5), slice(5, -5))
    assert np.nanmean(asp_cos[c]) < 0        # faces west
    assert np.nanmean(asp_sin[c]) < 0        # faces south


def test_stencil_mask_excludes_the_ring_around_a_dem_hole():
    """
    A centred difference next to a hole reads the fill value, not terrain.
    With the DEM stopping short of the domain's northern edge, the adjacent
    row would otherwise carry an invented ~2 km escarpment - finite, and
    entirely plausible on a map.
    """
    cov = np.ones((100, 100), bool); cov[50:55, 50:55] = False
    ok = _stencil_valid(cov)
    assert (~ok[1:-1, 1:-1]).sum() == 49          # 5x5 hole -> 7x7 invalid


# ==========================================================================
# orographic forcing
# ==========================================================================
def _wind_case(u_mon=3.0, v_mon=0.0, n_months=3):
    days = pd.date_range("2001-01-01", periods=90, freq="D")
    mons = pd.to_datetime([f"2001-{m:02d}-16 12:00" for m in range(1, n_months + 1)])
    ny, nx = 6, 5
    rng = np.random.default_rng(0)
    co = {"lat": np.arange(ny) * 1.0, "lon": np.arange(nx) * 1.0}
    spd = xr.DataArray(rng.uniform(1, 9, (len(days), ny, nx)),
                       dims=("time", "lat", "lon"), coords={"time": days, **co})
    um = xr.DataArray(np.full((n_months, ny, nx), u_mon), dims=("time", "lat", "lon"),
                      coords={"time": mons, **co})
    vm = xr.DataArray(np.full((n_months, ny, nx), v_mon), dims=("time", "lat", "lon"),
                      coords={"time": mons, **co})
    return spd, um, vm


def test_route_a_keeps_daily_speed_and_monthly_direction():
    spd, um, vm = _wind_case()
    u, v, s = wind_vector(spd, um, vm)
    assert np.allclose(u, spd.values)          # pure westerly: all speed in u
    assert np.allclose(v, 0.0)
    exp = 3.0 / np.nanmean(spd.values[:31], axis=0)
    assert np.isclose(np.nanmean(s[0]), np.nanmean(np.clip(exp, 0, 1)), rtol=1e-6)


def test_uplift_sign_is_positive_on_the_windward_face():
    spd, um, vm = _wind_case()
    u, v, _ = wind_vector(spd, um, vm)
    ny, nx = u.shape[1:]
    up = orographic_uplift(u, v, np.full((ny, nx), 1e-3), np.zeros((ny, nx)))
    lee = orographic_uplift(u, v, np.full((ny, nx), -1e-3), np.zeros((ny, nx)))
    assert up.mean() > 0 and lee.mean() < 0
    assert np.allclose(up, spd.values * 1e-3)


def test_missing_month_raises_instead_of_nearest_matching():
    """
    sel(method='nearest') would hand January's monsoon direction to a
    February day and still return a plausible field. Fail loudly instead.
    """
    spd, um, vm = _wind_case()
    with pytest.raises(ValueError, match="does not cover"):
        wind_vector(spd, um.isel(time=slice(0, 1)), vm.isel(time=slice(0, 1)))


# ==========================================================================
# hard constraints
# ==========================================================================
def test_ordering_and_positivity_are_unrepresentable_violations():
    """
    Not "rarely violated" - structurally impossible. Checked against large
    random activations, which is where a soft penalty would break down.
    """
    head = PhysicalHead(25.0, 3.0, 5.0)
    for scale in (1.0, 10.0, 100.0):
        p = {k: v.numpy() for k, v in
             head(tf.random.normal((4, 20, 20, 32)) * scale).items()}
        assert ordering_violations(p) == {"tasmax<tas": 0.0, "tasmin>tas": 0.0,
                                          "pr<0": 0.0}


def test_receptive_field_is_local_by_construction():
    """
    Downscaling is a local operator. A field wider than a few GCM blocks lets
    the network reach for distant information that will not generalise to a
    future climate, so the size is measured rather than assumed.
    """
    trunk = build_trunk(4, width=8)
    x = tf.zeros((1, 81, 81, 4))
    with tf.GradientTape() as t:
        t.watch(x)
        s = tf.reduce_sum(trunk(x)[0, 40, 40, :])
    nz = np.argwhere(np.abs(t.gradient(s, x).numpy()[0, :, :, 0]) > 0)
    assert np.ptp(nz[:, 0]) + 1 == 35 and np.ptp(nz[:, 1]) + 1 == 35


# ==========================================================================
# physics loss terms
# ==========================================================================
def test_masked_mean_of_an_empty_mask_is_zero_not_nan():
    """An all-sea patch must not put NaN into every gradient in the network."""
    x = tf.constant(np.random.randn(2, 10, 10, 1), tf.float32)
    r = L.masked_mean(tf.square(x), tf.zeros((2, 10, 10, 1))).numpy()
    assert np.isfinite(r) and r == 0.0


def test_conservation_is_zero_iff_block_means_agree():
    p = tf.constant(np.random.randn(4, 40, 40, 1) * 2 + 25, tf.float32)
    m = tf.ones((4, 40, 40, 1))
    ref = tf.constant(np.repeat(np.repeat(
        L.block_mean(p, F).numpy(), F, 1), F, 2), tf.float32)
    assert L.conservation_loss({"t": p}, {"t": ref}, {"t": m}, F,
                               {"t": 3.0}).numpy() < 1e-9
    off = L.conservation_loss({"t": p}, {"t": ref + 1.0}, {"t": m}, F,
                              {"t": 3.0}).numpy()
    assert np.isclose(off, (1.0 / 3.0) ** 2, rtol=1e-3)


def _anom(n=4, h=40, w=40):
    a = np.random.uniform(-500, 500, (n, h, w, 1)).astype("float32")
    return a - np.repeat(np.repeat(
        L.block_mean(tf.constant(a), F).numpy(), F, 1), F, 2)


@pytest.mark.parametrize("rate,expected", [(-L.GAMMA_STD, 0.0),
                                           (0.0, 1.0),
                                           (+L.GAMMA_STD, 4.0)])
def test_lapse_term_is_exact_on_analytic_profiles(rate, expected):
    """
    Zero for a field at exactly -6.5 K/km; 1.0 for no lapse at all; 4.0 for a
    fully inverted one. Closed form, because the penalty is (slope+gamma)^2
    normalised by gamma^2 - so these three numbers are the definition of the
    term, not a regression baseline.
    """
    a = _anom()
    field = tf.constant(25.0 + rate * a)
    got = L.lapse_rate_loss({"tas": field}, tf.constant(a),
                            {"tas": tf.ones_like(field)}, F,
                            variables=("tas",)).numpy()
    assert np.isclose(got, expected, atol=1e-6)


def test_lapse_term_is_immune_to_an_uncentred_anomaly():
    """The caller must not be able to bias the fitted slope by passing raw
    elevation instead of the block anomaly."""
    a = _anom()
    field = tf.constant(25.0 - L.GAMMA_STD * a)
    shifted = a + 1234.0          # a constant offset per patch
    got = L.lapse_rate_loss({"tas": field}, tf.constant(shifted),
                            {"tas": tf.ones_like(field)}, F,
                            variables=("tas",)).numpy()
    assert got < 1e-6


def test_lapse_term_is_exact_on_a_partially_observed_patch():
    """
    Found in review: re-centring the anomaly over ALL cells while regressing
    over OBSERVED cells attenuated the slope on every coastal block. A field
    at exactly -6.5 K/km scored 0.74 in a half-sea patch. Must be ~0.
    """
    a = _anom()
    field = tf.constant(25.0 - L.GAMMA_STD * a)
    m = np.ones_like(a); m[:, :, :23] = 0.0      # sea covers 23 of 40 columns
    got = L.lapse_rate_loss({"tas": field}, tf.constant(a),
                            {"tas": tf.constant(m)}, F,
                            variables=("tas",)).numpy()
    assert got < 1e-4, got


def test_bathymetry_is_not_terrain(tmp_path):
    """
    ETOPO carries the sea floor. A coastal cell next to -2000 m of ocean must
    not receive a +750 m elev_anom or a shelf-break gradient.
    """
    lat = np.round(np.arange(5.0, 8.0, 0.1), 3); lon = np.round(np.arange(95.0, 98.0, 0.1), 3)
    dlat = np.round(np.arange(4.9, 8.1, 0.02), 4); dlon = np.round(np.arange(94.9, 98.1, 0.02), 4)
    DL, DO = np.meshgrid(dlat, dlon, indexing="ij")
    dem = np.where(DO < 96.5, -2000.0, 100.0)    # sea west of 96.5E, flat land east
    xr.Dataset({"elevation": (("lat", "lon"), dem)},
               coords={"lat": dlat, "lon": dlon}).to_netcdf(tmp_path / "dem.nc")
    xr.Dataset({"g": (("lat", "lon"), np.zeros((len(lat), len(lon))))},
               coords={"lat": lat, "lon": lon}).to_netcdf(tmp_path / "grid.nc")
    t = build_terrain(str(tmp_path / "dem.nc"), str(tmp_path / "grid.nc"), coarse_factor=10)
    land = t["land_valid"].values
    cov = t["dem_valid"].values
    assert np.allclose(t["elev"].values[cov & ~land], 0.0)          # sea: 0 m surface
    assert np.allclose(t["land_frac"].values[cov & ~land], 0.0)
    assert np.allclose(t["elev"].values[land], 100.0)               # land: 100 m
    assert np.nanmax(np.abs(t["elev_anom"].values[land])) < 1e-3    # flat land -> no anomaly
    # a mixed block's coarse elevation is the LAND mean, not dragged to 0 by water
    assert np.allclose(t["elev_coarse"].values[land], 100.0)
    # gradient on the coast is 100 m down to a 0 m sea surface, NOT to -2000 m
    g = np.nanmax(np.abs(t["dhdx"].values))
    assert g < 100.0 / (0.1 * 111e3 * 0.99) * 1.01 and g > 0
    assert 0.0 <= np.nanmin(t["land_frac"].values) <= np.nanmax(t["land_frac"].values) <= 1.0


def test_patch_origins_reach_the_far_edge():
    """A 206-row grid, size 60, stride 30: rows 180-205 must be in a patch."""
    valid = np.ones((206, 181), bool)
    o = enumerate_patches(valid, PatchSpec(size=60, stride=30, coarse_factor=10,
                                           min_valid_frac=0.5))
    assert max(i for i, _ in o) + 60 == 200 or max(i for i, _ in o) >= 140
    assert max(i for i, _ in o) == 140          # 140 + 60 = 200 >= 206 - 10
    assert max(j for _, j in o) == 120          # 120 + 60 = 180 >= 181 - 10


def test_full_coverage_puts_every_valid_cell_in_a_patch():
    """Oct 25 audit: a narrow land strip (like the Thai peninsula) under min_valid_frac 0.5 is in no patch;
    full_coverage must add block-aligned patches until it is, and leave the regular patches unchanged."""
    valid = np.zeros((206, 181), bool)
    valid[100:200, 0:180] = True                     # big landmass: regular patches
    valid[5:60, 100:108] = True                      # narrow peninsula, ~8 % of any patch
    spec = dict(size=60, stride=30, coarse_factor=10, min_valid_frac=0.5)
    base = enumerate_patches(valid, PatchSpec(**spec))
    full = enumerate_patches(valid, PatchSpec(**spec, full_coverage=True))
    def covered(o):
        c = np.zeros_like(valid)
        for i0, j0 in o:
            c[i0:i0 + 60, j0:j0 + 60] = True
        return c
    assert (valid & ~covered(base))[5:60].sum() > 0  # the strip is missed without the option
    assert not (valid & ~covered(full)).any()        # and fully covered with it
    assert full[:len(base)] == base                  # regular patches kept, in order
    assert all(i % 10 == 0 and j % 10 == 0 for i, j in full)


# ==========================================================================
# inference-time guarantee
# ==========================================================================
def test_enforce_conservation_hits_the_target_block_mean_exactly():
    """
    The training penalty leaves a residual; the projection product cannot.
    If the block mean drifts from the GCM's, the signal-preservation test
    measures the drift instead of the method.
    """
    rng = np.random.default_rng(0)
    pr = np.abs(rng.gamma(2, 2, (4, 40, 40, 1))).astype("float32")
    tas = (25 + rng.normal(size=(4, 40, 40, 1))).astype("float32")
    tgt = {"pr": np.full((4, 4, 4, 1), 6.0, "float32"),
           "tas": np.full((4, 4, 4, 1), 20.0, "float32")}
    adj, diag = enforce_conservation({"pr": pr, "tas": tas}, tgt, F)
    assert np.allclose(_block_mean_np(adj["pr"], F), 6.0, atol=1e-4)
    assert np.allclose(_block_mean_np(adj["tas"], F), 20.0, atol=1e-4)
    assert adj["pr"].min() >= 0.0          # multiplicative keeps rain positive
    assert diag["pr"]["blocks_capped_frac"] == 0.0


def test_enforce_conservation_ignores_sea_cells_and_reports_caps():
    """
    The network is unconstrained over the sea. Averaging its sea output into
    a coastal block would push that garbage onto land; and a dry-predicted /
    wet-driver block must surface as a capped ratio, not a 1e4 multiplier.
    """
    rng = np.random.default_rng(1)
    tas = (25 + rng.normal(size=(2, 20, 20, 1))).astype("float32")
    tas[:, :, :10] = 300.0                       # absurd values over "sea"
    valid = np.ones_like(tas, bool); valid[:, :, :10] = False
    tgt = {"tas": np.full((2, 2, 2, 1), 20.0, "float32")}
    adj, _ = enforce_conservation({"tas": tas}, tgt, F, valid=valid)
    land = _block_mean_np(np.where(valid, adj["tas"], np.nan), F)
    assert np.isnan(land[:, :, 0]).all()          # all-sea blocks: nothing to hold
    assert np.allclose(land[:, :, 1], 20.0, atol=1e-3)   # land blocks hit target
    pr = np.full((2, 20, 20, 1), 0.001, "float32")
    adj, diag = enforce_conservation({"pr": pr}, {"pr": np.full((2, 2, 2, 1), 8.0, "float32")}, F)
    assert diag["pr"]["blocks_capped_frac"] == 1.0
    assert adj["pr"].max() <= 0.001 * 5.0 + 1e-6


def test_delta_targets_carry_the_change_not_the_level():
    """A GCM 3 K too warm in the historical period must not hand that bias
    to the projection; only its +2 K change should pass through."""
    mh = {"tas": np.full((1, 2, 2, 1), 25.0), "pr": np.full((1, 2, 2, 1), 5.0)}
    gh = {"tas": np.full((1, 2, 2, 1), 28.0), "pr": np.full((1, 2, 2, 1), 3.0)}
    gs = {"tas": np.full((1, 2, 2, 1), 30.0), "pr": np.full((1, 2, 2, 1), 3.6)}
    t = delta_block_targets(mh, gh, gs)
    assert np.allclose(t["tas"], 27.0)           # 25 + (30-28), not 30
    assert np.allclose(t["pr"], 6.0)             # 5 * (3.6/3), not 3.6


# ==========================================================================
# end to end
# ==========================================================================
def test_training_reduces_loss_and_never_breaks_the_hard_constraints():
    """
    Truth obeys the WRF lapse rate exactly; a quarter of every patch is
    masked out, as sea would be. Checks the loss falls, stays finite through
    the masked cells, and that ordering still holds after the weights have
    moved.

    Deterministic: op determinism on, all seeds fixed, and the loss is judged
    on one fixed batch scored before and after training. (train_step returns
    the running mean since compile, so its first and last values are not
    comparable; that comparison failed about 1 run in 4.)
    """
    keras.utils.set_random_seed(0)
    tf.config.experimental.enable_op_determinism()
    B, H, W = 8, 40, 40

    def synth(n):
        a = _anom(n, H, W)
        coarse = np.random.normal(25, 2, (n, H // F, W // F, 1)).astype("float32")
        base = np.repeat(np.repeat(coarse, F, 1), F, 2)
        tas = base - L.GAMMA_STD * a + np.random.normal(0, .3, a.shape).astype("float32")
        obs = {"tas": tas,
               "tasmax": tas + np.abs(np.random.normal(6, 2, a.shape)).astype("float32"),
               "tasmin": tas - np.abs(np.random.normal(5, 1.5, a.shape)).astype("float32"),
               "pr": np.maximum(np.random.gamma(1.5, 3, a.shape).astype("float32")
                                * (1 + a / 2000.), 0)}
        mask, ref = {}, {}
        for k, v in obs.items():
            m = np.ones_like(v); m[:, :20, :20] = 0.0          # a sea quadrant
            obs[k] = (v * m).astype("float32"); mask[k] = m
            bm = L.block_mean(tf.constant(obs[k]), F).numpy()
            bd = np.maximum(L.block_mean(tf.constant(m), F).numpy(), 1e-6)
            ref[k] = np.repeat(np.repeat(bm / bd, F, 1), F, 2)
        fields = np.concatenate([base, a / 500.], -1).astype("float32")
        return ({"fields": fields, "elev_anom": a, "baseline": base},
                {"obs": obs, "mask": mask, "ref": ref})

    model = Downscaler(n_channels=2, mu_tas=25.0, sd_tas=3.0, pr_scale=5.0,
                       coarse_factor=F, width=32,
                       scale={"tas": 3., "tasmax": 3., "tasmin": 3., "pr": 1.})
    model.compile(optimizer=keras.optimizers.Adam(3e-3))

    def tensors(x, y):
        return ({k: tf.constant(v) for k, v in x.items()},
                {k: {kk: tf.constant(vv) for kk, vv in v.items()}
                 for k, v in y.items()})

    def fixed_loss(xe, ye):
        return float(model._terms(model(xe, training=False), xe, ye)["total"])

    xe, ye = tensors(*synth(B))                  # fixed evaluation batch
    before = fixed_loss(xe, ye)
    for step in range(60):
        out = model.train_step(tensors(*synth(B)))
        assert np.isfinite(float(out["total"])), f"non-finite loss at step {step}"
    after = fixed_loss(xe, ye)
    assert np.isfinite(before) and np.isfinite(after)
    assert after < before, f"fixed-batch loss did not fall: {before:.4f} -> {after:.4f}"

    xv, _ = synth(4)
    pred = {k: v.numpy() for k, v in
            model({k: tf.constant(v) for k, v in xv.items()}).items()}
    assert ordering_violations(pred) == {"tasmax<tas": 0.0, "tasmin>tas": 0.0,
                                         "pr<0": 0.0}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "--tb=short"]))
