"""v7c (option C): weather term of the block corrections from driver anomalies, unit-mean half-range maps,
wet-day probability table. The key property: a shift of the climate level cannot change the corrections."""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from piml.batching import ANOM, PHYS_FROM_AUX, PLACE_SEASON, phys_keys, place_grid, place_ids  # noqa: E402


def _builder():
    spec = importlib.util.spec_from_file_location("bba", os.path.join(ROOT, "3_inputs", "build_block_anomalies.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_anomaly_blind_to_level_shift():
    import pandas as pd
    b = _builder()
    rng = np.random.default_rng(0)
    T = 400
    t = pd.date_range("2000-01-01", periods=T)
    x = (300 + 5 * np.sin(np.arange(T) / 58.0)[:, None, None] + rng.normal(0, 1, (T, 20, 20)))
    def anom(field):
        B = b.block_means(field, 10)
        s = pd.DataFrame(B.reshape(T, -1), index=t)
        rm = s.rolling(b.WINDOW, center=True, min_periods=b.MINP).mean().values.reshape(B.shape)
        return B - rm
    a0, a4 = anom(x), anom(x + 4.0)
    assert np.allclose(a0, a4, atol=1e-9)                       # +4 K everywhere: anomalies identical
    e = b.expand(np.arange(4.0).reshape(1, 2, 2), 10, 26, 21)
    assert e.shape == (1, 26, 21) and e[0, 25, 20] == 3.0 and e[0, 0, 0] == 0.0


def test_keys_order():
    k = phys_keys(("tas", "S_kuo") + ANOM + PLACE_SEASON)
    assert k == PHYS_FROM_AUX + ("S_kuo",) + ANOM + PLACE_SEASON + ("land",)


tf = pytest.importorskip("tensorflow")
F = 10


def _phys(dT=0.0, anom_seed=1, seed=0):
    rng = np.random.default_rng(seed)
    B, H, W = 2, 20, 20
    one = np.ones((B, H, W, 1), "float32")
    tas = 298 + rng.normal(0, 1, (B, H, W, 1)).astype("float32") + dT
    ids = place_ids(H, W, F)
    ph = {"tas": tas, "tasmax": tas + 5, "tasmin": tas - 5,
          "pr": (3 + rng.random((B, H, W, 1))).astype("float32"),
          "huss": 0.015 * one, "psl": 1.008e5 * one,
          "w_oro": rng.normal(0, 0.1, (B, H, W, 1)).astype("float32"),
          "elev": (300 + 200 * rng.random((1, H, W, 1)) * one).astype("float32"),
          "S_kuo": 2.0 * one, "land": one,
          "cell_id": np.repeat(ids[0][None, ..., None], B, 0),
          "block_id": np.repeat(ids[1][None, ..., None], B, 0), "month": 5.0 * one}
    e = ph["elev"]
    bm = e.reshape(B, 2, F, 2, F, 1).mean((2, 4), keepdims=True)
    ph["elev_anom"] = (e.reshape(B, 2, F, 2, F, 1) - bm).reshape(B, H, W, 1).astype("float32")
    ar = np.random.default_rng(anom_seed)
    for k in ANOM:     # block-constant anomaly fields
        blk = ar.normal(0, 1, (B, 2, 1, 2, 1, 1)).astype("float32")
        ph[k] = np.broadcast_to(blk, (B, 2, F, 2, F, 1)).reshape(B, H, W, 1).copy()
    return ph


def _model(flags):
    from piml.physics_core import PhysicsDownscaler
    tf.keras.utils.set_random_seed(1)
    ps = dict(place_grid(20, 20, F), **flags)
    m = PhysicsDownscaler(n_channels=3, coarse_factor=F, pr_likelihood="bgamma", use_kuo=True,
                          place_season=ps, residual_max_K=2.0)
    fields = np.random.default_rng(2).normal(0, 1, (2, 20, 20, 3)).astype("float32")
    m({"fields": fields, "phys": _phys()})
    rng = np.random.default_rng(3)
    for w in m.core.weights:                     # non-trivial tables and weather net
        if any(n in w.path for n in ("ps_block", "ps_cell", "ps_pwet", "anom_b")):
            w.assign(rng.normal(0, 0.5, w.shape).astype("float32"))
    return m, fields


ALL = {"anom_channels": list(ANOM), "hr_unit_mean": True, "pwet_table": True}


def _bm(x):
    return np.asarray(x).reshape(x.shape[0], 2, F, 2, F).mean((2, 4))


def test_level_shift_passes_through_exactly_with_weather_term():
    m, fields = _model(ALL)
    f0, p0 = m({"fields": fields, "phys": _phys(0.0)})
    f4, p4 = m({"fields": fields * 2 - 1, "phys": _phys(4.0)})      # other state, same anomalies
    for k in ("b_T", "b_P", "eps_kuo"):
        assert np.allclose(np.asarray(p0[k]), np.asarray(p4[k])), k
    assert np.allclose(_bm(f4["tas"][..., 0]) - _bm(f0["tas"][..., 0]), 4.0, atol=1e-3)


def test_weather_term_responds_to_anomalies():
    m, fields = _model(ALL)
    _, pa = m({"fields": fields, "phys": _phys(anom_seed=1)})
    _, pb = m({"fields": fields, "phys": _phys(anom_seed=2)})
    assert not np.allclose(np.asarray(pa["b_T"]), np.asarray(pb["b_T"]))
    bt = np.asarray(pa["b_T"])[..., 0]
    assert np.allclose(bt[:, :F, :F], bt[:, :1, :1])            # still block-constant


def test_half_range_maps_keep_block_mean():
    m, fields = _model(ALL)
    _, p1 = m({"fields": fields, "phys": _phys()})
    for w in m.core.weights:
        if "ps_cell" in w.path:
            v = w.numpy(); v[:, 1:3] = 0.0; w.assign(v)                 # maps off, everything else equal
    _, p0 = m({"fields": fields, "phys": _phys()})
    for k in ("f_up", "f_dn"):
        ratio = np.asarray(p1[k])[..., 0] / np.asarray(p0[k])[..., 0]
        assert np.allclose(_bm(ratio), 1.0, atol=1e-4), k
        assert np.abs(ratio - 1).max() > 0.05, k


def test_pwet_table_moves_wet_probability():
    m, fields = _model(ALL)
    _, p1 = m({"fields": fields, "phys": _phys()})
    for w in m.core.weights:
        if "ps_pwet" in w.path:
            w.assign(np.zeros(w.shape, "float32"))
    _, p0 = m({"fields": fields, "phys": _phys()})
    assert not np.allclose(np.asarray(p1["p_wet"]), np.asarray(p0["p_wet"]))


def test_missing_anomaly_channel_refused():
    m, fields = _model(ALL)
    ph = _phys(); ph.pop("a_psl")
    with pytest.raises(KeyError):
        m({"fields": fields, "phys": ph})


def test_v7_dict_builds_no_new_weights():
    from piml.physics_core import PhysicsDownscaler
    m = PhysicsDownscaler(n_channels=3, coarse_factor=F, pr_likelihood="bgamma", use_kuo=True,
                          place_season=place_grid(20, 20, F))
    ph = {k: v for k, v in _phys().items() if k not in ANOM}
    m({"fields": np.zeros((2, 20, 20, 3), "float32"), "phys": ph})
    names = [w.path for w in m.weights]
    assert not any(n in x for x in names for n in ("anom_a", "anom_b", "ps_pwet"))


def test_smooth_blocks_reduce_edge_jumps():
    """Oct 22 option 2: inference-time smooth block reconstruction removes block steps, keeps block means roughly."""
    from piml.physics_core import PhysicsDownscaler
    tf.keras.utils.set_random_seed(1)
    ps = dict(place_grid(40, 40, F), **ALL)
    m = PhysicsDownscaler(n_channels=3, coarse_factor=F, pr_likelihood="bgamma", use_kuo=True,
                          place_season=ps, residual_max_K=2.0)
    B, H, W = 1, 40, 40
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    one = np.ones((B, H, W, 1), "float32")
    tas = (295 + 0.05 * yy + 0.03 * xx)[None, ..., None].astype("float32")        # smooth driver
    ids = place_ids(H, W, F)
    ph = {"tas": tas, "tasmax": tas + 5, "tasmin": tas - 5, "pr": 4.0 * one, "huss": 0.015 * one,
          "psl": 1.008e5 * one, "w_oro": 0.0 * one, "elev": (300 + 5 * yy)[None, ..., None].astype("float32"),
          "S_kuo": 2.0 * one, "land": one, "cell_id": ids[0][None, ..., None], "block_id": ids[1][None, ..., None],
          "month": 5.0 * one}
    e = ph["elev"]; bm = e.reshape(B, 4, F, 4, F, 1).mean((2, 4), keepdims=True)
    ph["elev_anom"] = (e.reshape(B, 4, F, 4, F, 1) - bm).reshape(B, H, W, 1).astype("float32")
    for k in ANOM:
        ph[k] = np.random.default_rng(3).normal(0, 1, (B, 4, 1, 4, 1, 1)).repeat(F, 2).repeat(F, 4).reshape(B, H, W, 1).astype("float32")
    fields = np.zeros((B, H, W, 3), "float32")
    m({"fields": fields, "phys": ph})
    rng = np.random.default_rng(4)
    for w in m.core.weights:
        if any(n in w.path for n in ("ps_block", "anom_b")):
            w.assign(rng.normal(0, 0.5, w.shape).astype("float32"))
    def edge_ratio(x):
        d = np.abs(np.diff(x, axis=1))
        edge = (np.arange(1, W) % F == 0)
        return d[:, edge].mean() / d[:, ~edge].mean()
    t0 = np.asarray(m({"fields": fields, "phys": ph})[0]["tas"])[0, ..., 0]
    m.core.smooth_blocks = True
    t1 = np.asarray(m({"fields": fields, "phys": ph})[0]["tas"])[0, ..., 0]
    assert edge_ratio(t1) < 0.5 * edge_ratio(t0)
    b0 = t0.reshape(4, F, 4, F).mean((1, 3)); b1 = t1.reshape(4, F, 4, F).mean((1, 3))
    # block means move by much less than the step between neighbouring blocks (random tables here are far rougher
    # than trained ones; the real cost is measured on MERRA-2, 5_evaluate/run_eval_v7c_smooth.sh)
    step = np.concatenate([np.abs(np.diff(b0, axis=0)).ravel(), np.abs(np.diff(b0, axis=1)).ravel()]).mean()
    assert np.abs(b1 - b0).mean() < 0.6 * step


def test_v7d_flag_trains_with_smooth_blocks_and_keeps_warming():
    """Oct 23 option B: place_season['smooth_blocks'] switches the core to smooth reconstruction at build time; a +4 K
    uniform warming of the driver still passes through (approximately: block means are no longer exact)."""
    from piml.physics_core import PhysicsDownscaler
    tf.keras.utils.set_random_seed(1)
    ps = dict(place_grid(20, 20, F), **ALL, smooth_blocks=True)
    m = PhysicsDownscaler(n_channels=3, coarse_factor=F, pr_likelihood="bgamma", use_kuo=True,
                          place_season=ps, residual_max_K=2.0)
    assert m.core.smooth_blocks is True
    fields = np.random.default_rng(2).normal(0, 1, (2, 20, 20, 3)).astype("float32")
    m({"fields": fields, "phys": _phys()})
    rng = np.random.default_rng(3)
    for w in m.core.weights:
        if any(n in w.path for n in ("ps_block", "ps_cell", "ps_pwet", "anom_b")):
            w.assign(rng.normal(0, 0.5, w.shape).astype("float32"))
    f0, p0 = m({"fields": fields, "phys": _phys(0.0)})
    f4, p4 = m({"fields": fields, "phys": _phys(4.0)})
    for k in ("b_T", "b_P", "eps_kuo"):
        assert np.allclose(np.asarray(p0[k]), np.asarray(p4[k]), atol=1e-5), k
    d = _bm(f4["tas"][..., 0]) - _bm(f0["tas"][..., 0])
    assert np.abs(d - 4.0).max() < 0.05                       # pass-through within 0.05 K (approximate conservation)
    assert np.isfinite(np.asarray(f4["pr"])).all() and (np.asarray(f4["pr"]) >= 0).all()
