"""v7 place-and-season tables: indices, block invariance, and that the block-scale
GCM warming passes through the corrections unchanged (no state dependence)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from piml.batching import (PHYS_FROM_AUX, PLACE_SEASON, month_channel,  # noqa: E402
                           phys_keys, place_grid, place_ids)


def test_place_ids_grid():
    ids = place_ids(26, 21, 10)
    g = place_grid(26, 21, 10)
    assert g["grid"] == [20, 20] and g["n_cells"] == 400 and g["n_blocks"] == 4
    cell, block = ids[0, :20, :20], ids[1, :20, :20]
    assert np.array_equal(np.sort(cell.ravel()), np.arange(400))
    assert np.isnan(ids[:, 20:, :]).all() and np.isnan(ids[:, :, 20:]).all()
    for bi in range(2):
        for bj in range(2):
            b = block[bi * 10:(bi + 1) * 10, bj * 10:(bj + 1) * 10]
            assert (b == bi * 2 + bj).all()


def test_month_channel_and_keys():
    m = month_channel(np.array([1, 12]), 3, 4)
    assert m.shape == (2, 1, 3, 4) and m[0].max() == 0 and m[1].min() == 11
    with pytest.raises(ValueError):
        month_channel(np.array([0]), 2, 2)
    assert phys_keys(("tas", "S_kuo") + PLACE_SEASON) == PHYS_FROM_AUX + ("S_kuo",) + PLACE_SEASON + ("land",)


tf = pytest.importorskip("tensorflow")

F = 10
PS = place_grid(20, 20, F)


def _phys(dT=0.0, month=3, seed=0):
    rng = np.random.default_rng(seed)
    B, H, W = 2, 20, 20
    one = np.ones((B, H, W, 1), "float32")
    tas = 298 + rng.normal(0, 1, (B, H, W, 1)).astype("float32") + dT
    ids = place_ids(H, W, F)
    phys = {"tas": tas, "tasmax": tas + 5, "tasmin": tas - 5,
            "pr": (3 + rng.random((B, H, W, 1))).astype("float32"),
            "huss": 0.015 * one, "psl": 1.008e5 * one,
            "w_oro": rng.normal(0, 0.1, (B, H, W, 1)).astype("float32"),
            "elev": (300 + 200 * rng.random((1, H, W, 1)) * one).astype("float32"),
            "S_kuo": 2.0 * one, "land": one,
            "cell_id": np.repeat(ids[0][None, ..., None], B, 0),
            "block_id": np.repeat(ids[1][None, ..., None], B, 0),
            "month": float(month) * one}
    e = phys["elev"]
    bm = e.reshape(B, 2, F, 2, F, 1).mean((2, 4), keepdims=True)
    phys["elev_anom"] = (e.reshape(B, 2, F, 2, F, 1) - bm).reshape(B, H, W, 1).astype("float32")
    return phys


def _model(**kw):
    from piml.physics_core import PhysicsDownscaler
    tf.keras.utils.set_random_seed(1)
    m = PhysicsDownscaler(n_channels=3, coarse_factor=F, pr_likelihood="bgamma",
                          use_kuo=True, place_season=PS, residual_max_K=2.0, **kw)
    fields = np.random.default_rng(2).normal(0, 1, (2, 20, 20, 3)).astype("float32")
    m({"fields": fields, "phys": _phys()})
    # non-trivial tables, so the test is not passed by zeros
    rng = np.random.default_rng(3)
    m.core.ps_block.assign(rng.normal(0, 0.5, m.core.ps_block.shape).astype("float32"))
    m.core.ps_cell.assign(rng.normal(0, 0.5, m.core.ps_cell.shape).astype("float32"))
    return m, fields


def _bm(x):
    B = x.shape[0]
    return np.asarray(x).reshape(B, 2, F, 2, F).mean((2, 4))


def test_core_tables_block_constant_and_no_state_dependence():
    m, fields = _model()
    _, p0 = m({"fields": fields, "phys": _phys(0.0)})
    # different trunk input (another "state"): block corrections identical
    _, p1 = m({"fields": fields * 3 + 1, "phys": _phys(4.0)})
    for k in ("b_T", "b_P", "eps_kuo"):
        a = np.asarray(p0[k])[..., 0]
        assert np.allclose(a, np.asarray(p1[k])[..., 0]), k
        blk = a[:, :F, :F]
        assert np.allclose(blk, blk[:, :1, :1]), k            # constant within a block
    c = np.asarray(p0["c_T"])[..., 0]
    assert np.abs(_bm(c)).max() < 1e-4                         # zero block mean
    assert np.abs(c).max() > 0.05                              # but not zero


def test_core_block_warming_passes_through_exactly():
    m, fields = _model()
    f0, _ = m({"fields": fields, "phys": _phys(0.0)})
    f1, _ = m({"fields": fields, "phys": _phys(4.0)})
    d = _bm(f1["tas"][..., 0]) - _bm(f0["tas"][..., 0])
    assert np.allclose(d, 4.0, atol=1e-3)


def test_core_month_selects_rows_and_rain_conserved():
    m, fields = _model()
    f3, p3 = m({"fields": fields, "phys": _phys(month=3)})
    f7, p7 = m({"fields": fields, "phys": _phys(month=7)})
    assert not np.allclose(np.asarray(p3["b_T"]), np.asarray(p7["b_T"]))
    ph = _phys(month=3)
    Pc = ph["pr"][..., 0] * np.exp(np.asarray(p3["b_P"])[..., 0]) + np.asarray(p3["P_kuo"])[..., 0]
    assert np.allclose(_bm(f3["pr"][..., 0]), _bm(Pc), rtol=1e-4)


def test_core_requires_index_channels():
    m, fields = _model()
    ph = _phys(); ph.pop("month")
    with pytest.raises(KeyError):
        m({"fields": fields, "phys": ph})


def test_cnn_place_season_ordering_and_month():
    from piml.network import Downscaler
    tf.keras.utils.set_random_seed(1)
    m = Downscaler(n_channels=3, mu_tas=298, sd_tas=3, pr_scale=8,
                   coarse_factor=F, pr_likelihood="bgamma", place_season=PS)
    ph = _phys()
    x = {"fields": np.random.default_rng(2).normal(0, 1, (2, 20, 20, 3)).astype("float32"),
         "elev_anom": ph["elev_anom"], "baseline": ph["tas"],
         "cell_id": ph["cell_id"], "month": ph["month"]}
    m(x)
    m.ps_cell.assign(np.random.default_rng(3).normal(0, 0.5, m.ps_cell.shape).astype("float32"))
    o = m(x)
    tas, tx, tn = (np.asarray(o[k]) for k in ("tas", "tasmax", "tasmin"))
    assert (tn <= tas + 1e-5).all() and (tas <= tx + 1e-5).all() and (np.asarray(o["pr"]) >= 0).all()
    x7 = dict(x, month=7.0 * np.ones_like(ph["month"]))
    assert not np.allclose(np.asarray(m(x7)["tas"]), tas)


def test_v5_core_unchanged_without_tables():
    from piml.physics_core import PhysicsDownscaler
    m = PhysicsDownscaler(n_channels=3, coarse_factor=F, pr_likelihood="bgamma", use_kuo=True)
    ph = {k: v for k, v in _phys().items() if k not in PLACE_SEASON}
    m({"fields": np.zeros((2, 20, 20, 3), "float32"), "phys": ph})
    names = [w.path for w in m.weights]
    assert not any("ps_" in n for n in names)
    assert any("block_bias" in n for n in names) and any("kuo_eff" in n for n in names)
