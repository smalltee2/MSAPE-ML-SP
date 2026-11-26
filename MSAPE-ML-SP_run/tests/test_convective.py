"""Kuo convective source: the physics (numpy) and its use in the core."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from piml import convective as C  # noqa: E402
from piml.batching import PHYS_FROM_AUX, phys_keys  # noqa: E402


def test_mfc_convergent_flow_analytic():
    ny = nx = 11; k, q0 = 1e-5, 0.015
    lat = np.linspace(-5, 5, ny); lon = np.linspace(-5, 5, nx)
    X = C.R_EARTH * np.deg2rad(lon)[None, :] * np.ones((ny, 1))
    Y = C.R_EARTH * np.deg2rad(lat)[:, None] * np.ones((1, nx))
    tot, conv, adv = C.mfc(np.full((1, ny, nx), q0), (-k * X)[None], (-k * Y)[None], lat, 1.0, 1.0)
    assert tot[0, 5, 5] == pytest.approx(2 * k * q0, rel=1e-2)       # -div(qV) = 2kq
    assert abs(adv[0, 5, 5]) < 1e-15                                   # uniform q: no advection


def test_kuo_source_gates():
    rho = np.array([1.15]); m = np.array([1e-7])
    assert C.kuo_source(m, rho, np.array([0.6]))[0] == 0.0             # too dry
    assert C.kuo_source(-m, rho, np.array([0.95]))[0] == 0.0           # divergence
    full = C.kuo_source(m, rho, np.array([1.0]))[0]
    assert full == pytest.approx(1.15 * 1000 * 1e-7 * 86400)           # ~9.9 mm/day


def test_block_kuo_is_block_constant():
    rng = np.random.default_rng(0)
    T, H, W, f = 3, 26, 21, 10
    lat = 10 + 0.1 * np.arange(H); lon = 100 + 0.1 * np.arange(W)
    u, v = rng.normal(0, 3, (2, T, H, W)).astype("float32")
    q = np.full((T, H, W), 0.018, "float32"); Tk = np.full((T, H, W), 300.0, "float32")
    p = np.full((T, H, W), 1.0e5, "float32")
    S = C.block_kuo(u, v, q, Tk, p, lat, lon, f)
    assert S.shape == (T, H, W) and (S >= 0).all()
    blk = S[:, :10, :10]
    assert np.allclose(blk, blk[:, :1, :1])
    assert np.allclose(S[:, 25, 20], S[:, 19, 19])                     # edge takes nearest block


def test_phys_keys_optional():
    assert phys_keys(("tas",)) == PHYS_FROM_AUX + ("land",)
    assert phys_keys(("tas", "S_kuo")) == PHYS_FROM_AUX + ("S_kuo", "land")


tf = pytest.importorskip("tensorflow")


def _batch(S_val=4.0, pr_val=0.0):
    B, H, W = 1, 20, 20
    one = np.ones((B, H, W, 1), "float32")
    phys = {"tas": 300 * one, "tasmax": 305 * one, "tasmin": 295 * one, "pr": pr_val * one,
            "huss": 0.018 * one, "psl": 1.0e5 * one, "w_oro": 0 * one, "elev": 100 * one,
            "elev_anom": np.random.default_rng(1).normal(0, 50, (B, H, W, 1)).astype("float32"),
            "S_kuo": S_val * one, "land": one}
    return {"fields": np.random.default_rng(2).normal(size=(B, H, W, 5)).astype("float32"), "phys": phys}


def test_core_kuo_adds_block_rain_where_driver_is_dry():
    from piml.physics_core import PhysicsDownscaler
    m = PhysicsDownscaler(n_channels=5, coarse_factor=10, width=8, pr_likelihood="bgamma", use_kuo=True)
    fields, params = m(_batch(S_val=4.0, pr_val=0.0))
    bm = fields["pr"].numpy()[0, ..., 0].reshape(2, 10, 2, 10).mean((1, 3))
    # driver dry, eps_k starts at 0.5: every block gets 0.5 * 4 mm/day, conserved
    assert np.allclose(bm, 2.0, atol=1e-4)
    assert np.allclose(params["eps_kuo"].numpy(), 0.5)


def test_core_kuo_requires_channel_and_old_models_unchanged():
    from piml.physics_core import PhysicsDownscaler
    x = _batch(); x["phys"].pop("S_kuo")
    m = PhysicsDownscaler(n_channels=5, coarse_factor=10, width=8, use_kuo=True)
    with pytest.raises(KeyError):
        m(x)
    old = PhysicsDownscaler(n_channels=5, coarse_factor=10, width=8)
    old(x)
    assert not any("kuo" in v.path for v in old.weights)


def test_block_kuo_independent_of_latitude_order():
    """A grid stored north-to-south must give the same source as the same
    grid stored south-to-north (signed spacing in mfc)."""
    rng = np.random.default_rng(3)
    H, W, f = 40, 40, 10
    lat = 10 + 0.1 * np.arange(H); lon = 100 + 0.1 * np.arange(W)
    T_ = 3
    u = rng.normal(0, 3, (T_, H, W)); v = rng.normal(0, 3, (T_, H, W))
    q = np.full((T_, H, W), 0.017); T = np.full((T_, H, W), 299.0); p = np.full((T_, H, W), 100500.0)
    S_up = C.block_kuo(u, v, q, T, p, lat, lon, f)
    S_dn = C.block_kuo(u[:, ::-1], v[:, ::-1], q[:, ::-1], T[:, ::-1], p[:, ::-1], lat[::-1], lon, f)[:, ::-1]
    assert np.allclose(S_up, S_dn, atol=1e-6)
    assert S_up.max() > 0
