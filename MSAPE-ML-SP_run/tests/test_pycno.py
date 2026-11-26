"""Option A (Oct 23): mass-conserving smooth reconstruction of the block-mean part (piml/pycno.py)."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from piml.pycno import block_sum, smooth_rain, smooth_temperature  # noqa: E402

F = 10


def _edge_ratio(x, f=F):
    d = np.abs(np.diff(x, axis=2)); edge = (np.arange(1, x.shape[2]) % f == 0)
    return np.nanmean(d[:, :, edge]) / np.nanmean(d[:, :, ~edge])


def _case(seed=0, T=3, H=40, W=50):
    rng = np.random.default_rng(seed)
    land = np.ones((T, H, W), bool)
    land[:, :12, :15] = False                                     # a sea corner
    land[:, 25:30, 40:50] = False                                 # a lake
    # staircase block means + smooth within-block detail
    stair = np.repeat(np.repeat(rng.normal(0, 2, (T, H // F, W // F)), F, 1), F, 2)
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    detail = 0.5 * np.sin(yy / 3.0)[None] * np.cos(xx / 4.0)[None]
    return land, stair, detail


def test_temperature_keeps_block_means_and_removes_edges():
    land, stair, detail = _case()
    X = np.where(land, 295 + stair + detail, np.nan).astype("float32")
    Y = smooth_temperature(X, land, F)
    w = (np.isfinite(X) & land).astype(float)
    bx = block_sum(np.nan_to_num(X), F) / np.maximum(block_sum(w, F), 1)
    by = block_sum(np.nan_to_num(Y), F) / np.maximum(block_sum(w, F), 1)
    ok = block_sum(w, F) > 0
    assert np.abs(bx - by)[ok].max() < 1e-4                      # block means exact (float32 output)
    assert np.array_equal(np.isfinite(X), np.isfinite(Y))         # mask untouched
    assert _edge_ratio(Y) < 0.4 * _edge_ratio(X)                  # steps gone
    # only a SMOOTH surface was added (the detail is untouched): Y - X has far less curvature than X
    def lap(a):
        a = np.nan_to_num(a); return a[:, 1:-1, 1:-1] * 4 - a[:, :-2, 1:-1] - a[:, 2:, 1:-1] - a[:, 1:-1, :-2] - a[:, 1:-1, 2:]
    assert np.std(lap(Y - X)) < 0.2 * np.std(lap(X))


def test_rain_keeps_block_totals_nonnegative_dry_stays_dry():
    land, stair, detail = _case(seed=1)
    rng = np.random.default_rng(2)
    P = np.exp(stair / 2) * (1 + 0.5 * detail) * (rng.random(stair.shape) < 0.6)   # 40 % dry cells
    P[:, 30:40, :10] = 0.0                                        # a dry block
    P = np.where(land, P, np.nan).astype("float32")
    Q = smooth_rain(P, land, F)
    assert np.array_equal(np.isfinite(P), np.isfinite(Q))
    assert np.nanmin(Q) >= 0
    assert np.array_equal(np.nan_to_num(P) == 0, np.nan_to_num(Q) == 0)       # dry cells stay dry
    sp, sq = block_sum(np.nan_to_num(P), F), block_sum(np.nan_to_num(Q), F)
    assert np.abs(sp - sq).max() < 1e-3 * max(sp.max(), 1)        # block totals exact
    assert _edge_ratio(Q) < 1.2 and _edge_ratio(Q) < _edge_ratio(P)   # no block structure left (1 = none)


def test_constant_field_unchanged():
    land, _, _ = _case()
    X = np.where(land, 300.0, np.nan).astype("float32")
    assert np.allclose(np.nan_to_num(smooth_temperature(X, land, F)), np.nan_to_num(X), atol=1e-4)
    P = np.where(land, 5.0, np.nan).astype("float32")
    assert np.allclose(np.nan_to_num(smooth_rain(P, land, F)), np.nan_to_num(P), atol=1e-4)
