"""
Patch-based spatial sampling for the physics-constrained downscaler.

Why patches rather than per-pixel samples: every physics constraint in this
design is SPATIAL. Conservation is a statement about a block of fine cells
summing to its GCM parent; orographic forcing is a statement about flow
crossing a slope. A per-pixel model - what the previous framework used, for
both the random forest and the "U-Net" (Conv1D over time) - cannot express
either, because it never sees a neighbourhood.

Conventions that the rest of the system depends on:

* Patch size is an exact multiple of `coarse_factor`, so a patch contains a
  whole number of GCM-scale blocks and `coarse_block_mean` needs no padding.
  The conservation loss and the terrain module therefore agree, by
  construction, about where block boundaries are.
* Patch origins are snapped to the block grid for the same reason.
* Samples are drawn day-block by day-block: reading one day at a time from
  compressed NetCDF is I/O-bound, so a chunk of consecutive days is read once
  and every patch in it is served before moving on.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xarray as xr

logger = logging.getLogger("MSAPE-ML-SP.PIML.patches")

TARGETS = ("tas", "tasmax", "tasmin", "pr")


# --------------------------------------------------------------------------
# block aggregation - the operator the conservation constraint is written on
# --------------------------------------------------------------------------
def coarse_block_mean(arr: np.ndarray, factor: int,
                      keep_shape: bool = False) -> np.ndarray:
    """
    Mean over non-overlapping factor x factor blocks of the last two axes.

    Implemented by reshape rather than by a loop so the identical operation
    can be written in Keras for the loss term. `arr` must divide evenly -
    guaranteed by PatchSpec.validate().

    keep_shape=True broadcasts each block mean back over its own cells, which
    is the form needed when comparing fine and coarse fields cell by cell.
    """
    *lead, h, w = arr.shape
    if h % factor or w % factor:
        raise ValueError(f"shape {(h, w)} is not divisible by {factor}")
    r = arr.reshape(*lead, h // factor, factor, w // factor, factor)
    m = np.nanmean(r, axis=(-3, -1))
    if not keep_shape:
        return m
    return np.repeat(np.repeat(m, factor, axis=-2), factor, axis=-1)


@dataclass
class PatchSpec:
    size: int = 60            # 6 coarse blocks at factor 10 -> 6.0 deg
    stride: int = 30          # 50% overlap; raise to reduce correlation
    coarse_factor: int = 10   # MUST match the terrain module
    # Fraction of a patch that must carry observations. Measured trade-off
    # over the MSEA grid (19,983 of 37,286 cells are observed):
    #   0.25 -> 18 patches, 72% of target cells usable
    #   0.50 -> 12 patches, 82%
    #   0.70 -> 10 patches, 92%
    # 0.50 keeps most of the domain while wasting under a fifth of each batch
    # on masked cells.
    min_valid_frac: float = 0.50
    # Oct 25 (audit): with 0.50 the 17 patches leave 9-10 % of land - the southern peninsula, the Mekong delta, coastal
    # Myanmar - in NO training patch; the place-and-season tables there stay exactly 0 and those cells get no bias
    # correction. full_coverage adds block-aligned patches (greedy: most uncovered target cells first) until every
    # target cell lies in at least one patch; the regular patches are kept unchanged.
    full_coverage: bool = False

    def validate(self) -> None:
        if self.size % self.coarse_factor:
            raise ValueError(
                f"patch size {self.size} must be a multiple of coarse_factor "
                f"{self.coarse_factor}, otherwise a patch contains a partial "
                f"GCM block and the conservation constraint is ill-defined")
        if self.stride % self.coarse_factor:
            raise ValueError(
                f"stride {self.stride} must be a multiple of coarse_factor "
                f"{self.coarse_factor} so patch origins stay on block "
                f"boundaries")


def enumerate_patches(valid: np.ndarray, spec: PatchSpec
                      ) -> List[Tuple[int, int]]:
    """Patch origins whose valid (land/target) fraction clears the threshold."""
    spec.validate()
    nlat, nlon = valid.shape

    def origins(n):
        # Stride from 0, PLUS an origin anchored at the far edge (snapped
        # down to a block boundary so every patch still tiles whole coarse
        # blocks). Without the end anchor, a 206-row grid with size 60 and
        # stride 30 stops at origin 120 and rows 180-205 - 22.5 to 25 N, the
        # highest terrain in the domain - are never in any patch.
        o = list(range(0, n - spec.size + 1, spec.stride))
        last = ((n - spec.size) // spec.coarse_factor) * spec.coarse_factor
        if last >= 0 and last not in o:
            o.append(last)
        return o

    out: List[Tuple[int, int]] = []
    for i0 in origins(nlat):
        for j0 in origins(nlon):
            if valid[i0:i0 + spec.size, j0:j0 + spec.size].mean() >= spec.min_valid_frac:
                out.append((i0, j0))
    if spec.full_coverage:
        out += coverage_patches(valid, spec, out)
    return out


def coverage_patches(valid: np.ndarray, spec: PatchSpec, have: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Extra block-aligned origins until every valid cell is inside a patch (greedy, most uncovered cells first)."""
    nlat, nlon = valid.shape; s, f = spec.size, spec.coarse_factor
    valid = valid.copy()
    valid[(nlat // f) * f:, :] = False; valid[:, (nlon // f) * f:] = False   # outside the block-aligned grid (masked anyway)
    cov = np.zeros_like(valid, bool)
    for i0, j0 in have:
        cov[i0:i0 + s, j0:j0 + s] = True
    cand = [(i0, j0) for i0 in range(0, nlat - s + 1, f) for j0 in range(0, nlon - s + 1, f)]
    extra: List[Tuple[int, int]] = []
    while True:
        need = valid & ~cov
        if not need.any():
            return extra
        gain = [need[i0:i0 + s, j0:j0 + s].sum() for i0, j0 in cand]
        k = int(np.argmax(gain))
        if gain[k] == 0:            # cells no block-aligned patch can reach (cannot happen inside the grid)
            raise ValueError(f"full_coverage: {int(need.sum())} valid cells cannot be covered by any patch")
        extra.append(cand[k]); i0, j0 = cand[k]; cov[i0:i0 + s, j0:j0 + s] = True


# --------------------------------------------------------------------------
# field access
# --------------------------------------------------------------------------
@dataclass
class FieldSources:
    """
    Where each channel comes from.

    `targets` are the observed fields the network predicts. `predictors` are
    the GCM fields supplying the large-scale state - already on the 0.1 deg
    grid because preprocessing regrids them there, but carrying only
    large-scale information, which is precisely the point: the network's job
    is to add the sub-grid structure the terrain implies.
    """
    target_files: Dict[str, str]
    predictor_files: Dict[str, str]
    terrain: xr.Dataset
    static_channels: Sequence[str] = (
        "elev", "elev_anom", "elev_subgrid_std", "slope",
        "aspect_sin", "aspect_cos", "land_frac")

    # Orographic forcing, produced by piml.orographic.build_orographic for
    # this member and experiment. It is a PREDICTOR, not a static: w = u.grad(h)
    # changes every day with the flow, and it is the channel that lets the
    # network put more rain on the windward face of a range than on the lee
    # face inside one GCM box. Optional so that a run without wind data still
    # works - and so the ablation "same network, no orographic channel" is a
    # one-line change rather than a separate code path.
    orographic_file: Optional[str] = None
    orographic_channels: Sequence[str] = ("w_oro", "steadiness")

    # Kuo convective source (piml/convective.py, 3_inputs/build_convective.py):
    # a predictor like w_oro - it changes daily with the flow - and a physical
    # input of the core, which adds eps_k * S_kuo to the block rain.
    convective_file: Optional[str] = None

    # v7c: daily block anomalies (a_tas ... a_vas, 3_inputs/build_block_anomalies.py), predictors like
    # S_kuo; the strict/resid arms hide them from the trunk so they reach only the block correction.
    anomaly_file: Optional[str] = None

    # v7h (Oct 25 audit): the driver's own surface height z_drv [m] (3_inputs/build_driver_orog.py), a static physical
    # input of the core: temperature is lapsed from z_drv, not from the DEM's block land mean (the datum gap the
    # block tables had to absorb: r 0.65 with b_T). None = the v7g behaviour.
    driver_orog_file: Optional[str] = None

    _t: Dict[str, xr.DataArray] = field(default_factory=dict, repr=False)
    _p: Dict[str, xr.DataArray] = field(default_factory=dict, repr=False)
    _o: Dict[str, xr.DataArray] = field(default_factory=dict, repr=False)

    @staticmethod
    def _load(path: str, key: str) -> xr.DataArray:
        """
        Open one field and FLOOR its time axis to midnight.

        GCMs stamp a daily mean at 12:00, AgERA5/CHIRPS at 00:00. Selecting
        obs dates out of a 12:00-stamped GCM file raises (or, with a
        reindex, silently returns all-NaN). The same mismatch produced an
        all-NaN predictor column - surfacing as an unrelated sklearn error -
        in an earlier experiment, so normalise once here at load rather than
        relying on every caller to remember.
        """
        ds = xr.open_dataset(path)
        da = ds[key] if key in ds.data_vars else ds[list(ds.data_vars)[0]]
        idx = da.indexes.get("time")
        if idx is not None:
            if isinstance(idx, xr.CFTimeIndex):
                da = da.convert_calendar("standard", align_on="date",
                                         use_cftime=False)
                idx = da.indexes["time"]
            da = da.assign_coords(
                time=pd.DatetimeIndex(pd.to_datetime(idx)).normalize())
        return da

    def open(self) -> "FieldSources":
        for k, f in self.target_files.items():
            self._t[k] = self._load(f, k)
        for k, f in self.predictor_files.items():
            self._p[k] = self._load(f, k)
        if self.orographic_file:
            for k in self.orographic_channels:
                self._o[k] = self._load(self.orographic_file, k)
        if self.convective_file:
            self._o["S_kuo"] = self._load(self.convective_file, "S_kuo")
        if self.anomaly_file:
            from .batching import ANOM
            for k in ANOM:
                self._o[k] = self._load(self.anomaly_file, k)
        return self

    @property
    def predictor_channels(self) -> Tuple[str, ...]:
        """Channel names in the order read_days stacks them."""
        return tuple(self.predictor_files) + tuple(self._o)

    def common_time(self) -> pd.DatetimeIndex:
        idx = None
        for da in (list(self._t.values()) + list(self._p.values())
                   + list(self._o.values())):
            t = pd.DatetimeIndex(pd.to_datetime(da["time"].values)).normalize()
            idx = t if idx is None else idx.intersection(t)
        if idx is None or len(idx) == 0:
            raise ValueError("target and predictor files share no dates - "
                             "check the time axes were normalised")
        return idx

    def read_days(self, dates: pd.DatetimeIndex
                  ) -> Tuple[np.ndarray, np.ndarray]:
        """(predictors, targets) for a block of days, each (T, C, lat, lon)."""
        cols = ([self._p[k].sel(time=dates).values for k in self.predictor_files]
                + [self._o[k].sel(time=dates).values for k in self._o])
        P = np.stack(cols, 1)
        Y = np.stack([self._t[k].sel(time=dates).values for k in self.target_files], 1)
        return P.astype("float32"), Y.astype("float32")

    def static_stack(self) -> np.ndarray:
        return np.stack([self.terrain[c].values for c in self.static_channels],
                        0).astype("float32")

    def target_mask(self, n_probe: int = 30) -> np.ndarray:
        """
        Cells where every target variable is observed.

        Probed over several days rather than one: a single day can be missing
        for reasons unrelated to the land mask, and a mask built from it would
        quietly shrink the training domain.
        """
        m = None
        for da in self._t.values():
            n = min(n_probe, da.sizes["time"])
            ok = np.isfinite(da.isel(time=slice(0, n)).values).any(axis=0)
            m = ok if m is None else (m & ok)
        return m


# --------------------------------------------------------------------------
# normalisation
# --------------------------------------------------------------------------
@dataclass
class Normaliser:
    """
    Per-channel standardisation, fitted on the TRAINING period only.

    Precipitation is handled on a log1p scale before standardising: raw daily
    rainfall is strongly right-skewed, and a network trained on it under MSE
    spends its capacity on a handful of extreme days. log1p is invertible, so
    the conservation constraint can still be evaluated in physical units by
    inverting first - which is why `inverse` exists and why the loss must use
    it rather than comparing standardised values.
    """
    mean: np.ndarray
    std: np.ndarray
    log_channels: Tuple[int, ...] = ()
    raw_std: Optional[np.ndarray] = None    # std BEFORE log1p, physical units

    @staticmethod
    def fit(x: np.ndarray, log_channels: Sequence[int] = ()) -> "Normaliser":
        raw_std = np.nanstd(x.astype("float64"), axis=(0, 2, 3))
        z = x.astype("float64").copy()
        for c in log_channels:
            z[:, c] = np.log1p(np.clip(z[:, c], 0, None))
        m = np.nanmean(z, axis=(0, 2, 3))
        s = np.nanstd(z, axis=(0, 2, 3))
        s = np.where(s < 1e-6, 1.0, s)
        return Normaliser(m.astype("float32"), s.astype("float32"),
                          tuple(log_channels), raw_std.astype("float32"))

    def forward(self, x: np.ndarray) -> np.ndarray:
        z = x.astype("float32").copy()
        for c in self.log_channels:
            z[:, c] = np.log1p(np.clip(z[:, c], 0, None))
        return (z - self.mean[None, :, None, None]) / self.std[None, :, None, None]

    def inverse(self, z: np.ndarray) -> np.ndarray:
        x = z * self.std[None, :, None, None] + self.mean[None, :, None, None]
        for c in self.log_channels:
            x[:, c] = np.expm1(x[:, c])
        return x


# --------------------------------------------------------------------------
# the sampler
# --------------------------------------------------------------------------
class PatchDataset:
    """
    Yields (X, Y) batches of patches.

    X channels: [predictor fields] + [static terrain fields]
    Y channels: tas, tasmax, tasmin, pr   (jointly - the inter-variable
                constraint needs them in one output)

    NaN handling: cells outside the observed land mask stay NaN in Y and are
    excluded by the loss mask rather than filled. Filling them with zeros
    would teach the network that the sea is 0 K.
    """

    def __init__(self, sources: FieldSources, spec: PatchSpec,
                 dates: pd.DatetimeIndex, normaliser_x: Optional[Normaliser] = None,
                 normaliser_y: Optional[Normaliser] = None,
                 chunk_days: int = 64, seed: int = 0, place_season: bool = False,
                 driver_sigma: float = 0.0, driver_land_only: bool = False):
        spec.validate()
        self.driver_sigma = float(driver_sigma or 0.0)   # v7f: blur of the driver channels (batching.smooth_driver)
        # v7h (Oct 25 audit): the blur over land cells only (normalised convolution), no sea air in narrow land
        self.driver_land_only = bool(driver_land_only)
        self._dland = (np.asarray(sources.terrain["land_frac"].values) > 0) if self.driver_land_only else None
        self.src, self.spec, self.dates = sources, spec, dates
        self.chunk_days, self.rng = chunk_days, np.random.default_rng(seed)
        self.static = sources.static_stack()
        # Patch selection must be driven by where the TARGETS exist, not by
        # where the terrain is defined. Elevation is defined over the sea, so
        # filtering on terrain validity alone admits patches that are almost
        # entirely ocean: the first version of this selected patches only 40%
        # of whose cells carried an observation, so most of each batch was
        # masked out of the loss and the effective batch size was a fraction
        # of the nominal one.
        self.target_valid = sources.target_mask()
        valid = np.isfinite(self.static).all(0) & self.target_valid
        self.origins = enumerate_patches(valid, spec)
        if not self.origins:
            raise ValueError("no patch passed min_valid_frac - lower it or "
                             "shrink the patch size")
        self.nx = normaliser_x
        self.ny = normaliser_y
        # Physical-unit companions to the normalised inputs. The physics
        # losses are written in kelvin, metres and mm/day - a lapse rate of
        # -6.5 K/km is a statement about those units and means nothing about
        # a field divided by its own standard deviation - so the quantities
        # the constraints need are carried alongside, unscaled.
        for c in ("elev", "elev_anom", "land_frac"):
            if c not in sources.terrain:
                raise KeyError(f"terrain has no '{c}'; rebuild terrain.nc "
                               "with the current build_terrain()")
        # AUX channel list: every predictor (GCM fields + orographic), then
        # the three physical statics, all in PHYSICAL units and named, so the
        # physics core can look them up by name and nothing depends on
        # column order.
        self.aux_static = np.stack(
            [np.asarray(sources.terrain[c].values, dtype="float32")
             for c in ("elev", "elev_anom", "land_frac")], 0)
        self.aux_channels = (tuple(sources.predictor_channels)
                             + ("elev", "elev_anom", "land_frac"))
        if getattr(sources, "driver_orog_file", None):
            from .batching import smooth_driver
            z = np.asarray(xr.open_dataset(sources.driver_orog_file)["z_drv"].values, dtype="float32")
            if z.shape != self.aux_static.shape[1:] or not np.isfinite(z).all():
                raise ValueError(f"z_drv {z.shape} (finite {np.isfinite(z).all()}) does not fit the grid "
                                 f"{self.aux_static.shape[1:]}: {sources.driver_orog_file}")
            # static, so blurred ONCE here exactly as the driver channels are per batch (inference blurs it with them)
            z = smooth_driver(z[None, None], ("z_drv",), self.driver_sigma, self._dland)[0, 0]
            self.aux_static = np.concatenate([self.aux_static, z[None]], 0)
            self.aux_channels = self.aux_channels + ("z_drv",)
        # v7 place-and-season: cell and block index (static) and the calendar
        # month (per day) appended LAST, so every existing lookup by name is
        # unchanged; the core uses them to index its learned tables.
        self.place_season = bool(place_season)
        if self.place_season:
            from .batching import PLACE_SEASON, place_ids
            nlat, nlon = self.aux_static.shape[1:]
            self.aux_static = np.concatenate(
                [self.aux_static, place_ids(nlat, nlon, spec.coarse_factor)], 0)
            self.aux_channels = self.aux_channels + PLACE_SEASON
        # X = [predictors..., statics...] in this order (see __iter__)
        self.x_channels = (tuple(sources.predictor_channels)
                           + tuple(sources.static_channels))
        pk = list(sources.predictor_files)
        if "tas" not in pk:
            # Not a warning. With no baseline, the adapter masks every
            # cell, the loss is identically zero, and training "converges"
            # with a clean exit code - the exact failure this project keeps
            # re-learning.
            raise ValueError("predictor_files must include 'tas'")
        self.baseline_idx = pk.index("tas")
        logger.info("PatchDataset: %d patches x %d days (chunk=%d)",
                    len(self.origins), len(dates), chunk_days)

    def fit_normalisers(self, n_days: int = 200) -> Tuple[Normaliser, Normaliser]:
        pick = self.dates[np.linspace(0, len(self.dates) - 1,
                                      min(n_days, len(self.dates))).astype(int)]
        P, Y = self.src.read_days(pick)
        if self.driver_sigma:
            from .batching import smooth_driver
            P = smooth_driver(P, self.src.predictor_channels, self.driver_sigma, self._dland)
        npred = P.shape[1]
        S = np.repeat(self.static[None], len(pick), 0)
        X = np.concatenate([P, S], 1)
        pr_x = [i for i, k in enumerate(self.src.predictor_files) if k == "pr"]
        pr_y = [i for i, k in enumerate(self.src.target_files) if k == "pr"]
        self.nx = Normaliser.fit(X, pr_x)
        self.ny = Normaliser.fit(Y, pr_y)
        return self.nx, self.ny

    def __iter__(self) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        order = self.rng.permutation(len(self.dates))
        for c0 in range(0, len(order), self.chunk_days):
            sel = np.sort(order[c0:c0 + self.chunk_days])
            days = self.dates[sel]
            P, Y = self.src.read_days(days)
            if self.driver_sigma:
                from .batching import smooth_driver
                P = smooth_driver(P, self.src.predictor_channels, self.driver_sigma, self._dland)
            S = np.repeat(self.static[None], len(days), 0)
            X = np.concatenate([P, S], 1)
            # AUX carries the two physical fields the constraints need:
            # sub-grid elevation anomaly (m) and the large-scale temperature
            # the head corrects (K). Sliced with the patch so they cannot
            # drift out of alignment with it.
            A = np.concatenate(
                [P, np.repeat(self.aux_static[None], len(days), 0)], 1)
            if self.place_season:
                from .batching import month_channel
                A = np.concatenate([A, month_channel(days.month.values, *A.shape[2:])], 1)
            if self.nx is not None:
                X = self.nx.forward(X)
                # Y is deliberately NOT normalised. The network's head emits
                # physical units by construction (that is what makes the
                # ordering constraint meaningful), the losses standardise
                # internally, and round-tripping precipitation through
                # log1p/expm1 would add ~5e-4 of avoidable error to the
                # targets themselves.
            pairs = [(t, o) for t in range(len(days)) for o in self.origins]
            self.rng.shuffle(pairs)
            s = self.spec.size
            for t, (i0, j0) in pairs:
                yield (X[t, :, i0:i0 + s, j0:j0 + s],
                       Y[t, :, i0:i0 + s, j0:j0 + s],
                       A[t, :, i0:i0 + s, j0:j0 + s])

    def batches(self, batch_size: int = 16
                ) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        b = [[], [], []]
        for parts in self:
            for k, v in enumerate(parts):
                b[k].append(v)
            if len(b[0]) == batch_size:
                yield tuple(np.stack(z) for z in b)
                b = [[], [], []]
        if b[0]:
            yield tuple(np.stack(z) for z in b)
