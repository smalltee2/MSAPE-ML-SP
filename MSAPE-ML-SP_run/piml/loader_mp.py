"""
Multi-PROCESS patch loader.

Why processes and not threads: netCDF reads go through the HDF5 library,
which holds one global lock per process, so threaded readers take turns on
it. A worker process has its own lock, its own file handles and its own
memory; four of them read four chunks at once and the training process
holds only the queue.

Each worker rebuilds its FieldSources / PatchDataset from a plain-data
recipe (paths, spec, dates, normalisers) - open file handles do not cross a
process boundary - and pushes assembled batches through a bounded queue as
tuples of numpy arrays. TensorFlow is never imported in a worker.

The shards are contiguous blocks of the TRAINING dates, so the time split
is untouched; each worker reshuffles its shard on every pass.
"""
from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .batching import TARGETS, phys_keys, to_physics_batch

_END = None


@dataclass
class LoaderRecipe:
    """Everything a worker needs to rebuild the dataset, all picklable."""
    target_files: Dict[str, str]
    predictor_files: Dict[str, str]
    terrain_path: str
    orographic_file: Optional[str]
    spec: dict                          # PatchSpec fields
    dates: pd.DatetimeIndex
    norm_x: Tuple[np.ndarray, np.ndarray, Tuple[int, ...], Optional[np.ndarray]]
    norm_y: Tuple[np.ndarray, np.ndarray, Tuple[int, ...], Optional[np.ndarray]]
    chunk_days: int = 64
    targets: Sequence[str] = TARGETS
    static_channels: Optional[Sequence[str]] = None
    hide_from_trunk: Sequence[str] = ()
    convective_file: Optional[str] = None
    anomaly_file: Optional[str] = None
    phys: Tuple[str, ...] = ()              # phys dict keys, fixed order
    seed_base: int = 1000                   # worker i shuffles with seed_base + i
    place_season: bool = False              # v7 cell/block/month index channels
    driver_sigma: float = 0.0               # v7f blur of the driver channels
    driver_land_only: bool = False          # v7h land-only blur
    driver_orog_file: Optional[str] = None  # v7h driver surface height


def recipe_from(pds, terrain_path: str, hide_from_trunk: Sequence[str] = ()) -> LoaderRecipe:
    src = pds.src
    return LoaderRecipe(
        target_files=dict(src.target_files), predictor_files=dict(src.predictor_files),
        terrain_path=str(terrain_path), orographic_file=src.orographic_file,
        spec={"size": pds.spec.size, "stride": pds.spec.stride,
              "coarse_factor": pds.spec.coarse_factor,
              "min_valid_frac": pds.spec.min_valid_frac,
              "full_coverage": bool(getattr(pds.spec, "full_coverage", False))},   # Oct 25: else workers drop it
        dates=pds.dates,
        norm_x=(pds.nx.mean, pds.nx.std, tuple(pds.nx.log_channels), pds.nx.raw_std),
        norm_y=(pds.ny.mean, pds.ny.std, tuple(pds.ny.log_channels), pds.ny.raw_std),
        chunk_days=pds.chunk_days, static_channels=tuple(src.static_channels),
        hide_from_trunk=tuple(hide_from_trunk),
        convective_file=getattr(src, "convective_file", None),
        anomaly_file=getattr(src, "anomaly_file", None),
        phys=phys_keys(tuple(pds.aux_channels)),
        seed_base=int(getattr(pds, "seed_base", 1000)),
        place_season=bool(getattr(pds, "place_season", False)),
        driver_sigma=float(getattr(pds, "driver_sigma", 0.0)),
        driver_land_only=bool(getattr(pds, "driver_land_only", False)),
        driver_orog_file=getattr(src, "driver_orog_file", None))


def _flatten(x: dict, y: dict, targets, keys) -> tuple:
    return (x["fields"],
            *[x["phys"][k] for k in keys],
            *[y["obs"][v] for v in targets],
            *[y["mask"][v] for v in targets])


def unflatten(parts: tuple, targets=TARGETS, keys=None):
    parts = list(parts)
    fields = parts.pop(0)
    keys = keys or phys_keys(())
    phys = {k: parts.pop(0) for k in keys}
    obs = {v: parts.pop(0) for v in targets}
    mask = {v: parts.pop(0) for v in targets}
    return {"fields": fields, "phys": phys}, {"obs": obs, "mask": mask}


def _worker(recipe: LoaderRecipe, shard: np.ndarray, seed: int, batch_size: int,
            repeat: bool, q: "mp.Queue") -> None:
    import xarray as xr
    from .patches import FieldSources, Normaliser, PatchDataset, PatchSpec
    try:
        ter = xr.open_dataset(recipe.terrain_path)
        src = FieldSources(target_files=recipe.target_files,
                           predictor_files=recipe.predictor_files, terrain=ter,
                           orographic_file=recipe.orographic_file,
                           convective_file=recipe.convective_file,
                           anomaly_file=recipe.anomaly_file,
                           driver_orog_file=recipe.driver_orog_file,
                           **({"static_channels": recipe.static_channels}
                              if recipe.static_channels else {})).open()
        nx = Normaliser(*recipe.norm_x); ny = Normaliser(*recipe.norm_y)
        pds = PatchDataset(src, PatchSpec(**recipe.spec), recipe.dates[shard],
                           nx, ny, chunk_days=recipe.chunk_days, seed=seed,
                           place_season=recipe.place_season, driver_sigma=recipe.driver_sigma,
                           driver_land_only=recipe.driver_land_only)
        aux = tuple(pds.aux_channels)
        while True:
            for X, Y, A in pds.batches(batch_size):
                q.put(_flatten(*to_physics_batch(X, Y, A, aux, recipe.targets,
                                                 x_channels=tuple(pds.x_channels),
                                                 hide_from_trunk=recipe.hide_from_trunk),
                               recipe.targets, recipe.phys))
            if not repeat:
                break
    except Exception as e:                                  # noqa: BLE001
        q.put(("__error__", f"{type(e).__name__}: {e}"))
    finally:
        q.put(_END)


class ProcessLoader:
    """Iterate batches produced by `workers` processes; use as a context manager."""

    def __init__(self, recipe: LoaderRecipe, batch_size: int, workers: int,
                 repeat: bool = True, queue_size: int = 16):
        self.recipe, self.bs = recipe, batch_size
        self.workers = max(1, int(workers))
        self.repeat = repeat
        self.ctx = mp.get_context("spawn")           # what macOS uses; identical on Linux
        self.q = self.ctx.Queue(maxsize=queue_size)
        self.procs: List[mp.Process] = []

    def __enter__(self):
        idx = np.arange(len(self.recipe.dates))
        shards = [s for s in np.array_split(idx, self.workers) if len(s)]
        for i, s in enumerate(shards):
            p = self.ctx.Process(target=_worker,
                                 args=(self.recipe, s, self.recipe.seed_base + i, self.bs, self.repeat, self.q),
                                 daemon=True)
            p.start(); self.procs.append(p)
        return self

    def __iter__(self) -> Iterator[tuple]:
        import queue as _queue
        ended = 0
        while ended < len(self.procs):
            try:
                item = self.q.get(timeout=10)
            except _queue.Empty:
                # A worker that died before reaching its `finally` never
                # sends the end marker; without this check the training
                # process would wait on the queue forever, silently.
                if not any(p.is_alive() for p in self.procs) and self.q.empty():
                    codes = [p.exitcode for p in self.procs]
                    raise RuntimeError(
                        f"all loader workers exited without producing data "
                        f"(exit codes {codes}); see the worker traceback above")
                continue
            if item is _END:
                ended += 1
                continue
            if isinstance(item, tuple) and len(item) == 2 and item[0] == "__error__":
                raise RuntimeError(f"loader worker failed: {item[1]}")
            yield item

    def __exit__(self, *exc):
        for p in self.procs:
            if p.is_alive():
                p.terminate()
        for p in self.procs:
            p.join(timeout=5)
        self.procs.clear()
