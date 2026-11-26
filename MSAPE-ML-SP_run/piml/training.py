"""
Wiring: patches -> tf.data -> Downscaler.

Three things here are decisions, not plumbing, and each is the kind of
detail that quietly invalidates a downscaling paper if it goes the other way.

1. THE SPLIT IS BY TIME, NEVER BY PATCH. Neighbouring patches on the same day
   share weather; a patch-random split puts the same synoptic situation in
   train and validation and reports a skill the model does not have. Whole
   years are held out instead.

2. NORMALISERS ARE FITTED ON THE TRAINING YEARS ALONE. Fitting them on the
   full record leaks the validation distribution - a small leak, but it is
   exactly the leak that flatters a method on held-out data.

3. NON-FINITE INPUTS ARE FILLED WITH ZERO *AFTER* NORMALISATION, WHICH IS THE
   CHANNEL MEAN, AND FLAGGED. A single NaN anywhere in the input makes every
   gradient in the network NaN, so filling is not optional; filling with the
   mean says "no information here", and the appended validity channel lets
   the network tell a genuine mean from a hole rather than being silently
   lied to.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

from .patches import PatchDataset
from .network import Downscaler
from .batching import PHYS_FROM_AUX, phys_keys, to_physics_batch  # noqa: F401  (re-exported)

logger = logging.getLogger("MSAPE-ML-SP.PIML.training")

TARGETS = ("tas", "tasmax", "tasmin", "pr")


# ---------------------------------------------------------------------------
def split_by_time(dates: pd.DatetimeIndex, val_years: Sequence[int],
                  test_years: Sequence[int] = ()
                  ) -> Dict[str, pd.DatetimeIndex]:
    """Whole-year split. Years absent from the record are reported, not ignored."""
    y = dates.year
    want = set(val_years) | set(test_years)
    missing = sorted(want - set(np.unique(y).tolist()))
    if missing:
        raise ValueError(f"requested hold-out years not in the record: {missing}")
    val = dates[np.isin(y, list(val_years))]
    test = dates[np.isin(y, list(test_years))]
    train = dates[~np.isin(y, list(want))]
    logger.info("split: train %d days (%d-%d), val %d days %s, test %d days %s",
                len(train), train.year.min(), train.year.max(),
                len(val), sorted(set(val.year)), len(test), sorted(set(test.year)))
    return {"train": train, "val": val, "test": test}


# ---------------------------------------------------------------------------
def to_model_batch(X: np.ndarray, Y: np.ndarray, A: np.ndarray,
                   targets: Sequence[str] = TARGETS,
                   aux_channels: Optional[Sequence[str]] = None
                   ) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, np.ndarray]]]:
    """
    (B,C,H,W) channels-first patches -> the channels-last dicts the model takes.

    `ref` for the conservation term is the OBSERVED field itself: the loss
    block-averages whatever it is given, so passing the observations makes the
    term compare block mean of prediction against block mean of observation,
    which is what conservation means during supervised training.
    """
    def cl(a):                       # channels-first -> channels-last
        return np.ascontiguousarray(np.moveaxis(a, 1, -1))

    Xl, Yl, Al = cl(X), cl(Y), cl(A)
    finite = np.isfinite(Xl).all(axis=-1, keepdims=True).astype("float32")
    fields = np.concatenate([np.nan_to_num(Xl, nan=0.0, posinf=0.0, neginf=0.0),
                             finite], axis=-1)

    ia = aux_channels.index("elev_anom") if aux_channels else 0
    ib = aux_channels.index("tas") if aux_channels else 1
    anom = np.nan_to_num(Al[..., ia:ia + 1], nan=0.0)
    base = Al[..., ib:ib + 1]
    base_ok = np.isfinite(base)
    base = np.nan_to_num(base, nan=0.0)

    obs, mask = {}, {}
    for i, v in enumerate(targets):
        o = Yl[..., i:i + 1]
        m = (np.isfinite(o) & (finite > 0) & base_ok).astype("float32")
        obs[v] = np.nan_to_num(o, nan=0.0).astype("float32")
        mask[v] = m
    x = {"fields": fields.astype("float32"),
         "elev_anom": anom.astype("float32"),
         "baseline": base.astype("float32")}
    if aux_channels and "cell_id" in aux_channels:
        # v7 place-and-season index channels (padding cells: index 0, masked)
        for c in ("cell_id", "month"):
            i = aux_channels.index(c)
            x[c] = np.nan_to_num(Al[..., i:i + 1], nan=0.0).astype("float32")
    y = {"obs": obs, "mask": mask, "ref": obs}
    return x, y


def make_physics_dataset_mp(pds: PatchDataset, terrain_path: str, batch_size: int,
                            targets: Sequence[str] = TARGETS, repeat: bool = True,
                            workers: int = 4,
                            hide_from_trunk: Sequence[str] = ()) -> tf.data.Dataset:
    """
    tf.data pipeline fed by `workers` separate PROCESSES (piml.loader_mp).

    Each process owns its shard of the training dates, its own HDF5 lock and
    its own memory; the training process only drains a bounded queue. The
    loader is started lazily on first iteration and terminated when the
    dataset iterator is dropped, so a run never leaves orphans behind.
    """
    from .loader_mp import ProcessLoader, recipe_from, unflatten
    recipe = recipe_from(pds, terrain_path, hide_from_trunk)
    aux = tuple(pds.aux_channels)
    X, Y, A = next(pds.batches(1))
    c = to_physics_batch(X, Y, A, aux, targets, x_channels=tuple(pds.x_channels),
                         hide_from_trunk=hide_from_trunk)[0]["fields"].shape[-1]

    def gen():
        with ProcessLoader(recipe, batch_size, workers, repeat=repeat) as ld:
            for parts in ld:
                yield unflatten(parts, targets, recipe.phys)

    f32 = tf.TensorSpec(shape=(None, None, None, 1), dtype=tf.float32)
    sig = ({"fields": tf.TensorSpec((None, None, None, c), tf.float32),
            "phys": {k: f32 for k in phys_keys(aux)}},
           {k: {v: f32 for v in targets} for k in ("obs", "mask")})
    return tf.data.Dataset.from_generator(gen, output_signature=sig) \
                          .prefetch(tf.data.AUTOTUNE)


def make_physics_dataset(pds: PatchDataset, batch_size: int,
                         targets: Sequence[str] = TARGETS,
                         repeat: bool = True, workers: int = 1,
                         hide_from_trunk: Sequence[str] = ()) -> tf.data.Dataset:
    """
    tf.data pipeline for PhysicsDownscaler.

    `workers > 1` runs that many patch generators IN PARALLEL over disjoint
    slices of the date range and interleaves their batches. The convolutions
    already use every CPU core; what is single-threaded is this loader -
    netCDF reads, slicing and normalising in one Python generator - and on a
    fast CPU the network can end up waiting on it. netCDF and numpy release
    the GIL during their work, so parallel generators overlap for real. The
    date slices are contiguous blocks so each generator still reads whole
    chunks of consecutive days, and they are all inside the TRAINING years:
    the time split is untouched.
    """
    aux = tuple(pds.aux_channels)
    workers = max(1, int(workers))
    if workers == 1:
        shards = [pds]
    else:
        blocks = np.array_split(np.arange(len(pds.dates)), workers)
        shards = []
        for i, b in enumerate(blocks):
            if len(b) == 0:
                continue
            sh = PatchDataset.__new__(PatchDataset)
            sh.__dict__.update(pds.__dict__)          # same sources/statics/normalisers
            sh.dates = pds.dates[b]
            sh.rng = np.random.default_rng(int(getattr(pds, "seed_base", 1000)) + i)  # independent shuffles
            shards.append(sh)

    xch = tuple(pds.x_channels)

    def gen(i):
        for X, Y, A in shards[int(i)].batches(batch_size):
            yield to_physics_batch(X, Y, A, aux, targets, x_channels=xch,
                                   hide_from_trunk=hide_from_trunk)

    X, Y, A = next(pds.batches(1))
    c = to_physics_batch(X, Y, A, aux, targets, x_channels=xch,
                         hide_from_trunk=hide_from_trunk)[0]["fields"].shape[-1]
    f32 = tf.TensorSpec(shape=(None, None, None, 1), dtype=tf.float32)
    sig = ({"fields": tf.TensorSpec((None, None, None, c), tf.float32),
            "phys": {k: f32 for k in phys_keys(aux)}},
           {k: {v: f32 for v in targets} for k in ("obs", "mask")})

    idx = tf.data.Dataset.range(len(shards))
    if repeat:
        idx = idx.repeat()
    ds = idx.interleave(
        lambda i: tf.data.Dataset.from_generator(gen, args=(i,), output_signature=sig),
        cycle_length=len(shards), block_length=1,
        num_parallel_calls=len(shards) if len(shards) > 1 else None,
        deterministic=False)
    return ds.prefetch(tf.data.AUTOTUNE)


def build_physics_model(n_channels: int, ny, coarse_factor: int,
                        targets: Sequence[str] = TARGETS, width: int = 64,
                        w_lapse_prior: float = 0.01, w_bias_l2: float = 0.01,
                        residual_max_K: float = 0.0,
                        learning_rate: float = 1e-3,
                        m_range: Tuple[float, float] = (0.2, 3.0),
                        pr_likelihood: str = "log_mse", w_pr_nll: float = 1.0,
                        w_pr_mass: float = 0.0, lr_decay_steps: Optional[int] = None,
                        w_pr_budget: float = 0.0, use_kuo: bool = False,
                        place_season: Optional[dict] = None, w_pr_tail: float = 0.0, pr_tail_q=None, pr_tail_stopgrad=False):
    from .physics_core import PhysicsDownscaler
    m = PhysicsDownscaler(n_channels=n_channels, coarse_factor=coarse_factor,
                          scale=loss_scales(ny, targets), width=width,
                          w_lapse_prior=w_lapse_prior, w_bias_l2=w_bias_l2,
                          residual_max_K=residual_max_K, m_range=tuple(m_range),
                          pr_likelihood=pr_likelihood, w_pr_nll=w_pr_nll,
                          w_pr_mass=w_pr_mass, pr_mass_scale=_pr_raw_std(ny, targets),
                          w_pr_budget=w_pr_budget, use_kuo=use_kuo,
                          place_season=place_season, w_pr_tail=w_pr_tail, pr_tail_q=pr_tail_q, pr_tail_stopgrad=pr_tail_stopgrad)
    m.compile(optimizer=tf.keras.optimizers.Adam(_lr(learning_rate, lr_decay_steps)))
    return m


def make_dataset(pds: PatchDataset, batch_size: int,
                 targets: Sequence[str] = TARGETS,
                 n_channels: Optional[int] = None,
                 repeat: bool = True) -> tf.data.Dataset:
    """
    tf.data wrapper around PatchDataset.batches, prefetched.

    `repeat=False` for validation: Keras keeps one validation iterator across
    epochs, so a repeating validation set scores a DIFFERENT random slice of
    patches every epoch and the curve is not comparable epoch to epoch.
    """
    aux = tuple(pds.aux_channels)

    def gen():
        for X, Y, A in pds.batches(batch_size):
            yield to_model_batch(X, Y, A, targets, aux)

    c = n_channels if n_channels is not None else _probe_channels(pds, targets)
    f32 = tf.TensorSpec(shape=(None, None, None, 1), dtype=tf.float32)
    sig = ({"fields": tf.TensorSpec((None, None, None, c), tf.float32),
            "elev_anom": f32, "baseline": f32,
            **({"cell_id": f32, "month": f32} if "cell_id" in aux else {})},
           {k: {v: f32 for v in targets} for k in ("obs", "mask", "ref")})
    # .repeat(): Keras iterates one tf.data pipeline continuously across
    # epochs and stops with "ran out of data" when it is exhausted. One pass
    # over patches x days is ~7 500 batches at the default config, against
    # 400 steps x 40 epochs = 16 000 requested; without repeat the run would
    # silently end at epoch ~19 with a clean exit code. The generator is
    # re-created on each repeat, and PatchDataset's RNG advances, so each
    # pass is a fresh shuffle rather than the same order replayed.
    ds = tf.data.Dataset.from_generator(gen, output_signature=sig)
    if repeat:
        ds = ds.repeat()
    return ds.prefetch(tf.data.AUTOTUNE)


def _probe_channels(pds: PatchDataset, targets) -> int:
    X, Y, A = next(pds.batches(1))
    return to_model_batch(X, Y, A, targets, tuple(pds.aux_channels))[0]["fields"].shape[-1]


# ---------------------------------------------------------------------------
def loss_scales(ny, targets: Sequence[str] = TARGETS) -> Dict[str, float]:
    """
    Per-variable divisors so the four terms contribute comparably.

    Taken from the TRAINING-period standard deviation of each target. pr is
    given 1.0 because its data term is already computed on log1p, where the
    residual is a relative error and a second scaling would double-count.
    """
    out = {}
    for i, v in enumerate(targets):
        out[v] = 1.0 if v == "pr" else float(max(ny.std[i], 1e-3))
    return out


def _pr_raw_std(ny, targets: Sequence[str] = TARGETS) -> float:
    i = list(targets).index("pr")
    sd = ny.raw_std[i] if getattr(ny, "raw_std", None) is not None else ny.std[i]
    return float(max(sd, 1e-3))


def _lr(learning_rate: float, decay_steps: Optional[int]):
    """Constant, or cosine decay to 1 % over the whole run.

    Every constant-rate run so far (Sep 23-25) has its TRAINING loss rising
    again after epoch ~10 (strict_bg 1.54 -> 1.73): Adam at a fixed 1e-3 keeps
    jumping around the minimum and the final weights are not the best the
    model reached. Cosine decay settles it without a validation-based choice
    of epoch (the validation years are also the evaluation years)."""
    if not decay_steps:
        return learning_rate
    return tf.keras.optimizers.schedules.CosineDecay(
        learning_rate, decay_steps=int(decay_steps), alpha=0.01)


def build_model(n_channels: int, ny, coarse_factor: int,
                targets: Sequence[str] = TARGETS, width: int = 64,
                w_cons: float = 0.1, w_lapse: float = 0.1,
                learning_rate: float = 1e-3, pr_likelihood: str = "log_mse",
                w_pr_nll: float = 1.0, w_pr_mass: float = 0.0,
                lr_decay_steps: Optional[int] = None,
                w_pr_budget: float = 0.0,
                place_season: Optional[dict] = None) -> Downscaler:
    i_tas = targets.index("tas")
    i_pr = targets.index("pr")
    # pr_scale is the std of pr in mm/day. ny.std[i_pr] is the std of
    # log1p(pr) (~1), which would make the head emit z ~ 100 for a
    # 100 mm/day day; raw_std is the physical one.
    pr_sd = ny.raw_std[i_pr] if ny.raw_std is not None else ny.std[i_pr]
    m = Downscaler(n_channels=n_channels,
                   mu_tas=float(ny.mean[i_tas]), sd_tas=float(ny.std[i_tas]),
                   pr_scale=float(max(pr_sd, 1e-3)),
                   coarse_factor=coarse_factor, width=width,
                   scale=loss_scales(ny, targets),
                   w_cons=w_cons, w_lapse=w_lapse,
                   pr_likelihood=pr_likelihood, w_pr_nll=w_pr_nll,
                   w_pr_mass=w_pr_mass, w_pr_budget=w_pr_budget,
                   place_season=place_season)
    m.compile(optimizer=tf.keras.optimizers.Adam(_lr(learning_rate, lr_decay_steps)))
    return m


def fit(model: Downscaler, train_ds: tf.data.Dataset,
        val_ds: Optional[tf.data.Dataset], epochs: int,
        steps_per_epoch: int, out_dir: str,
        validation_steps: Optional[int] = None):
    """
    Train, checkpointing every epoch and writing the history as JSON.

    Checkpoints are written unconditionally rather than only on improvement:
    a long run on this machine has been killed by disk sleep and by the
    external volume dropping, and "best only" would have left nothing to
    resume from.
    """
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    cbs = [
        tf.keras.callbacks.ModelCheckpoint(
            str(out / "ckpt_epoch{epoch:03d}.weights.h5"),
            save_weights_only=True, save_freq="epoch"),
        tf.keras.callbacks.CSVLogger(str(out / "history.csv"), append=True),
        tf.keras.callbacks.TerminateOnNaN(),
    ]
    h = model.fit(train_ds, epochs=epochs, steps_per_epoch=steps_per_epoch,
                  validation_data=val_ds, validation_steps=validation_steps,
                  callbacks=cbs, verbose=2)
    (out / "history.json").write_text(
        json.dumps({k: [float(x) for x in v] for k, v in h.history.items()},
                   indent=2))
    model.save_weights(str(out / "final.weights.h5"))
    return h
