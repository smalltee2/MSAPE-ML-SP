"""
Rain-tail task A5 (= A1 refit + A3 tail adjustment; TASK_rainfix_2026-11-03.md): fit the wet-day amount quantile-delta
factors of piml/raintail.py for one run and write a new run dir that carries them.

    fit_raintail_qdm.py --run physics_strict_resid2_bg_v7i_rd1b --tag rd2
      -> merra2_physics_strict_resid2_bg_v7i_rd2 (seed suffix kept): weights and stamp of the input run (bit-identical
         weights), + raintail_qdm.npz and stamp["pr_tail_qdm"]. evaluate_piml.Arm applies it to pr_stoch.
Training draw: 1981-2009, the frozen source run's σ=2 daily P_out (4_train/refit_raindist.py cache) and the input run's
(p, alpha) at σ=2, the sampler of evaluate_piml.Arm.sample_pr (same truncation), rng default_rng(12345) in 400-day
chunks; CHIRPS = the same cache. Env piml.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "5_evaluate"))
RUNS = Path(__import__("os").environ.get("MSAPE_RUNS", "/Volumes/Output_new/MSAPE-ML-SP/output_msape/piml_runs"))
CACHE = Path(__import__("os").environ.get("MSAPE_SCRATCH", str(Path.home() / "msape_stage"))) / "raindist_cache"
SIGMA_PR = 2.0
log = logging.getLogger("fit_raintail_qdm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--min-weight", type=float, default=0.01, help="extend factors to cells with blur land weight >= this")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(a.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    import evaluate_piml as E
    from scipy.special import gammaincinv
    from piml.physics_core import _blur
    from piml.raintail import TAU, fit_wet_qdm

    src_dir = RUNS / f"merra2_{a.run}"
    st = json.loads((src_dir / "run_stamp.json").read_text())
    rr = st.get("rain_refit") or {}
    frozen = rr.get("source_run", a.run)
    prev = rr.get("tag")
    name = a.run.replace(f"_v7i_{prev}", f"_v7i_{a.tag}", 1) if prev else a.run.replace("_v7i", f"_v7i_{a.tag}", 1)
    dst = RUNS / f"merra2_{name}"
    if (dst / "final.weights.h5").exists() and (dst / "raintail_qdm.npz").exists():
        log.info("done already: %s", dst); return 0
    t0 = time.time()
    c = np.load(CACHE / "common_1981-2009.npz"); idx = c["idx"]; months = c["months"].astype(int)
    P = np.load(CACHE / f"P_{frozen}_1981-2009.npy", mmap_mode="r")
    O = np.load(CACHE / "obs_1981-2009.npy", mmap_mode="r")
    hb, wb = st["place_season"]["grid"]
    arm = E.Arm(a.run, src_dir, int(st["patch"]["coarse_factor"]), 64, tuple(st["static_channels"]))
    core = arm.model.core
    tab = tf.reshape(_blur(tf.reshape(core.ps_dist, [12, hb, wb, 2]), SIGMA_PR), [12, hb * wb, 2]).numpy()[:, idx]
    q, cap = float(arm.pr_trunc["q"]), float(arm.pr_trunc["cap_mm"])
    rng = np.random.default_rng(a.seed)
    S = np.empty(P.shape, "float32")
    for i in range(0, len(P), 400):
        Pi = np.asarray(P[i:i + 400])
        pp, aa = core.det_dist(tf.constant(Pi[..., None]), tf.constant(tab[months[i:i + 400]]))
        pp = np.clip(pp.numpy()[..., 0], 1e-3, 1 - 1e-3); aa = np.maximum(aa.numpy()[..., 0], 1e-3)
        th = np.maximum(Pi, 0.05) / (pp * aa)
        u = rng.random(Pi.shape); x = rng.gamma(aa, th)
        x = np.minimum(x, np.minimum(gammaincinv(aa, q) * th, cap))
        S[i:i + 400] = np.where(u < pp, x, 0.0)
    log.info("%s: training draw %s, wet-day fraction %.4f (CHIRPS %.4f)  (%.0fs)", a.run, S.shape,
             float(np.mean(S[::7] >= 1.0)), float(np.nanmean(np.asarray(O[::7]) >= 1.0)), time.time() - t0)
    lf, idx_out = fit_wet_qdm(S, O, months, idx, (hb, wb), SIGMA_PR, min_weight=a.min_weight)
    log.info("factors on %d cells (%d fitted, %d outside the training mask, blur land weight >= %g)", idx_out.size,
             idx.size, idx_out.size - idx.size, a.min_weight)
    del S
    log.info("factors: log f median by tau 0.5/0.9/0.99/0.999: %s", [round(float(np.median(lf[:, np.argmin(abs(TAU - t))])), 3)
                                                                    for t in (0.5, 0.9, 0.99, 0.999)])
    dst.mkdir(exist_ok=True)
    shutil.copyfile(src_dir / "final.weights.h5", dst / "final.tmp.weights.h5")
    np.savez(dst / "raintail_qdm.npz", lf=lf, idx=idx_out, grid=np.array([hb, wb]), tau=TAU)
    st2 = dict(st)
    st2["created"] = datetime.now().isoformat(timespec="seconds")
    st2["pr_tail_qdm"] = {"file": "raintail_qdm.npz", "approach": "A5 = A1 refit + A3 wet-day amount QDM",
                          "tag": a.tag, "distribution_run": a.run, "distribution_created": st["created"],
                          "frozen_source_run": frozen, "train_years": [1981, 2009], "window_months": 3,
                          "smooth_sigma_cells": SIGMA_PR, "min_land_weight": a.min_weight, "draw_seed": a.seed, "module": "piml/raintail.py",
                          "script": "4_train/fit_raintail_qdm.py"}
    (dst / "run_stamp.json").write_text(json.dumps(st2, indent=2))
    os.replace(dst / "final.tmp.weights.h5", dst / "final.weights.h5")
    log.info("wrote %s (%.0fs)", dst, time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
