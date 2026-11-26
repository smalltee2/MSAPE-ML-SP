"""
Rain-tail task A8 (rd8, Nov 15): reference wet-day amount quantiles of a run's own MERRA-2-driven training draw, for the
quantile anchoring of GCM-driven draws (piml/quantanchor.py, 6_apply/fit_quantile_anchor.py).

    fit_raintail_refq.py --run physics_strict_resid2_bg_v7i_rd7_s1
      -> merra2_<run>/raintail_refq.npz : Qm (12, len(TAU), N) on the training cells idx, + CHIRPS Qo

The draw is the one 4_train/fit_raintail_qdm.py fitted the run's QDM factors on (same cache, sampler, seed, chunks; the
block below repeats that script's draw). CHECK, the script stops if it fails: log(Qo / Qm) smoothed as there must
reproduce the run's stored raintail_qdm.npz factors, which shows the draw is the same one. Nothing in the run dir is
changed; one file is added. Env piml.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "5_evaluate"))
RUNS = Path(__import__("os").environ.get("MSAPE_RUNS", "/Volumes/Output_new/MSAPE-ML-SP/output_msape/piml_runs"))
CACHE = Path(__import__("os").environ.get("MSAPE_SCRATCH", str(Path.home() / "msape_stage"))) / "raindist_cache"
log = logging.getLogger("fit_raintail_refq")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    d = RUNS / f"merra2_{a.run}"
    st = json.loads((d / "run_stamp.json").read_text())
    tq = st.get("pr_tail_qdm")
    if not tq:
        raise SystemExit(f"!! {a.run}: no pr_tail_qdm in run_stamp.json")
    out = d / "raintail_refq.npz"
    if out.exists():
        with np.load(out) as z:
            if str(z["run_created"]) == st["created"]:
                log.info("done already: %s", out); return 0
        raise SystemExit(f"!! {out} exists for another run_created - move it away first")
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(a.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    import evaluate_piml as E
    from scipy.special import gammaincinv
    from piml.physics_core import _blur
    from piml.quantanchor import log_ratio, smooth_cells, wet_quantiles
    from piml.raintail import TAU

    t0 = time.time()
    y0, y1 = tq["train_years"]
    sig = float(tq["smooth_sigma_cells"])
    frozen = tq["frozen_source_run"]
    c = np.load(CACHE / f"common_{y0}-{y1}.npz"); idx = c["idx"]; months = c["months"].astype(int)
    P = np.load(CACHE / f"P_{frozen}_{y0}-{y1}.npy", mmap_mode="r")
    O = np.load(CACHE / f"obs_{y0}-{y1}.npy", mmap_mode="r")
    hb, wb = st["place_season"]["grid"]
    arm = E.Arm(a.run, d, int(st["patch"]["coarse_factor"]), 64, tuple(st["static_channels"]))
    core = arm.model.core
    # ---- the training draw of 4_train/fit_raintail_qdm.py (kept identical on purpose) ----
    tab = tf.reshape(_blur(tf.reshape(core.ps_dist, [12, hb, wb, 2]), sig), [12, hb * wb, 2]).numpy()[:, idx]
    q, cap = float(arm.pr_trunc["q"]), float(arm.pr_trunc["cap_mm"])
    rng = np.random.default_rng(int(tq["draw_seed"]))
    S = np.empty(P.shape, "float32")
    for i in range(0, len(P), 400):
        Pi = np.asarray(P[i:i + 400])
        pp, aa = core.det_dist(tf.constant(Pi[..., None]), tf.constant(tab[months[i:i + 400]]))
        pp = np.clip(pp.numpy()[..., 0], 1e-3, 1 - 1e-3); aa = np.maximum(aa.numpy()[..., 0], 1e-3)
        th = np.maximum(Pi, 0.05) / (pp * aa)
        u = rng.random(Pi.shape); x = rng.gamma(aa, th)
        x = np.minimum(x, np.minimum(gammaincinv(aa, q) * th, cap))
        S[i:i + 400] = np.where(u < pp, x, 0.0)
    # --------------------------------------------------------------------------------------
    log.info("%s: training draw %s (%.0fs)", a.run, S.shape, time.time() - t0)
    Qm = wet_quantiles(S, months); del S
    Qo = wet_quantiles(O, months)
    lf, idx_out = smooth_cells(log_ratio(Qo, Qm), idx, (hb, wb), sig, float(tq["min_land_weight"]))
    with np.load(d / tq["file"]) as z:
        if not np.array_equal(z["idx"], idx_out) or not np.allclose(z["tau"], TAU):
            raise SystemExit(f"!! {a.run}: cells or TAU differ from {tq['file']}")
        dev = float(np.max(np.abs(z["lf"] - lf)))
    log.info("%s: max |log factor - stored raintail_qdm.npz| = %.2e", a.run, dev)
    if dev > 1e-4:
        raise SystemExit(f"!! {a.run}: the regenerated draw does not reproduce the stored QDM factors (max dev {dev:.2e})")
    tmp = d / "raintail_refq.tmp.npz"
    np.savez_compressed(tmp, Qm=Qm, Qo=Qo, idx=idx, grid=np.array([hb, wb]), tau=TAU, years=np.array([y0, y1]),
                        run_created=st["created"], check_max_dev_lf=dev, script="4_train/fit_raintail_refq.py")
    os.replace(tmp, out)
    log.info("wrote %s (%.0fs)", out, time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
