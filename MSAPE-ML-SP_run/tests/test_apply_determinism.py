"""Nov 20 (TASK_manuscript_fixes item 4): the --deterministic switch of 6_apply/apply_piml.py.

resolve_threads: one thread with --deterministic, an explicit other count is refused, the default is unchanged.
The mechanism itself: a small convolutional model run twice in fresh processes with
tf.config.experimental.enable_op_determinism() and one thread gives bit-identical output.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "6_apply"))
from apply_piml import resolve_threads  # noqa: E402

PROBE = r"""
import sys, numpy as np, tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.experimental.enable_op_determinism()
tf.keras.utils.set_random_seed(0)
x = tf.constant(np.random.default_rng(1).normal(size=(4, 48, 48, 6)).astype("float32"))
m = tf.keras.Sequential([tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu", dilation_rate=2),
                         tf.keras.layers.Conv2D(4, 3, padding="same")])
np.save(sys.argv[1], m(x).numpy())
"""


def test_resolve_threads():
    assert resolve_threads(None, False) is None
    assert resolve_threads(2, False) == 2
    assert resolve_threads(None, True) == 1
    assert resolve_threads(1, True) == 1
    with pytest.raises(ValueError):
        resolve_threads(2, True)


def test_deterministic_forward_bit_identical(tmp_path):
    outs = []
    for i in range(2):
        f = tmp_path / f"o{i}.npy"
        subprocess.run([sys.executable, "-c", PROBE, str(f)], check=True, capture_output=True)
        outs.append(np.load(f))
    assert np.array_equal(outs[0], outs[1])
