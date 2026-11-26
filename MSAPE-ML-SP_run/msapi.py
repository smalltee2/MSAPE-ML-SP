#!/usr/bin/env python3
"""
MSAPE-ML-SP physics-core downscaler - entry point of the run-only package.

The stages are run by the scripts in run/ (see README.md); this entry point is what they call for the steps that
take a namelist:

    ./msape preprocess [--config config/generated/namelist_preprocess_gcm.yaml]
    ./msape inputs     [--config config/generated/namelist_model.yaml]
    ./msape train      [--config config/generated/namelist_model.yaml] [--arch physics] [--seed N]
    ./msape evaluate   [--config config/generated/namelist_model.yaml]
    ./msape test       [pytest args]

Library: piml/.
"""
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = {
    "preprocess": (ROOT / "2_preprocess" / "preprocessing.py",
                   ROOT / "config" / "generated" / "namelist_preprocess_gcm.yaml"),
    "inputs":     (ROOT / "3_inputs" / "build_piml_inputs.py",
                   ROOT / "config" / "generated" / "namelist_model.yaml"),
    "train":      (ROOT / "4_train" / "train_piml.py",
                   ROOT / "config" / "generated" / "namelist_model.yaml"),
    "evaluate":   (ROOT / "5_evaluate" / "evaluate_piml.py",
                   ROOT / "config" / "generated" / "namelist_model.yaml"),
}
USAGE = __doc__


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(USAGE)
        return 0
    cmd, rest = sys.argv[1], sys.argv[2:]
    sys.path.insert(0, str(ROOT))                      # makes `import piml` work
    if cmd == "test":
        return subprocess.call([sys.executable, "-m", "pytest", "-q",
                                str(ROOT / "tests")] + rest)
    if cmd in STEPS:
        script, default_cfg = STEPS[cmd]
        if "--config" not in rest:
            rest = ["--config", str(default_cfg)] + rest
        sys.argv = [script.name] + rest
        runpy.run_path(str(script), run_name="__main__")
        return 0
    print(f"unknown command '{cmd}'\n{USAGE}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
