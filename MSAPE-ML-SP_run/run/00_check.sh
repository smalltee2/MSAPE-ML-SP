#!/usr/bin/env bash
# Check the two environments and run the unit and identifiability tests (a few minutes).
. "$(dirname "$0")/common.sh"
say "environments"
"$PY_ML" -c "import tensorflow as tf, numpy, xarray, netCDF4, scipy, yaml; print('PY_ML  : tensorflow', tf.__version__, '| numpy', numpy.__version__)"
"$PY_PREP" -c "import numpy, xarray, scipy, yaml, netCDF4; print('PY_PREP: numpy', numpy.__version__, '| xarray', xarray.__version__)"
say "namelists"; ls config/generated
say "tests"; "$PY_ML" -m pytest -q tests "$@"
