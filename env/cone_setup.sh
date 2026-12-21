#!/bin/bash
set -euo pipefail
export PYTHONNOUSERSITE=1 PIP_CACHE_DIR="$PWD/.cache/pip"
python3 -m pip install --no-warn-script-location --disable-pip-version-check --only-binary=:all: --target "$PWD/.cone" 'numpy==1.26.4' 'scipy==1.13.1' 'cvxpy==1.6.5' 'clarabel==0.10.0' 'osqp==1.0.4' 'scs==3.2.7.post2'
PYTHONPATH="$PWD/.cone" python3 -c "import cvxpy as cp; print(cp.__version__,cp.installed_solvers())"
python3 -m pip freeze --path "$PWD/.cone" > env/cone_freeze.txt
