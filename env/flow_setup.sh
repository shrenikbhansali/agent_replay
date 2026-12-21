#!/bin/bash
set -eu
source env/activate.sh
python3 -m pip install --disable-pip-version-check --only-binary=:all: --no-deps --target "$PWD/.flowdeps" --report env/flow_install.json 'scipy==1.13.1'
PYTHONPATH="$PWD/.flowdeps:$PYTHONPATH" python3 -c 'import scipy; from scipy.optimize import linear_sum_assignment; print(scipy.__version__,linear_sum_assignment([[0,1],[1,0]]))'
python3 -m pip freeze --path "$PWD/.flowdeps" >env/flow_freeze.txt
