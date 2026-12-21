#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../autoresearch"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 - <<'PY'
import unittest,sys
from trials import half_invariants
sys.modules['candidate'] = half_invariants
tests=unittest.defaultTestLoader.discover('tests')
if not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful():
    raise SystemExit(1)
PY
python3 run.py dev --ref 1 --candidate trials/half_invariants.py --hypothesis "Halving invariant penalties improves joint accuracy by at least one point without losing more than one point on unaffected cases."
python3 run.py status
for id in 001 002; do
  python3 compare.py runs/dev/both/004 --other runs/dev/both/$id --arm query_paired --vs query_paired
done
