"""Check raw development receipts and scoring without emitting any new estimates."""

import numpy as np
from v4 import signed_report as s

for r, src in (("o37", "ms24"), ("qwen3", "o332")):
    inputs, ev = s.training_inputs(r, src)
    conflicts, broad, _ = s.d.cases()
    initial = set()
    for arm in ("keep", "redraw"):
        out, rec = s.collect(r, src, arm, 270201, inputs, ev, None)
        initial.add(rec["initial"])
        summary = s.stats.grade(out, conflicts, broad)
        for data in summary.values():
            for sub in data.values():
                assert all(np.isfinite(v).all() for v in sub.values())
        print("verified", r, src, arm, rec["fit"], len(out))
    assert len(initial) == 1
