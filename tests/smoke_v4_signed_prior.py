"""Reproduce the old two-family contrast and paired seeds before new student readout."""

import json
import numpy as np
from v4 import suggestion_report as old, signed_report as new
from tiebench import load_json, hx

for reader in new.d.READERS:
    context = old.context(reader)
    p = {}
    for arm in ("keep", "redraw"):
        values = [
            old.collect(reader, "o332", arm, seed, context)[0] for seed in new.d.SEEDS
        ]
        p[arm] = new.stack([{t: v["hidden"] for t, v in row.items()} for row in values])
    x = new.contrasts(p, dict(keep=1, redraw=-1), False, "primary", 4)
    source = load_json(new.d.HOME / ("report-" + reader + "-o332.json"))
    prior = source["contrasts"]["main"]["primary"]
    for k in ("pp", "by_seed", "seed_sd"):
        np.testing.assert_allclose(x[k], prior[k], atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        list(x["by_stratum"].values()), prior["by_task"], atol=1e-10, rtol=0
    )
    print(reader, "reproduced", json.dumps(x["by_seed"]), hx(source))
