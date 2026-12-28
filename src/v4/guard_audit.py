"""Check the distribution-preserving update and the deletion alternative."""

import argparse
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import feedback_audit as source, ROOT
import guard

PLAN = "f18577e32f823cada45b64ded93bd8044286ad4835013434ef1a504f044e2da3"


def report(k):
    assert sha256_file(ROOT / "prereg/v4_guarded_refresh.md") == PLAN
    data = source.DEST / ("rectangle_" + k + ".json")
    x = load_json(data)
    grid = None
    if k == "joint":
        raw, _, _, e = source.ref.grids.joint()
        assert e == load_json(source.ref.d.VISIBLE / "joint.json")["source"]
        grid = {t: np.sign(z).astype(np.int64) + 1 for t, z in raw.items()}
    doc = guard.run(guard.ppe.TASKS, source.ref.d.d.PPE, grid)
    for t, v in doc["tables"].items():
        original = x["tables"][t]
        np.testing.assert_allclose(
            v["results"]["full"]["effects"],
            original["filtered"]["pp"],
            atol=1e-10,
            rtol=0,
        )
        assert v["eligible"] == v["size"] - original["restricted"]
        if k == "public":
            assert v["own_positive_unfiltered"] == 0
            assert v["results"]["focal"]["negative"] == 0
    return dict(
        **doc,
        source=k,
        plan=PLAN,
        inputs=[
            sha256_file(f)
            for f in [
                __file__,
                guard.__file__,
                data,
                source.__file__,
                guard.pairs.__file__,
                guard.feedback.__file__,
                guard.rectangle.__file__,
            ]
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=["public", "joint"])
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    path = source.DEST / ("guard_" + a.panel + ".json")
    result = report(a.panel)
    if a.check or path.exists():
        assert result == load_json(path)
    else:
        save_json(path, result)
    print("verified", a.panel, sha256_file(path))
