"""Separate rectangle calculation with expected signs and failure cases."""

import argparse
import numpy as np
from tiebench import sha256_file, load_json, save_json
from . import feedback_audit as law, ROOT
import rectangle

PANELS = ("public", *law.PANELS)


def audit(panel):
    files = law.DEST / (panel + ".json")
    scores = load_json(files)
    if panel == "joint":
        grids, names, _, freeze = law.ref.grids.joint()
        assert freeze == load_json(law.ref.d.VISIBLE / "joint.json")["source"]
    if panel == "expanded":
        extra = law.sky.scores()
    tables = {}
    for t in law.law.ppe.TASKS:
        d, _ = law.law.ppe.load(law.ref.d.d.PPE, t)
        args = {}
        if panel == "expanded":
            args["extra"] = extra[t]
        elif panel != "public":
            v = grids[t] if panel == "joint" else law.fresh(panel, t)[0]
            args["grid"] = np.sign(v).astype(np.int64) + 1
        info = rectangle.panel(d, **args)
        for x in scores["tables"][t]["ordered"]:
            i, j = x["old"], x["later"]
            assert abs(x["contrast_pp"] - info["filtered"]["pp"][i][j]) < 1.0e-9
        baseline = np.array(info["ordinary"]["pp"]) + np.array(info["cases"]["pp"])
        np.testing.assert_allclose(baseline, info["filtered"]["pp"], rtol=0, atol=1e-9)
        if panel in ("public", "expanded"):
            assert (
                not info["free"]["rows_negative"] and not info["local"]["rows_negative"]
            )
            assert not info["ordinary"]["rows_negative"]
        tables[t] = info
        print(
            t,
            info["restricted"],
            info["filtered"]["rows_negative"],
            info["filtered"]["minimum"],
            flush=True,
        )
    return dict(
        panel=panel,
        tables=tables,
        counterexamples=rectangle.example(),
        inputs=[
            sha256_file(f)
            for f in (
                __file__,
                rectangle.__file__,
                law.__file__,
                files,
                ROOT / "prereg/v4_scalar_feedback.md",
                ROOT / "prereg/v4_one_bit_law.md",
            )
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    path = law.DEST / ("rectangle_" + a.panel + ".json")
    record = audit(a.panel)
    if a.check or path.exists():
        assert load_json(path) == record
    else:
        print(save_json(path, record))
    print("verified", a.panel, sha256_file(path))
