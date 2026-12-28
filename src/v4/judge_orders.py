"""Read only verified primary grids, then re-evaluate uniform and score-chosen tests."""

import argparse
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import report_swap as rs
from . import swap_data as d
from . import style_data
import joint_orders as j
import champion as ch
import ppe_witness as old


def run(check):
    ready = d.VISIBLE / "joint.json"
    doc = load_json(ready)
    raw, names, _, source = rs.joint()
    assert source == doc["source"] and names == doc["ppe"] and doc["protocol"] == d.PLAN
    prep = rs.apply(raw, "primary")
    store = d.VISIBLE.parent / "champions"
    assert sha256_file(store / "check.json") == old.FREEZE
    table = {}
    parts = {}
    for t in d.PPE:
        parts[t] = j.pack(style_data.ppe.load(d.d.PPE, t)[0], prep[t])
    original = load_json(store / "check.json")
    for t in (*d.PPE, "macro"):
        name = t + "_official"
        files = store / (name + ".json")
        assert sha256_file(files) == original["checked"][name]["source"]
        bank = [parts[t]] if t != "macro" else [parts[z] for z in d.PPE]
        with np.load(
            d.d.PPE / "champions" / (name + ".npz"), allow_pickle=False
        ) as cache:
            result, keys = j.summary(names, bank, (load_json(files), cache))
        fixed = doc["results"]["primary"][t]["summary"]
        if fixed:
            np.testing.assert_allclose(
                result["original"]["percent"],
                100 * np.array(fixed["recorded_mirror"]),
                atol=1e-11,
                rtol=0,
            )
        table[t] = result
        ch.store(d.LOCAL / "leaders", t, keys)
        print(t, "leader feasibility", result["verified"], flush=True)
    record = dict(
        plan=d.PLAN,
        results=table,
        grid=sha256_file(ready),
        earlier=old.FREEZE,
        implementation=[
            sha256_file(f) for f in (__file__, j.__file__, ch.__file__, j.cc.__file__)
        ],
    )
    f = d.VISIBLE / "leaders.json"
    if check or f.exists():
        assert load_json(f) == record
    else:
        print(save_json(f, record))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
