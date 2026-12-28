"""Recompute all fixed-old-file policies and comparisons on sealed complete panels."""

import argparse
import numpy as np

from tiebench import load_json, save_json, sha256_file
from . import report_edition as history, feedback_audit as source
import fixed_tails as tails

PROTOCOL = "83c0dd78bac11301d84feb98a65823010e1d7c0275ee5d05f2af69e66f32fe53"
freeze = history.freeze
d = history.d
raw = history.r.raw
ref = source.ref


def aligned(x, t, data, others, scores, prior, chosen, literal):
    """Use two independent enumerations to guard against order mismatch."""
    local = ref.j.pack(data, others)
    grid = ref.j.pack(data, scores / 2)
    for old, new, start, n, u in zip(
        local, grid, x.starts, x.sizes, x.original, strict=True
    ):
        assert old[1] == new[1] == u
        assert len(old[0]) == len(new[0]) == n
        assert np.array_equal(old[2], new[2])
        assert np.array_equal(old[2], x.edits[start : start + n, 1])
    np.testing.assert_equal(
        np.concatenate([v for v, _, _ in grid]), history.bit.local(x, scores).sum(1)
    )
    return tails.analyze(
        x, prior, scores, [(p, u) for p, u, _ in local], chosen, literal
    )


def compare(block, old, exp):
    """Compare the exact distribution to the earlier locked diagnostic."""
    for tag, case in (("optim", "primary"), ("literal", "one_bit")):
        for k in ("released", "win", "miss"):
            q = np.array(old[case]["counts"][k]).sum(0) * (5 / block["n"])
            np.testing.assert_allclose(
                block["points"][k if k == "released" else tag + "_" + k][:2],
                q,
                atol=1e-9,
                rtol=0,
            )
    for k in ("win", "miss"):
        assert abs(block["tails"]["minimum_" + k]["gap_pp"] - exp[k]) < 1e-9
    assert abs(block["effects"]["minimum"]["contrast"] - exp["average"]) < 1e-9
    assert abs(block["effects"]["literal"]["contrast"] - exp["observed"]) < 1e-9


def previous():
    assert sha256_file(source.ROOT / "prereg/v4_fixed_tails.md") == PROTOCOL
    other, names, _, proof = raw.joint()
    path = ref.d.VISIBLE / "joint.json"
    assert sha256_file(path) == ref.GRID
    assert proof == load_json(path)["source"]
    return raw.apply(other, "primary"), names


def report(arm):
    path = history.out(arm, "summary")
    summary = load_json(path)
    assert summary == history.report(arm)
    others, names = previous()
    records = {}
    for t in d.TASKS:
        old = load_json(history.out(arm, t))
        data = freeze.base.getdata(t)
        x, record, chosen, literal, prior = freeze.policy(arm, t, True)
        signed, new_names, proof = source.fresh(arm, t)
        assert old["checks"] == dict(prior=record["prior"], **proof)
        assert summary["checkpoints"] == new_names
        scores = 1 + np.sign(signed).astype(np.int8)
        block = aligned(x, t, data, others[t], scores, prior, chosen, literal)
        compare(block, old, summary["average_literal"]["tasks"][t])
        records[t] = block
        print(
            arm,
            t,
            {k: round(z["contrast"], 4) for k, z in block["effects"].items()},
            flush=True,
        )
    macro = tails.combine(records)
    for k, m in [("optim", "primary"), ("literal", "one_bit")]:
        original = summary["analysis"][m]["both"]["mean"]["effects"]["primary"][
            "contrast"
        ]
        assert abs(macro["effects"][k]["contrast"] - original) < 1e-9
    return dict(
        protocol=PROTOCOL,
        arm=arm,
        summary=sha256_file(path),
        joint=ref.GRID,
        names=summary["checkpoints"] + names,
        implementation=[
            sha256_file(v.__file__)
            for v in (tails, raw, ref.j, history, history.bit, source)
        ]
        + [sha256_file(__file__)],
        tasks=records,
        mean=macro,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=d.PAIRS)
    cli.add_argument("--check", action="store_true")
    a = cli.parse_args()
    path = history.out(a.arm, "fixed")
    y = report(a.arm)
    if a.check or path.exists():
        assert load_json(path) == y
    else:
        print(save_json(path, y))
    print("checked", a.arm, sha256_file(path))
