"""Common-assignment leaderboard tests after adding three fresh reward classifiers."""

import argparse
import numpy as np
import scipy
from tiebench import load_json, save_json, sha256_file
from .style_data import PUBLIC, PPE
from . import leader_transfer as frozen
import champion as ch
import check_champion as cc

FIXED = "e81fdb9203c2c5bce6a37d71b4ba173f306eded97033a0dd3e6e9e9c90e74cf0"


def expand(task, check=False):
    ch.check_plan()
    proof = PUBLIC / "witnesses.json"
    assert sha256_file(proof) == FIXED
    prior = load_json(proof)
    assert prior["classifier_proof"] == sha256_file(PUBLIC / "ppe.json")
    assert prior["programs"][0] == sha256_file(frozen.__file__)
    reference = prior["tables"][task + "_official"]
    new = frozen.scores()
    names, b = ch.problem(PPE, task, "official", new)
    assert reference["names"] == names and reference["scores"]["original"] == ch.record(
        b, b["original"]
    )
    slug = task + "_16"
    out = PUBLIC / "expanded" / (slug + ".json")
    if not check:
        report, vectors = ch.solve(names, b)
        ch.store(PPE / "expanded", slug, vectors)
        report.update(
            scipy=scipy.__version__,
            task=task,
            rule="official",
            fixed=FIXED,
            protocol=ch.PLAN,
            program=sha256_file(__file__),
        )
    else:
        report = load_json(out)
        assert report["fixed"] == FIXED and report["protocol"] == ch.PLAN
        assert report["program"] == sha256_file(__file__) and report["task"] == task
        assert (
            report["rule"] == "official"
            and report["original"] == reference["scores"]["original"]
        )
    with np.load(PPE / "expanded" / (slug + ".npz"), allow_pickle=False) as archive:
        audit = cc.verify(*cc.matrices(PPE, task, "official", new), report, archive)
    assert report["names"] == names
    info = dict(certified=audit, checker=sha256_file(cc.__file__))
    if check or out.exists():
        current = load_json(out)
        if check:
            assert all(current[k] == v for k, v in info.items())
        else:
            assert current == dict(**report, **info)
    else:
        print(save_json(out, dict(**report, **info)))
    print(
        task,
        check,
        audit,
        [
            (j, round(t["best"]["margin"] * 100 / b["den"], 3))
            for j, t in enumerate(report["targets"])
            if t["status"] == "winner"
        ],
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=ch.PANELS)
    cli.add_argument("--check", action="store_true")
    expand(**vars(cli.parse_args()))
