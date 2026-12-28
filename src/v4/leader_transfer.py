"""Check three fresh reward classifiers on committed PPE assignments."""

import argparse
import numpy as np

from tiebench import load_json, save_json, sha256_file
from . import style_score
from .style_data import PUBLIC, PPE, SUBJECTS, ppe

import champion as ch
import check_champion as cc
import ppe_witness as witness


def scores():
    archive = load_json(PUBLIC / "ppe.json")
    tables = []
    for name in SUBJECTS:
        data, proof = style_score.evidence(name, "ppe", verify=True)
        assert proof["completed"] == archive["sources"][name]["completed"]
        tables.append(data)
    return dict(
        {k: np.stack([v[k] for v in tables], axis=2) for k in ppe.TASKS},
        names=list(SUBJECTS),
    )


def main(check):
    ch.check_plan()
    report = dict(
        tables=witness.evaluate(PPE, PUBLIC.parent / "champions", scores()),
        freeze=witness.FREEZE,
        protocol=ch.PLAN,
        classifier_proof=sha256_file(PUBLIC / "ppe.json"),
        programs=[
            sha256_file(k)
            for k in (
                __file__,
                witness.__file__,
                ch.__file__,
                cc.__file__,
                ppe.__file__,
            )
        ],
    )
    path = PUBLIC / "witnesses.json"
    if check or path.exists():
        assert load_json(path) == report
    else:
        print(save_json(path, report))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    main(**vars(cli.parse_args()))
