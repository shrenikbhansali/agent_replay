"""Read all six RM-Bench styles after independent revalidation of each score bank."""
import argparse
import numpy as np
from tiebench import save_json, load_json, sha256_file
from . import style_score as runs
from .style_data import PUBLIC, SUBJECTS, rmb, PLAN, RMB
import style
import check_style


def table(check):
    rows = rmb()
    records = {}
    values = []
    for key in SUBJECTS:
        y, proof = runs.evidence(key, "rmb", verify=True)
        records[key] = proof
        # Give the public code digest an unambiguous name. Never export raw text.
        cfg = dict(proof["config"])
        cfg["program_sha256"] = cfg.pop("code")
        assert cfg["program_sha256"] == sha256_file(runs.__file__)
        proof["config"] = cfg
        values.append(y["rmb"])
    scores = np.stack(values, axis=1)
    assert scores.shape == (1327, 3, 6)
    results = {}
    for name, mode, distinct in [
        ("main", "strict", False), ("half", "half", False),
        ("near", "near", False), ("distinct", "strict", True),
    ]:
        t = style.panel(rows, scores, SUBJECTS, mode=mode, unique=distinct,
                        draws=style.DRAWS if name == "main" else 0)
        check_style.explicit(rows, scores, t)
        results[name] = t
        for k, v in t["pairs"].items():
            if name == "main":
                check_style.verify_record(t, k)
            print(name, k, np.round(100*np.array([
                v["bounds"]["lower"]["gap"], v["common"]["grid"],
                v["bounds"]["upper"]["gap"]]), 3), v["bounds"]["reversible"], flush=True)
    doc = dict(plan=PLAN, raw=RMB, sources=records, tables=results,
               methods=[sha256_file(f) for f in (__file__, style.__file__, check_style.__file__)])
    output = PUBLIC / "style.json"
    if check or output.exists():
        assert load_json(output) == doc
    else:
        print(save_json(output, doc))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    table(**vars(cli.parse_args()))
