"""PPE accuracy, matching and prior-task prediction checks on all three new subjects."""
import argparse
import numpy as np
from tiebench import save_json, load_json, sha256_file
from . import style_score as score
from .style_data import PUBLIC, SUBJECTS, PLAN, PPE, ppe
import external
import match
import transfer


def reports(check):
    evidence = {}
    values = []
    for name in SUBJECTS:
        table, end = score.evidence(name, "ppe", verify=True)
        # Give the public code digest an unambiguous name. Never export raw text.
        cfg = dict(end["config"])
        cfg["program_sha256"] = cfg.pop("code")
        assert cfg["program_sha256"] == sha256_file(score.__file__)
        end["config"] = cfg
        values.append(table)
        evidence[name] = end
    mats = {t: np.stack([v[t] for v in values], axis=2) for t in ppe.TASKS}
    table = external.study(PPE, mats, SUBJECTS)
    planned = dict(
        plan=PLAN, sources=evidence, tables=table,
        indices={t: sha256_file(PPE / (t + ".json")) for t in ppe.TASKS},
        methods=[sha256_file(f) for f in
                 (__file__, external.__file__, match.__file__, transfer.__file__)],
    )
    for panel, doc in table.items():
        for k, item in doc["results"].items():
            print(panel, k, np.round(100*np.array([
                item["gaps"]["released"], *item["limits"]["candidate"],
                *item["limits"]["predicted"], *item["limits"]["placebo"]]), 3), flush=True)
    out = PUBLIC / "ppe.json"
    if check or out.exists():
        assert load_json(out) == planned
    else:
        print(save_json(out, planned))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    reports(**vars(p.parse_args()))
