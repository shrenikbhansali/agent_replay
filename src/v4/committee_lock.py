"""Choose common matches for all models without any target grids."""

import argparse
import zipfile
from tiebench import hx, load_json, save_json, sha256_file
from . import ROOT
from . import style_data as d
import committee as c

PLAN = "4d0cc41c85d1ac0fb9578fa2cef451f4f24dd7195b44f4751385fab10581bdba"
FOLDER = d.PUBLIC.parent / "swap" / "committee"
PRIVATE = d.NEW / "committee"


def contract():
    assert sha256_file(ROOT / "prereg/v4_committee.md") == PLAN
    return [
        sha256_file(f)
        for f in (
            __file__,
            c.__file__,
            c.match.__file__,
            c.independent.__file__,
            d.__file__,
            d.ppe.__file__,
        )
    ]


def rows(task):
    assert sha256_file(d.PPE / "data.zip") == d.ppe.SOURCES["data.zip"][1]
    x, meta = d.ppe.load(d.PPE, task)
    assert meta["models"][13:] == ["NaiveVerbosityModel"]
    with zipfile.ZipFile(d.PPE / "data.zip") as a:
        raw = d.ppe_raw(a, task)
    return c.bank(task, x, raw), meta


def manifest(task):
    return FOLDER / "freeze" / (task + ".json")


def make(task, check):
    import scipy

    info = contract()
    group, source = rows(task)
    results = {}
    for rule in c.RULES:
        # Write the private integer indices exactly once. On a check we
        # verify the witnesses and bounds directly, without re-solving.
        file = PRIVATE / "assignments" / (task + "_" + rule + ".json")
        if not check and not file.is_file():
            answers = c.build(group, task, rule)
            save_json(file, answers, privacy_check=False)
        choices = load_json(file)
        record = c.check(group, task, rule, choices)
        results[rule] = dict(
            study=record,
            status=choices["status"],
            key=sha256_file(file),
            plain=hx(choices["plain"]),
            calibrated=hx(choices["calibrated"]),
        )
        print(rule, record["calibrated"][rule], choices["status"], flush=True)
    out = dict(
        task=task,
        protocol=PLAN,
        implementation=info,
        scipy=scipy.__version__,
        source=hx(source),
        matrix=hx([r["ref"].tolist() for r in group]),
        names=source["models"][:13],
        n=len(group),
        options=sum(len(z["ref"]) for z in group),
        bounds=c.SCALE,
        results=results,
    )
    f = manifest(task)
    if not check and not f.is_file():
        save_json(f, out)
    assert out == load_json(f)
    print("checked", task, sha256_file(f), flush=True)


def get(task):
    m = load_json(manifest(task))
    assert m["protocol"] == PLAN and m["implementation"] == contract() and m["task"] == task
    out = {}
    for rule in c.RULES:
        f = PRIVATE / "assignments" / (task + "_" + rule + ".json")
        result = m["results"][rule]
        assert sha256_file(f) == result["key"]
        a = load_json(f)
        for label in ("plain", "calibrated"):
            assert hx(a[label]) == result[label]
            out[label + "_" + rule] = a[label]
    return out, m


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=c.TASKS)
    p.add_argument("--check", action="store_true")
    make(**vars(p.parse_args()))
