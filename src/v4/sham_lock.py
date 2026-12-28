"""Choose calibration controls. No evaluation results are read."""

import argparse
from tiebench import save_json, load_json, hx, sha256_file
from . import ROOT, committee_lock as base
import sham
import committee as c
import scipy

PLAN = "83a5d2e342f298ae543b5c3e69451585eaef0a2bcf4b180e2b3a74ba1e83a4ae"
N = 199
PARTS = 10
OUT = base.FOLDER / "controls"
RAW = base.PRIVATE / "controls"


def contract(task):
    assert sha256_file(ROOT / "prereg/v4_sham.md") == PLAN
    return dict(
        plan=PLAN,
        base=sha256_file(base.manifest(task)),
        implementation=[sha256_file(f) for f in (__file__, sham.__file__, c.__file__)],
        scipy=scipy.__version__,
    )


def public(task, part):
    return OUT / f"{task}_{part}.json"


def record(task, part, check=False):
    protocol = contract(task)
    choices, _ = base.get(task)
    bank, _ = base.rows(task)
    x, _ = base.d.ppe.load(base.d.PPE, task)
    line = sham.Trial(
        task, x, bank, {rule: choices["calibrated_" + rule] for rule in c.RULES}
    )
    runs = []
    for i in range(part, N, PARTS):
        for rule in c.RULES:
            f = RAW / task / f"{i}_{rule}.json"
            if not check and not f.is_file():
                trial = line.solve(rule, i)
                line.verify(trial)
                save_json(f, trial, privacy_check=False)
            rec = load_json(f)
            assert rec["rule"] == rule and rec["number"] == i
            a = line.verify(rec)
            next_row = {k: v for k, v in rec.items() if k != "pick"}
            runs.append(
                dict(
                    **next_row,
                    eligible=a is not None,
                    budget=line.edits[rule][-2:].tolist(),
                    key=sha256_file(f),
                    assignment=hx(rec["pick"]),
                )
            )
        print(
            task, i, "checked", len(runs), sum(k["eligible"] for k in runs), flush=True
        )
    result = dict(**protocol, task=task, part=part, k=line.k, n=line.m, tests=runs)
    f = public(task, part)
    if not check and not f.exists():
        save_json(f, result)
    assert result == load_json(f)


def load(task):
    protocol = contract(task)
    tests = {}
    for part in range(PARTS):
        card = load_json(public(task, part))
        assert all(card[k] == v for k, v in protocol.items())
        for test in card["tests"]:
            i, rule = test["number"], test["rule"]
            assert (i, rule) not in tests
            path = RAW / task / f"{i}_{rule}.json"
            assert sha256_file(path) == test["key"]
            item = load_json(path)
            assert test["assignment"] == hx(item["pick"])
            assert item["rule"] == rule and item["number"] == i
            tests[i, rule] = item["pick"]
    assert set(tests) == {(i, k) for i in range(N) for k in c.RULES}
    return tests


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=c.TASKS)
    p.add_argument("part", type=int, choices=list(range(PARTS)))
    p.add_argument("--check", action="store_true")
    record(**vars(p.parse_args()))
