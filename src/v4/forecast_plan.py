"""Compute every one-display judge schedule, including the two exact reused anchors."""

from argparse import ArgumentParser
from collections import Counter
import numpy as np
from tiebench import hx, sha256_file, load_json, save_json
from . import (
    chooser as c,
    chooser_plan as p,
    judge_letters as earlier,
    letter_forecast as fc,
)

DIR = fc.OUT
RAW = fc.HOME
PLAN = fc.PLAN
ARMS = ("AB", "BA")


def locked():
    # The file was frozen with Python 3.10 sum. Python 3.12 compensates
    # floating-point sums. Recreate sequential addition for that baseline,
    # then require byte-equivalent numerical estimates for every cell.
    import math

    rec = fc.forecasts()
    avg = 0.0
    for m in fc.TEST:
        avg += rec["judges"][m]["d"]
    avg /= len(fc.TEST)
    assert abs(rec["common"] - avg) <= math.ulp(avg)
    rec["common"] = avg
    for item in rec["forecasts"].values():
        expected = avg * item["full"]
        assert abs(item["common"] - expected) <= 2 * math.ulp(expected)
        item["common"] = expected
    assert load_json(fc.RECEIPT) == rec
    return rec


def receipt(m, r):
    return DIR / "plans" / (m + "_" + r + ".json")


def source(m, r):
    assert m in fc.ALL and r in fc.READERS
    locked()
    return dict(
        study=PLAN,
        filename=sha256_file(__file__),
        parent=p.origin(m, r),
        forecast=sha256_file(fc.RECEIPT),
        measurement=sha256_file(earlier.__file__),
        prior=sha256_file(p.receipt(m, r)) if m in fc.PREVIOUS else None,
    )


def data(m, r):
    tr, ev, rec, base, log = p.data(m, r)
    with np.load(c.files(m)[0], allow_pickle=False) as ar:
        v, *_ = p.ck.decisions(m, list(base), ar["scores"])
    assert v[:, 0].tolist() == list(base.values())
    policies = {"AB": base, "BA": dict(zip(base, v[:, 1].tolist(), strict=True))}
    b = {arm: earlier.gap(z) for arm, z in policies.items()}
    forecasts = locked()
    for key in ARMS:
        assert b[key] == log["stats"][key]["b"] == forecasts["judges"][m][key]
    return tr, ev, rec, policies, dict(choice=hx(policies), b=b)


def compare(m, r, questions, choices, s):
    examples = {}
    schedules = {}
    for arm in ARMS:
        examples[arm], schedules[arm] = p.prepare(
            questions, choices[arm], s, "single", "Shared"
        )
        if arm == "AB" and m in fc.PREVIOUS:
            old = load_json(p.receipt(m, r))
            assert old["source"] == p.origin(m, r)
            assert schedules[arm] == old["training"]["single_" + str(s)]["Shared"]
    assert all(
        schedules["AB"][k] == schedules["BA"][k]
        for k in ("steps", "batch", "n", "ids", "input_digest")
    )
    assert schedules["AB"]["steps"] == 318
    changes = Counter()
    for j, (i, views, labels, _) in enumerate(
        sorted(questions, key=lambda u: hx(["adjudication", s, "order", u[0]]))
    ):
        first = int(hx(["adjudication", s, "shown", i])[-1], 16) & 1
        ab, ba = (examples[arm][j] for arm in ARMS)
        assert ab[0] == ba[0] == views[first] and ab[2] is None and ba[2] is None
        if not p.depends(labels):
            assert ab[1] == ba[1] == (labels[0] or labels[1])
            continue
        assert ab[1] == labels[choices["AB"][i][first]]
        assert ba[1] == labels[choices["BA"][i][first]]
        if ab[1] != ba[1]:
            changes["toward_first" if ab[1] == labels[first] else "toward_last"] += 1
        else:
            changes["same"] += 1
    assert sum(changes.values()) == 1139
    delta = (changes["toward_first"] - changes["toward_last"]) / 1139
    assert (
        abs(delta - (schedules["AB"]["signal"] - schedules["BA"]["signal"]) / 2) < 1e-10
    )
    return schedules, dict(**changes, observed=delta)


def prepare(m, r, verify=False):
    info = source(m, r)
    tr, ev, record, choices, assignment = data(m, r)
    assert hx(ev) == record["test"]
    schedule = {}
    changes = {}
    for s in p.SEEDS:
        schedule[str(s)], changes[str(s)] = compare(m, r, tr, choices, s)
    doc = dict(
        source=info,
        schedule=schedule,
        assignment=assignment,
        changes=changes,
        test=hx(ev),
    )
    path = receipt(m, r)
    if not verify and not path.exists():
        save_json(path, doc)
    assert load_json(path) == doc
    print(m, r, hx(doc), [changes[str(x)]["observed"] for x in p.SEEDS])


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("m", choices=fc.ALL)
    cli.add_argument("r", choices=fc.READERS)
    cli.add_argument("--verify", action="store_true")
    prepare(**vars(cli.parse_args()))
