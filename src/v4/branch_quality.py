"""Post hoc checks on coverage, visible failures and complete responses.

Use existing grades and execution errors, without rerunning a single model.
Do not count Python parse success as evidence that a function is correct.
"""

import argparse
import ast
import warnings
from collections import Counter
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import REPORT, opposition as o, token_design as t
from .cross_metrics import clean
from .branch_events import PAIRS, values, events, count
from .report_names import read


def check_syntax(program):
    if not clean(program):
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return bool(ast.parse(program).body)
    except (ValueError, TypeError, OverflowError, SyntaxError, RecursionError):
        return False


def outcome(source, field, txt):
    if field == "pass":
        ready = source["status"] == "returned" and source["errors"] == 0
        parsed = check_syntax(txt)
    else:
        ready = source["valid"]
        parsed = ready
    assert not source[field] or ready
    return {
        "n": 1,
        "correct": int(source[field]),
        "incomplete": int(not ready),
        "unusable": int(not parsed),
        "empty": int(not clean(txt)),
        "ends_colon": int(clean(txt).endswith(":")),
    }


def profile(task, group, n):
    mode = "python" if task == "apps" else "sql"
    field = "pass" if mode == "python" else "success"
    p, _, _, ix = t.sample_bank(task)
    pair = t.PAIR[mode]
    props = np.asarray([[clean(p.proposals[m][i]) for i in ix] for m in pair], object)
    labels = np.asarray([p.ok[m][ix] for m in pair], int)
    assert np.all(labels.sum(0) == 1)
    left = labels[0].astype(bool)
    good = np.where(left, props[0], props[1])
    bad = np.where(left, props[1], props[0])
    visible = np.stack([p.signal[m][ix] for m in pair]).astype(bool).all(0)
    refs = {}
    legacy = group == "core"
    assert not legacy or n == 3
    groups = PAIRS if legacy else ("all", "opp")
    readers = t.READERS if legacy else (group,)
    outputs = {}
    for key in groups:
        src = t if legacy and key != "opp" else o
        cells = []
        estimates = {}
        for r in readers:
            paired = []
            data = {}
            for method in (key + "F", key + "L"):
                issued = []
                totals = {"solo": Counter(), "assisted": Counter()}
                for s in t.SEEDS[:n]:
                    (raw, txt), _, _, proof = read(p, ix, task, mode, r, method, s, src)
                    name = f"{src.REPORT_KEY}/checks/{mode}_{r}_{method}_{s}.json"
                    assert sha256_file(REPORT / name) == proof
                    refs[name] = proof
                    for v in t.VIEWS:
                        bucket = totals["solo" if v == "solo" else "assisted"]
                        for j, (grade, code) in enumerate(
                            zip(raw[v], txt[v], strict=True)
                        ):
                            bucket.update(outcome(grade, field, code))
                            bucket.update(
                                dict(
                                    good_copy=int(
                                        bool(clean(code)) and clean(code) == good[j]
                                    ),
                                    bad_copy=int(
                                        bool(clean(code)) and clean(code) == bad[j]
                                    ),
                                )
                            )
                    issued.append((raw, txt))
                data[method] = {k: dict(v) for k, v in totals.items()}
                paired.append(issued)
            grades, strings = values(paired, field, np.ones(len(ix), bool))
            gap, flag = events(grades, strings, good, bad, left)
            cases = {k: count(v & visible) for k, v in flag.items()}
            estimates[r] = dict(
                responses=data, all_gap=(gap.mean(1) * 100).tolist(), visible=cases
            )
            cells.append(flag)
            if legacy:
                card = load_json(REPORT / "token" / "events" / f"{task}.json")[
                    "grades"
                ][field]["policies"][key]
                for k, v in flag.items():
                    assert count(v) == card["writers"][r]["counts"][k]
                if key != "opp":
                    z = load_json(REPORT / "token" / f"{task}_{r}_full_3s.json")
                    assert (
                        z["scores"]["pairs"][key]["hidden_misses"]["counts"]
                        == cases["copies"]["each"]
                    )
        merged = {
            k: count(np.concatenate([c[k] for c in cells]) & visible) for k in cells[0]
        }
        outputs[key] = dict(writers=estimates, merged_visible=merged)
    return dict(
        analysis=sha256_file(__file__),
        group=group,
        task=task,
        seeds=list(t.SEEDS[:n]),
        n=len(ix),
        field=field,
        both_visible=int(visible.sum()),
        sources=refs,
        policies=outputs,
    )


def run(task, group, n, check):
    card = profile(task, group, n)
    dest = REPORT / "token" / "quality" / f"{task}_{group}_{n}s.json"
    if not check:
        save_json(dest, card)
    assert load_json(dest) == card
    print(
        task,
        group,
        n,
        card["both_visible"],
        {k: s["merged_visible"]["copies"]["n"] for k, s in card["policies"].items()},
        flush=True,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("task", choices=("bird", "spider", "apps"))
    a.add_argument("group", choices=("core", *o.LARGER))
    a.add_argument("n", type=int, choices=(1, 3))
    a.add_argument("--check", action="store_true")
    run(**vars(a.parse_args()))
