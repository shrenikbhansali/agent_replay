"""Descriptive checks on the one-token intervention after first-seed effects.

Count all originally order-sensitive grades. Also restrict to cases where
the next position would exchange *different* tokens too, where the baseline
replies already reproduce both proposals, and where neither does. These
are descriptions of selected events, not unconditional treatment effects.
"""

from collections import Counter
import argparse
import numpy as np

from tiebench import model_path, load_json, save_json, sha256_file
from . import report_decode as report
from . import decode_data as d, decode_exchange as dx, decode_plan as plan

ACTUAL = ("proposal", "after", "before", "output")
GROUPS = (
    "all",
    "active_both",
    "same_prefix",
    "different_step",
    "both_copied",
    "either_copied",
    "neither_copied",
    "not_both",
    "numerically_stable",
    "j_first",
    "j_later",
)
FIELDS = (
    "n",
    "unequal",
    "exact_change",
    "front_change",
    "back_change",
    "grade_loss",
    "grade_gain",
    "same_pair",
    "either_grade_changed",
    "moved",
    "both_replies_ended",
    "exact_reply_swap",
    "exact_on_conflict",
    "copy_both",
    "unchanged",
)


def statistics(ref, y, scores, stop):
    j = plan.first(*ref)
    before = y["free"]
    complete = all(z[-1] == stop for z in before)
    position = plan.first(*before)
    on = lambda k: plan.action(before, j, k) is not None
    matched = j is not None and all(len(z) > j and z[:j] == ref[0][:j] for z in before)
    distinct = before[0] != before[1]
    both = complete and distinct and all(z in ref for z in before)
    one = any(z in ref for z in before)
    primary = scores["free"]
    risk = primary[0] != primary[1]
    stable = all(y[k] == before and scores[k] == primary for k in ("rerun", "placebo"))
    states = dict(
        all=True,
        active_both=on("proposal") and on("after"),
        same_prefix=matched,
        different_step=position is not None and j != position,
        both_copied=both,
        either_copied=one,
        neither_copied=not one,
        not_both=not both,
        numerically_stable=stable,
        j_first=j == 0,
        j_later=j is not None and j > 0,
    )
    tags = [k for k in GROUPS if states[k]]
    events = {}
    for rule, grade in scores.items():
        pair = y[rule]
        foreign = pair != before
        done = all(z[-1] == stop for z in pair)
        reversed_text = complete and done and distinct and pair == before[::-1]
        swapped = risk and grade == primary[::-1]
        changed = on(rule) if rule in ACTUAL else False
        if rule in ACTUAL:
            assert changed == foreign
        events[rule] = dict(
            n=1,
            unequal=risk,
            exact_change=swapped,
            front_change=swapped and primary[0] == 1,
            back_change=swapped and primary[1] == 1,
            grade_loss=sum(grade) < sum(primary),
            grade_gain=sum(grade) > sum(primary),
            same_pair=grade == primary,
            either_grade_changed=grade != primary,
            moved=changed,
            both_replies_ended=done,
            exact_reply_swap=reversed_text,
            exact_on_conflict=swapped and reversed_text,
            copy_both=both,
            unchanged=not foreign,
        )
        assert tuple(events[rule]) == FIELDS
    return tags, events


def summarize(task, reader, mode, cohort, seeds, report_card, tok):
    p, _, _, ix = cohort
    field = report_card["primary"]
    base = report_card["results"][field]
    counts = {k: {r: Counter({i: 0 for i in FIELDS}) for r in dx.RULES} for k in GROUPS}
    table = {}
    masks = {r: [] for r in dx.RULES}
    refs = []
    for i in ix:
        a = []
        for name in d.t.PAIR[mode]:
            text = p.proposals[name][i]
            a.append(
                [tok.eos_token_id]
                if mode == "sql" and not text
                else d.t.names.response(tok, mode, text)
            )
        refs.append(a)
    for arm in base["by_writer"]:
        sub = {rule: Counter({k: 0 for k in FIELDS}) for rule in dx.RULES}
        by_seed = []
        for seed in seeds:
            folder, cfg, _, _, _ = dx.cfg_for(mode, reader, arm, seed)
            proof = load_json(dx.results(folder))
            assert (
                sha256_file(dx.results(folder))
                == report_card["inputs"][f"{arm}_{seed}"]
            )
            assert proof["grades_sha"] == sha256_file(folder / "grades.json")
            rec = load_json(folder / "complete.json")
            assert cfg == proof["config"] == rec["config"]
            rows, info = dx.read(cfg, folder, rec, task)
            assert info["stop"] == tok.eos_token_id and info["panel"] == p.hashes
            scores = load_json(folder / "grades.json")[task]
            report.project(rows, scores, info, (field,))
            hit = {r: [] for r in dx.RULES}
            for x, (i, ref, row) in enumerate(zip(ix, refs, rows, strict=True)):
                assert row["id"] == p.rows[i]["id"] and row["j"] == plan.first(*ref)
                grades = {
                    k: [int(scores[k + str(a)][x][field]) for a in (0, 1)]
                    for k in dx.RULES
                }
                keys, events = statistics(ref, row["variants"], grades, info["stop"])
                for rule, v in events.items():
                    sub[rule].update(v)
                    hit[rule].append(v["exact_change"])
                    for key in keys:
                        counts[key][rule].update(v)
            for k in masks:
                masks[k].append(hit[k])
            by_seed.append({r: sum(map(int, hit[r])) for r in dx.RULES})
        if "individual" in base:
            for r, v in sub.items():
                z = base["individual"][r][arm]
                assert z["grade_different"]["n"] == v["unequal"]
                assert z["exchanged"]["n"] == v["exact_change"]
                assert z["exchanged"]["each"] == [a[r] for a in by_seed]
        table[arm] = dict(aggregate=sub, by_seed=by_seed)
    for key, values in counts.items():
        free = values["free"]
        for r, x in values.items():
            assert x["n"] == free["n"] and x["unequal"] == free["unequal"]
            assert (
                x["either_grade_changed"]
                == x["exact_change"] + x["grade_gain"] + x["grade_loss"]
            )
            assert x["exact_on_conflict"] <= x["exact_change"] <= x["unequal"] <= x["n"]
            assert x["n"] == x["same_pair"] + x["either_grade_changed"]
            if key == "active_both" and r in ("proposal", "after"):
                assert x["n"] == x["moved"]
    distinct = {}
    for r, hits in masks.items():
        m = np.asarray(hits, int)
        assert m.shape == (len(seeds) * len(table), len(ix))
        assert int(m.sum()) == counts["all"][r]["exact_change"]
        distinct[r] = dict(n=int(m.any(0).sum()), every=int(m.all(0).sum()))
    return dict(by_arm=table, counts=counts, distinct=distinct)


def run(task, reader, treatment, n, check):
    from transformers import AutoTokenizer

    path = d.OUT / f"{task}_{reader}_{treatment}_{n}s.json"
    card = load_json(path)
    assert card["analysis"] == sha256_file(report.__file__)
    assert (
        card["protocol"] == d.PROTOCOL
        and card["task"] == task
        and card["reader"] == reader
    )
    assert card["seeds"] == list(d.SEEDS[:n]) and card["treatment"] == treatment
    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    mode = "python" if task == "apps" else "sql"
    results = summarize(
        task, reader, mode, d.t.sample_bank(task), card["seeds"], card, tok
    )
    data = dict(
        task=task,
        reader=reader,
        treatment=treatment,
        n=n,
        protocol=d.PROTOCOL,
        source=sha256_file(__file__),
        report=sha256_file(path),
        **results,
    )
    out = d.OUT / "quality" / path.name
    if not check:
        save_json(out, data)
    assert data == load_json(out)
    print(
        task,
        reader,
        treatment,
        n,
        [
            (
                key,
                results["counts"][key]["free"]["unequal"],
                results["counts"][key]["proposal"]["exact_change"],
                results["counts"][key]["after"]["exact_change"],
            )
            for key in ("all", "active_both", "not_both", "neither_copied")
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=d.MODES)
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("treatment", choices=("opp", "fork", "sym", "base"))
    p.add_argument("n", type=int, choices=(1, 3))
    p.add_argument("--check", action="store_true")
    a = vars(p.parse_args())
    for task in d.MODES[a.pop("mode")]:
        run(task, **a)
