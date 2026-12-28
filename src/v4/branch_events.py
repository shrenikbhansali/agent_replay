"""Supplementary distinct problem counts and stricter grading for the branch experiment.

The primary decisions are frozen in report_token.py and report_opposition.py.
These post hoc summaries count the underlying problems once across related fits,
check literal identities and retain the original winning proposal in each grader.
"""

import argparse
import numpy as np

from tiebench import load_json, save_json, sha256_file
from . import REPORT, token_design as d, opposition as o
from .cross_metrics import clean, sampler
from .report_names import read

PAIRS = ("all", "fork", "tail", "next", "opp")


def count(mask):
    return dict(
        n=int(mask.sum()),
        some=int(mask.any(axis=0).sum()),
        every=int(mask.all(axis=0).sum()),
        each=mask.sum(axis=1).tolist(),
    )


def events(grade, strings, good, bad, left):
    """Arrays contain two histories, seeds, three calls (alone, xy, yx) and questions."""
    assert (
        grade.shape == strings.shape
        and grade.ndim == 4
        and grade.shape[0] == 2
        and grade.shape[2] == 3
    )
    assert (
        grade.shape[-1] == len(left) == len(good) == len(bad)
        and np.isin(grade, (0, 1)).all()
    )
    x, y = grade[:, :, 1], grade[:, :, 2]
    win_first = np.where(left, x, y)
    win_last = np.where(left, y, x)
    gap = (win_first[0] - win_last[0] - win_first[1] + win_last[1]) / 2
    both = grade[0, :, 0].astype(bool) & grade[1, :, 0].astype(bool)
    follow = (
        (win_first[0] == 1)
        & (win_last[1] == 1)
        & (win_last[0] == 0)
        & (win_first[1] == 0)
    )
    against = (
        (win_first[0] == 0)
        & (win_last[1] == 0)
        & (win_last[0] == 1)
        & (win_first[1] == 1)
    )
    event = both & follow
    reverse = both & against
    front = np.where(left, strings[:, :, 1], strings[:, :, 2])
    last = np.where(left, strings[:, :, 2], strings[:, :, 1])
    same = (strings[0, :, 0] == strings[1, :, 0]) & (strings[0, :, 0] != "")
    copies = event & (last[0] == bad) & (front[1] == bad) & (bad != "")
    full = copies & (front[0] == good) & (last[1] == good) & (good != "")
    six = full & same & (strings[0, :, 0] == good)
    assert not np.any(event & reverse)
    assert np.all(gap[follow] == 1) and np.all(gap[against] == -1)
    return gap, dict(
        both=both,
        positive=event,
        reverse=reverse,
        copies=copies,
        full_copy=full,
        shared_solo=event & same,
        exact=six,
        without_solo=follow,
        mirror_free=against,
    )


def cached(task, mode, p, ix, reader, arm, links):
    src = o if arm.startswith("opp") else d
    cells = []
    for seed in d.SEEDS:
        (grade, text), _, _, digest = read(p, ix, task, mode, reader, arm, seed, src)
        key = f"{mode}_{reader}_{arm}_{seed}"
        path = f"{src.REPORT_KEY}/checks/{key}.json"
        assert sha256_file(REPORT / path) == digest
        links[path] = digest
        cells.append((grade, text))
    return cells


def values(pair, field, keep):
    grades = []
    words = []
    for arm in pair:
        grades.append(
            [[[r[field] for r in grade[v]] for v in d.VIEWS] for grade, text in arm]
        )
        words.append(
            [[[clean(s) for s in text[v]] for v in d.VIEWS] for grade, text in arm]
        )
    return np.array(grades, int)[..., keep], np.array(words, object)[..., keep]


def task_report(task):
    p, _, _, ix = d.sample_bank(task)
    mode = "python" if task == "apps" else "sql"
    names = d.PAIR[mode]
    ordered = np.array([[clean(p.proposals[m][i]) for i in ix] for m in names], object)
    original = np.array([p.ok[m][ix] for m in names], int)
    assert np.all(original.sum(0) == 1)
    links = {}
    cache = {
        (r, c): [cached(task, mode, p, ix, r, c + k, links) for k in ("F", "L")]
        for r in d.READERS
        for c in PAIRS
    }
    fields = ("pass", "strict", "replay") if mode == "python" else ("success", "strict")
    evaluation = {}
    for field in fields:
        check = np.array([[int(p.by_model[m][i][field]) for i in ix] for m in names])
        keep = (check == original).all(axis=0)
        if field == fields[0]:
            assert keep.all()
        left = original[0, keep].astype(bool)
        good = np.where(left, ordered[0, keep], ordered[1, keep])
        bad = np.where(left, ordered[1, keep], ordered[0, keep])
        strata = p.cluster[ix][keep]
        stats = sampler(strata)
        summaries = {}
        for c in PAIRS:
            two = []
            writers = {}
            for r in d.READERS:
                y, s = values(cache[r, c], field, keep)
                effect, masks = events(y, s, good, bad, left)
                rates = stats(effect)
                details = {k: count(v) for k, v in masks.items()}
                writers[r] = dict(
                    gap=rates,
                    counts=details,
                    net=stats(masks["positive"] * 1.0 - masks["reverse"]),
                )
                if field == fields[0]:
                    file = (
                        f"opposition/{task}_{r}_3s_fork.json"
                        if c == "opp"
                        else f"token/{task}_{r}_full_3s.json"
                    )
                    expected = load_json(REPORT / file)
                    q = (
                        expected["pairs"][c]["summary"]
                        if c == "opp"
                        else expected["scores"]["pairs"][c]
                    )
                    for k in ("positive", "reverse", "both", "copies"):
                        assert details[k]["each"] == q[k]["counts"]
                    for k in ("point", "per_seed", "simultaneous6"):
                        np.testing.assert_allclose(q["gap"][k], rates[k])
                    links[file] = sha256_file(REPORT / file)
                two.append(masks)
            combined = {}
            for key in two[0]:
                block = np.stack([v[key] for v in two])
                merged = count(block.reshape(-1, len(left)))
                merged["in_both_families"] = int(np.sum(block.any(axis=1).all(axis=0)))
                merged["multiple"] = int((block.sum(axis=(0, 1)) >= 2).sum())
                merged["support_groups"] = len(set(strata[block.any(axis=(0, 1))]))
                combined[key] = merged
            summaries[c] = dict(writers=writers, merged=combined)
        evaluation[field] = dict(
            n=int(keep.sum()), groups=len(set(strata)), policies=summaries
        )
    return dict(
        task=task,
        model_order=list(d.READERS),
        primary=fields[0],
        seeds=list(d.SEEDS),
        n=len(ix),
        analysis=sha256_file(__file__),
        sources=links,
        grades=evaluation,
    )


def main(task, check):
    out = task_report(task)
    f = REPORT / "token" / "events" / f"{task}.json"
    if not check:
        save_json(f, out)
    assert load_json(f) == out
    for k, z in out["grades"].items():
        a = z["policies"]["fork"]["merged"]
        print(
            k,
            z["n"],
            a["positive"]["n"],
            a["reverse"]["n"],
            a["positive"]["some"],
            a["exact"]["n"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("bird", "spider", "apps"))
    p.add_argument("--check", action="store_true")
    main(**vars(p.parse_args()))
