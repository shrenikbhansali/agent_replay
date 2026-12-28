"""Read the archived EvalPlus executions, without executing proposed programs."""

import argparse

import numpy as np
from tiebench import sha256_file, load_json, save_json, hx
from . import plus_writer as w, plus_metrics as m, plus_generate as solvers
from .cross_metrics import clean


def collect(panel, r, stage, n):
    cohorts = m.treatments(stage)
    tasks, pair, ok, conflict = w.load(panel)
    dataset = np.array([row["task"] for row in tasks])
    ok = np.array(ok, int).T
    _, valid = w.d.private()
    keys = conflict if panel != "fresh" else list(range(len(tasks)))
    valid = np.array(valid, bool)[keys]
    receipts = {}
    consistency = {}
    reference = None
    scores = {}
    copies = {}
    replays = {}
    discord = {}
    for arm in sum(cohorts.values(), ()):
        trials = []
        first = []
        exact = []
        for seed in w.tc.SEEDS[: 1 if arm == "base" else n]:
            folder, cfg, _, _, _ = w.station(panel, r, arm, seed)
            receipt = w.receipt(folder)
            proof = load_json(receipt)
            assert proof == load_json(folder / "checked.json")
            assert (
                proof["config"] == cfg
                and proof["job"] != proof["verifier"]
                and proof["verified"]
            )
            assert proof["complete"] == sha256_file(folder / "complete.json")
            assert proof["grades"] == sha256_file(folder / "grades.json")
            archive = load_json(folder / "complete.json")
            hist = archive["train"]
            assert cfg == archive["config"] and archive["ordering"] == hx(keys)
            if arm != "base":
                assert proof["learned"]["schedule"] == hx(hist["contract"])
                assert proof["learned"]["initial"] == hist["initial"]
                assert consistency.setdefault(seed, hist["initial"]) == hist["initial"]
            expected = [proof["cost"][j]["prompts_digest"] for j in w.PRIMARY]
            reference = reference or expected
            assert expected == reference
            item = load_json(folder / "grades.json")
            assert item["ix"] == keys
            answers = []
            single = []
            matches = []
            who = folder.name
            for tag in w.PRIMARY:
                grades = item["results"][tag]
                terms = item["programs"][tag]
                caps = item["caps"][tag]
                assert len(grades) == len(terms) == len(caps) == len(keys)
                ref = proof["cost"][tag]
                assert ref["n"] == len(keys) and ref["passed"] == sum(
                    t["pass_both"] for t in grades
                )
                assert (
                    sum(caps) == ref["capped"]
                    and sum(not x["stable"] for x in grades) == ref["discrepancies"]
                )
                copy = []
                different = 0
                for i, attempt, capped, grade in zip(
                    keys, terms, caps, grades, strict=True
                ):
                    assert grade["pass_both"] == (
                        grade["first"] == grade["second"] == "pass"
                    )
                    assert grade["stable"] == (grade["first"] == grade["second"])
                    z = clean(attempt)
                    identified = [s for s in (0, 1) if z and z == clean(pair[i][s])]
                    if identified and any(
                        int(grade["pass_both"]) != ok[s, i] for s in identified
                    ):
                        different += 1
                    copy.append(
                        identified[0] if len(identified) == 1 and not capped else -1
                    )
                discord.setdefault(who, {})[tag] = different
                matches.append(copy)
                answers.append([g["pass_both"] for g in grades])
                single.append([g["first"] == "pass" for g in grades])
            receipts[who] = sha256_file(receipt)
            trials.append(answers)
            first.append(single)
            exact.append(matches)
        scores[arm] = np.asarray(trials if arm != "base" else trials * n, int)
        replays[arm] = np.asarray(first if arm != "base" else first * n, int)
        copies[arm] = np.asarray(exact if arm != "base" else exact * n, int)
    return (
        (dataset[keys], ok[:, keys], valid, scores, copies),
        receipts,
        reference,
        discord,
        replays,
    )


def report(panel, reader, stage, n, check):
    arrays, receipts, prompts, discord, replays = collect(panel, reader, stage, n)
    dataset, ok, valid, scores, copies = arrays
    summary = m.results(*arrays, stage, full=panel == "fresh")
    pair = solvers.PAIRS[panel]
    tasks, pairs, success, conflict = w.load(panel)
    by_task = {}
    for task in w.d.TASKS:
        ix = [i for i, t in enumerate(tasks) if t["task"] == task]
        a, b = np.array(success, int)[ix].T
        by_task[task] = dict(
            n=len(ix),
            passes=[int(a.sum()), int(b.sum())],
            both=int((a * b).sum()),
            neither=int(((1 - a) * (1 - b)).sum()),
            oracle=int(np.maximum(a, b).sum()),
            conflicts=int((a != b).sum()),
            duplicates=sum(clean(pairs[i][0]) == clean(pairs[i][1]) for i in ix),
        )
    tests = {k: v["main"]["scores"] for k, v in summary.items()}
    altered = {a: int(np.sum(y != replays[a])) for a, y in scores.items()}
    seen = dict(
        protocol=w.d.PROTOCOL,
        stage=stage,
        tasks=by_task,
        reader=reader,
        panel=panel,
        pair=list(pair),
        solvers={k: solvers.solutions(k)[2] for k in pair},
        source=sha256_file(__file__),
        metrics=sha256_file(m.__file__),
        procedure=sha256_file(w.__file__),
        inputs=receipts,
        question_digests=prompts,
        discordant_copies=discord,
        first_replay_changes=altered,
        seeds=list(w.tc.SEEDS[:n]),
        results=summary,
    )
    for tag, res in tests.items():
        if res:
            print(
                panel,
                reader,
                tag,
                res["n"],
                {k: round(v["point"], 2) for k, v in res["estimates"].items()},
                "events",
                res["events"]["First"]["forward"]["event"]["n"],
            )
    out = w.OUT / f"{panel}_{reader}_{stage}_{n}s.json"
    if not check:
        save_json(out, seen)
    assert load_json(out) == seen
    print(sha256_file(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=w.PAIRS)
    p.add_argument("reader", choices=w.READERS)
    p.add_argument("stage", choices=m.CUTOFF)
    p.add_argument("n", type=int, choices=(1, 3))
    p.add_argument("--check", action="store_true")
    report(**vars(p.parse_args()))
