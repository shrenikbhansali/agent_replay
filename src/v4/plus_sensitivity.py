"""Post hoc stress test of grade repeatability for the new solver lineup.

A program with exactly the same text can be run in separate jobs. Drop
every problem with any differing pass status among those copies. Also
require the benchmark's own reference to pass. The filter sees model
outcomes, so retain the unconditional prospective comparison as primary.
"""

from collections import defaultdict
import argparse
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import report_plus as p

w = p.w


def stability(index):
    unreliable = {i for (i, _), states in index.items() if len(states) > 1}
    return unreliable, dict(
        strings=len(index),
        differing=sum(len(x) > 1 for x in index.values()),
        tasks=len(unreliable),
    )


def report(check=False):
    index = defaultdict(set)
    inputs = {}
    panel, stage, n = "fresh", "next", 3
    loaded = {}
    for key in p.solvers.PAIRS[panel]:
        answers, grades, _ = p.solvers.solutions(key)
        for i, (z, g) in enumerate(zip(answers, grades, strict=True)):
            if p.clean(z):
                index[i, p.clean(z)].add(g["pass_both"])
    for r in w.READERS:
        src = w.OUT / f"{panel}_{r}_{stage}_{n}s.json"
        prev = load_json(src)
        inputs[r] = sha256_file(src)
        data, receipts, prompts, repeats, _ = p.collect(panel, r, stage, n)
        assert receipts == prev["inputs"] and repeats == prev["discordant_copies"]
        assert prev["question_digests"] == prompts
        loaded[r] = data
        for name in receipts:
            content = load_json(w.LIVE / name / "grades.json")
            for tag in w.PRIMARY:
                for i, z, g in zip(
                    content["ix"],
                    content["programs"][tag],
                    content["results"][tag],
                    strict=True,
                ):
                    if p.clean(z):
                        index[i, p.clean(z)].add(g["pass_both"])
    unreliable, stats = stability(index)
    ret = {}
    for r, (dataset, ok, valid, scores, copies) in loaded.items():
        use = valid & ~np.isin(np.arange(len(dataset)), list(unreliable))
        ret[r] = {}
        for key, sample in p.m.results(
            dataset, ok, use, scores, copies, stage, True
        ).items():
            assert (
                sample["main"]
                == load_json(w.OUT / f"{panel}_{r}_{stage}_{n}s.json")["results"][key][
                    "main"
                ]
            )
            ret[r][key] = sample["references"]
            z = sample["references"]["scores"]
            print(
                r,
                key,
                z["n"],
                [round(v["point"], 2) for v in z["estimates"].values()],
                z["primary"],
                z["stringent"],
            )
    out = w.OUT / "fresh_stability_3s.json"
    val = dict(
        sources=inputs,
        script=sha256_file(__file__),
        summary=stats,
        results=ret,
    )
    if not check:
        save_json(out, val)
    assert load_json(out) == val
    print(stats, sha256_file(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    report(**vars(parser.parse_args()))
