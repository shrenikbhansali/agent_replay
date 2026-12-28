"""Check whether a writer beats an oracle that also accepts a bare correct numeral."""

from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from tiebench import save_json, load_json, sha256_file, hx
from . import trace_data as d
from .order_inputs import digest

OUTPUT = d.OUT / "correction" / "numerals.json"
PACK = d.RAW / "correction" / "numerals.npz"
FLAGS = (
    "valid0",
    "valid1",
    "expr0",
    "expr1",
    "key0",
    "key1",
    "number0",
    "number1",
    "executable",
    "permissive",
    "copied_token",
    "both_bad_unseen",
    "distinct",
    "literals",
)


def cohort():
    tasks = defaultdict(list)
    for task, uid, q, gold, (rawx, x), (rawy, y) in d.g.roster("o37", "test"):
        both = x, y
        valid = [d.g.legal(z) for z in both]
        ok = [d.g.success(z, gold) for z in both]
        same = [z.final == gold for z in both]
        num = [z.status == "number" for z in both]
        assert all(
            ((g and f) or (n and f)) == f and (v and f) == g
            for g, f, v, n in zip(ok, same, valid, num)
        )
        a, b = d.g.mentions(x, y, q, gold)
        clear = (
            all(valid)
            and not any(ok)
            and not a
            and all(gold not in z.steps for z in both)
            and d.p.number(gold) not in q + "\n" + rawx + "\n" + rawy
        )
        copies = [gold in d.g.literal_values(s) for s in [rawx, rawy]]
        offered = any(same)
        tasks[task].append(
            (
                uid,
                [
                    *valid,
                    *ok,
                    *same,
                    *num,
                    any(ok),
                    offered,
                    any(copies),
                    clear,
                    clear and not b and x.final != y.final,
                    gold in d.g.literal_values(q),
                ],
            )
        )
    return tasks


def main(check=False):
    items = cohort()
    matrices = {}
    panels = {}
    receipt = load_json(d.p.OUT / "checks" / "qwen3_base_174001.json")
    for task, rows in items.items():
        identity = hx([i for i, y in rows])
        assert receipt["panels"]["o37_" + task]["enrollment"] == identity
        m = matrices[task] = np.array([y for i, y in rows], np.uint8)
        flags = dict(zip(FLAGS, m.T))
        for j, name in enumerate(("o37", "qwen3")):
            ref = load_json(d.g.b.OUT / "grade" / f"{name}_test.json")["cohorts"][task]
            assert flags["expr" + str(j)].sum() == ref["right"]
            assert flags["number" + str(j)].sum() == ref.get("number", 0)
            assert flags["key" + str(j)].sum() == ref["right"] + ref.get(
                "correct_number_only", 0
            )
        assert np.all(flags["permissive"] >= flags["executable"])
        panels[task] = dict(
            n=len(rows), enrollment=identity, counts=dict(zip(FLAGS, m.sum(0).tolist()))
        )
        print(task, panels[task]["counts"])
    if not check and not PACK.exists():
        PACK.parent.mkdir(exist_ok=True)
        np.savez_compressed(PACK, **matrices)
    with np.load(PACK, allow_pickle=False) as stream:
        assert set(stream.files) == set(matrices) and all(
            np.array_equal(stream[k], v) for k, v in matrices.items()
        )
    report = dict(
        flags=list(FLAGS),
        analysis=panels,
        program=sha256_file(__file__),
        parser=sha256_file(d.g.__file__),
        bank=sha256_file(d.g.b.OUT / "census" / "o37_test.json"),
        digest=digest(matrices),
        measured=sha256_file(PACK),
    )
    if not check and not OUTPUT.exists():
        save_json(OUTPUT, report)
    assert load_json(OUTPUT) == report
    print(hx(report))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--check", action="store_true")
    main(**vars(p.parse_args()))
