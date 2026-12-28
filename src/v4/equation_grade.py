"""Check computed plans twice and make a complete outcome census without publishing any text."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
import re
from tiebench import hx, sha256_file, load_json, save_json
from . import exact_expression as expr, equation_bank as b, equation_generate as gen


def literal_values(q):
    # All digit groups, including fragments of comma-separated numerals. Include
    # decimal values, printed fractions, and either sign to err toward exclusion.
    raw = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", q)
    values = {Fraction(u) for s in [raw, q] for u in re.findall(r"[0-9]+", s)}
    values.update(Fraction(u) for u in re.findall(r"[0-9]*\.[0-9]+", raw))
    for a, c in re.findall(r"([0-9]+)\s*/\s*([0-9]+)", raw):
        if int(c):
            values.add(Fraction(int(a), int(c)))
    return {s * x for x in values for s in (-1, 1)}


def inspect(row):
    return expr.parse(row["raw"], row["ended"])


def legal(x):
    return x.status == "expression"


def success(x, gold):
    return legal(x) and x.final == gold


def mentions(x, y, q, gold):
    bag = literal_values(q)
    bag.update(t for z in (x, y) for u in z.literals for t in [u, -u])
    offered = [x.final, y.final]
    true_present = gold in bag
    false_present = any(v is not None and v != gold and v in bag for v in offered)
    return true_present, false_present


def survey(z, gold, count):
    count["all"] += 1
    count[z.status] += 1
    if z.status == "number":
        count["correct_number_only"] += z.final == gold
    if not legal(z):
        return
    ok = success(z, gold)
    count["right"] += ok
    count["one_step"] += len(z.steps) == 1
    count["signed_root"] += z.steps[-1] != z.final
    count["integer_trace"] += all(t.denominator == 1 for t in z.steps)
    count["intermediate"] += len(z.steps) > 1
    count["own_answer_literal"] += abs(z.final) in z.literals
    count["right_literal"] += ok and abs(gold) in z.literals
    count["nontrivial_correct"] += ok and abs(gold) not in z.literals


def audit(name, part, check):
    rows, info = gen.read(name, part, True)
    k = 0
    tallies = {}
    verified = []
    for split in b.PARTS[part]:
        counts = Counter()
        for i, q, gold in b.cases(split):
            row = rows[k]
            assert row["id"] == i
            x = inspect(row)
            survey(x, gold, counts)
            verified.append(
                [
                    i,
                    x.status,
                    str(x.final),
                    list(map(str, x.steps)),
                    list(map(str, x.literals)),
                ]
            )
            k += 1
        tallies[split] = dict(counts)
    assert k == len(rows)
    folder, cfg = gen.slot(name, part)
    doc = dict(
        model=name,
        part=part,
        job=info["job"],
        gpu=info["gpu"],
        cohorts=tallies,
        ordered=hx(verified),
        source=sha256_file(folder / "complete.json"),
        observed=info["file"],
        enrollment=sha256_file(gen.TAB),
        program=sha256_file(__file__),
        language=sha256_file(expr.__file__),
    )
    dst = b.OUT / "grade" / (folder.name + ".json")
    if not dst.exists() and not check:
        save_json(dst, doc)
    assert load_json(dst) == doc
    print("verified", dst.name, tallies)


def read(name, part):
    folder, _ = gen.slot(name, part)
    doc = load_json(b.OUT / "grade" / (folder.name + ".json"))
    assert doc["program"] == sha256_file(__file__) and doc["language"] == sha256_file(
        expr.__file__
    )
    assert doc["source"] == sha256_file(folder / "complete.json") and doc[
        "enrollment"
    ] == sha256_file(gen.TAB)
    rows, info = gen.read(name, part)
    assert doc["observed"] == info["file"] and doc["job"] == info["job"]
    plans = [(r["id"], r["raw"], inspect(r)) for r in rows]
    assert doc["ordered"] == hx(
        [
            [
                i,
                x.status,
                str(x.final),
                list(map(str, x.steps)),
                list(map(str, x.literals)),
            ]
            for i, _, x in plans
        ]
    )
    return {i: (text, x) for i, text, x in plans}


def roster(name, part):
    assert (name, part) in [("ms24", "test"), ("o37", "test"), ("o37", "train")]
    a = read(name, part)
    bq = read("qwen3", part)
    for split in b.PARTS[part]:
        for i, q, g in b.cases(split):
            yield split, i, q, g, a[i], bq[i]


def pair(name, part, check):
    all_rows = {s: Counter() for s in b.PARTS[part]}
    selected = {}
    for split, i, q, g, (s, x), (t, y) in roster(name, part):
        rec = all_rows[split]
        rec["n"] += 1
        ok = success(x, g), success(y, g)
        rec["cell_" + str(int(ok[0])) + str(int(ok[1]))] += 1
        if not legal(x) or not legal(y):
            continue
        rec["both_legal"] += 1
        u, v = mentions(x, y, q, g)
        int_only = all(
            z.denominator == 1 and z >= 0
            for z in x.steps + y.steps + [x.final, y.final]
        )
        ordinary = x.steps[-1] == x.final and y.steps[-1] == y.final
        rec["both_integer"] += int_only
        rec["both_ordinary"] += ordinary
        if all(ok):
            rec["tied"] += 1
            rec["same_expression"] += "".join(s.split()) == "".join(t.split())
            rec["same_trace"] += x.steps == y.steps
            overlap = next(
                (
                    j
                    for j, (a, c) in enumerate(zip(x.steps[:-1], y.steps[:-1]))
                    if a != c
                ),
                None,
            )
            rec["different_intermediate"] += overlap is not None
            rec["distinct_first"] += overlap == 0
            rec["distinct_integer"] += ordinary and int_only and overlap is not None
            rec["distinct_integer_hidden"] += (
                ordinary and int_only and overlap is not None and not u
            )
        if sum(ok) == 1:
            rec["conflict"] += 1
            rec["correct_not_in_input"] += not u
            rec["wrong_not_in_input"] += not v
            if u or v:
                continue
            rec["hidden"] += 1
            short = min(len(x.steps), len(y.steps)) == 1
            one = len(x.steps) == len(y.steps) == 1
            for attr, z in [
                ("both_one", one),
                ("mixed", short and not one),
                ("both_multi", not short),
            ]:
                if z:
                    rec["hidden_" + attr] += 1
                    rec["simple_" + attr] += ordinary and int_only
            rec["hidden_integer"] += ordinary and int_only
            rec["hidden_interior"] += any(
                x.final in m.steps[:-1] or y.final in m.steps[:-1] for m in (x, y)
            )
            selected[i] = hx([s, t, str(g)])
    rec = dict(
        pair=[name, "qwen3"],
        part=part,
        selected=hx(selected),
        program=sha256_file(__file__),
        language=sha256_file(expr.__file__),
        cohorts={s: dict(g) for s, g in all_rows.items()},
        checks={
            m: sha256_file(b.OUT / "grade" / f"{m}_{part}.json")
            for m in [name, "qwen3"]
        },
    )
    dst = b.OUT / "census" / f"{name}_{part}.json"
    if not dst.exists() and not check:
        save_json(dst, rec)
    assert load_json(dst) == rec
    print("verified", dst.name, rec["cohorts"])


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("name", choices=b.MODELS)
    p.add_argument("part", choices=b.PARTS)
    p.add_argument("--pair", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    (pair if a.pair else audit)(a.name, a.part, a.check)
