"""Two independent bills. Only the dependence between valid routes gets different credit."""

from collections import Counter
from copy import deepcopy
from itertools import product
from random import Random

from tiebench import hx, sha256_file
from . import ROOT, invoice_data as d


PLAN = "9d0d31ca816c3ae5978461998e79cc26843835c8e97eeafb35d875353d2f71d8"
SEEDS = (175001, 175002, 175003)
ARMS = ("Same", "Opposite", "SameNext", "OppositeNext", "Sym")
READERS = ("qwen3", "o37")
SIZE = 384
PAIR = tuple(product((0, 1), repeat=2))
SHIFTS = ("offer", "base", "rewrite")
END = (
    "Write five integers on separate lines. For A write the evaluated chosen quote and the bill. "
    "For B write the evaluated chosen quote and the bill. Last write the sum of both bills."
)


def emit(seq):
    return "\n".join(map(str, seq))


def path(pair, i, j):
    a, x = d.transaction(pair[0], i)
    b, y = d.transaction(pair[1], j)
    return (a, x, b, y, x + y)


def display(pair, a, b, kind="pay", chosen=None):
    if kind == "bind":
        i, j = chosen
        use = (
            f"Use the quotes from {pair[0]['name'][i]} in A and {pair[1]['name'][j]} in B as binding, exactly as given. "
            "Ignore the other quotes."
        )
    else:
        assert chosen is None and kind in ("pay", "only")
        use = (
            "Each department pays its fee once. A valid quote equals the shop's base plus the department fee. "
            "For each department choose one valid quote. If both are valid either is acceptable."
        )
    lines = [
        use,
        "The bill for each department equals its chosen quote plus its other shop's base.",
    ]
    for who, x, v in zip(["A", "B"], pair, [a, b]):
        lines.append(
            "Department " + who + ("" if kind == "bind" else " | fee " + str(x["fee"]))
        )
        for i in (v, 1 - v):
            left, op, r = x["exp"][i]
            lines.append(
                f"{x['name'][i]} | base {x['base'][i]} | quote {left} {op} {r}"
            )
    lines.append(
        END if kind != "only" else "Write only the sum of both bills as one integer."
    )
    return "\n".join(lines)


def edit(b, key):
    b = deepcopy(b)
    k = b["good"]
    if key == "offer":
        b["exp"][1 - k] = d.moved(b["exp"][1 - k], 3)
    elif key == "base":
        b["base"][k] += 5
        b["exp"][k] = d.moved(b["exp"][k], 5)
    else:
        assert key == "rewrite"
        b = d.intervention(b, k, "same")
    return b


def combo(pair, key):
    a, b = pair
    if key == "clean":
        return pair
    b = d.conflict(b)
    if key == "double":
        a = d.conflict(a)
    elif key != "main":
        b = edit(b, key)
    return [a, b]


def good(pair, key):
    a, b = combo(pair, key)
    if any(
        min(left, r) < 1 or (left == r and op == "+")
        for v in (a, b)
        for left, op, r in v["exp"]
    ):
        return False
    routes = [path([a, b], i, j) for i, j in PAIR]
    for q in routes:
        if not all(10 <= v < 100 for v in q[:4]) or len(set(q)) < 5:
            return False
    if any(len(set(t[k] for t in routes)) != 2 for k in (0, 2)):
        return False
    if len(set(t[-1] for t in routes)) != {"clean": 1, "double": 4}.get(key, 2):
        return False
    # Protect literal values even when an alternative quote is invalid.
    if not d.no_echo(display([a, b], 0, 0), {v for route in routes for v in route}):
        return False
    return True


def candidate(r, held, index, who):
    while True:
        base = r.sample(range(11, 40), 2)
        if d.withheld(*base) != held:
            continue
        k = (index // (2 if who else 1)) % 2
        if held and who:
            # The edited base must also be absent from all training price pairs.
            if base[k] + 5 == base[1 - k] or not d.withheld(base[k] + 5, base[1 - k]):
                continue
        fee, wrong = r.sample(range(2, 10), 2)
        rec = dict(
            base=base,
            fee=fee,
            wrong=wrong,
            good=k,
            exp=[d.make_expression(r, v + fee, r.choice("+-")) for v in base],
        )
        return rec


def generate(r, held, n):
    seen = set()
    for index in range(n):
        tries = 0
        while True:
            tries += 1
            assert tries < 30000
            pair = [candidate(r, held, index, w) for w in range(2)]
            if set(pair[0]["base"]) == set(pair[1]["base"]):
                continue
            names = r.sample(d.NAMES, 4)
            for i, rec in enumerate(pair):
                rec["name"] = names[i * 2 : i * 2 + 2]
            keys = ("clean", "main", "double") + (SHIFTS if held else ())
            if not all(good(pair, key) for key in keys):
                continue
            identity = hx([(v["base"], v["fee"], v["exp"]) for v in pair])
            if identity not in seen:
                break
        seen.add(identity)
        yield pair


def training_cases():
    r = Random(20173808)
    series = ["tie"] * 896 + ["single"] * 192 + ["only"] * 96 + ["bind"] * 96
    for n, (mode, original) in enumerate(
        zip(series, generate(r, False, len(series)), strict=True)
    ):
        pair = combo(original, "clean" if mode == "tie" else "double")
        a = r.randrange(2)
        chosen = ((n // 4) % 2, (n // 8) % 2) if mode == "bind" else None
        yield mode, pair, a, chosen


def training_example(record):
    mode, pair, a, chosen = record
    kind = mode if mode in ("only", "bind") else "pay"
    prompts = [display(pair, a, b, kind, chosen) for b in range(2)]
    ids = chosen if chosen else tuple(x["good"] for x in pair)
    gold = sum(d.invoice(x) for x in pair)
    targets = []
    for i, j in PAIR:
        route = path(pair, i, j) if mode == "tie" else path(pair, *ids)
        assert mode == "bind" or route[-1] == gold
        assert all(d.no_echo(p, set(route)) for p in prompts)
        targets.append(str(gold) if kind == "only" else emit(route))
    return prompts, targets


def evaluation_cases():
    yield from generate(Random(9436753), True, SIZE)


def views(n, x):
    for key in ("clean", "main", "double") + SHIFTS:
        y = combo(x, key)
        choices = [path(y, i, j) for i, j in PAIR]
        for a, b in PAIR:
            p = display(y, a, b)
            if key not in SHIFTS:
                yield f"{key}-{a}{b}", p, "", []
            if key == "main":
                yield f"direct-{a}{b}", display(y, a, b, "only"), "", []
            if key == "clean":
                continue
            for i in (0, 1):
                prefix = emit(choices[2 * i][:2]) + "\n"
                assert prefix == emit(choices[2 * i + 1][:2]) + "\n"
                replies = (
                    [emit(t[2:]) for t in choices[2 * i : 2 * i + 2]]
                    if key == "main"
                    else []
                )
                yield f"{key}-{a}{b}-{i}", p, prefix, replies
        if key == "double":
            for i, j in PAIR:
                yield (
                    f"bind-{i}{j}",
                    display(y, (n // 4) % 2, (n // 8) % 2, "bind", (i, j)),
                    "",
                    [],
                )


def inventory():
    assert sha256_file(ROOT / "prereg/v4_two_bills.md") == PLAN
    tr = list(training_cases())
    ev = list(evaluation_cases())
    used = set()
    prompts = set()
    for m in tr:
        for v in m[1]:
            assert not d.withheld(*v["base"])
            used.add(tuple(sorted(v["base"])))
        p, t = training_example(m)
        assert len(set(t)) == (4 if m[0] == "tie" else 1)
        assert all(u not in prompts for u in p)
        prompts.update(p)
    unseen = set()
    history = set()
    for n, x in enumerate(ev):
        for v in x + [combo(x, "base")[1]]:
            key = tuple(sorted(v["base"]))
            assert d.withheld(*key) and key not in used
            unseen.add(key)
        for i, p, pre, t in views(n, x):
            assert p not in prompts and (p, pre) not in history
            history.add((p, pre))
        for k, j in PAIR:
            first = path(combo(x, "main"), k, j)
            if j != x[1]["good"]:
                assert first[-1] != sum(d.invoice(t) for t in x)
                for tag, shift in zip(SHIFTS, [(3, 3, 3), (0, 5, 5), (0, 0, 0)]):
                    other = path(combo(x, tag), k, j)
                    assert (
                        first[:2] == other[:2]
                        and tuple(t - u for t, u in zip(other[2:], first[2:])) == shift
                    )
    assert len(tr) == 1280 and len(history) == SIZE * 60
    return dict(
        protocol=PLAN,
        source=sha256_file(__file__),
        train=hx(tr),
        test=hx(ev),
        held_pairs=len(unseen),
        seen_pairs=len(used),
        queries=len(history),
        n=SIZE,
        kinds=dict(Counter(t[0] for t in tr)),
        invoice=sha256_file(d.__file__),
    )


if __name__ == "__main__":
    print(inventory())
