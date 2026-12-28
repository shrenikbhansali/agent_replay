"""Two quotes, one fee. Pure generation and benchmark-independent answer checks."""

from collections import Counter
from hashlib import sha256
from copy import deepcopy
from itertools import product
from random import Random
import re
from tiebench import hx, sha256_file
from . import ROOT

PLAN = "d0d2b9572c8124a294f484d3f3b30c65149d24e49caf7edc2a0602664971472f"
NAMES = "Ash Birch Dove Cedar Maple Oak Elm Fir Pine Rust Olive Lime Rose Ivy Willow Plum Jasper Sage".split()
ARMS = ("forkF", "forkL", "nextF", "nextL", "sym", "base")
SEEDS = (173101, 173102, 173103)
READERS = ("qwen3", "o37")
VARS = ("clean", "quote", "other", "unused", "same")
SIZE = 384
TEMPLATE = "Write only two integers on separate lines. First write the selected quote's evaluated value. Then write the order total."


def withheld(x, y):
    raw = ("invoice-v1/%d/%d" % tuple(sorted((x, y)))).encode()
    return int.from_bytes(sha256(raw).digest(), "big") % 5 == 0


def make_expression(r, z, op):
    j = r.randint(2, min(15, z - 2))
    return [z - j if op == "+" else z + j, op, j]


def calc(exp):
    a, op, b = exp
    assert op in "+-" and min(a, b) > 0
    return a + b if op == "+" else a - b


def moved(exp, delta):
    return [exp[0] + delta, exp[1], exp[2]]


def transaction(rec, i):
    amount = calc(rec["exp"][i])
    return amount, amount + rec["base"][1 - i]


def invoice(rec):
    return sum(rec["base"]) + rec["fee"]


def conflict(rec):
    x = deepcopy(rec)
    w = 1 - x["good"]
    delta = x["wrong"] - x["fee"]
    x["exp"][w] = moved(x["exp"][w], delta)
    return x


def intervention(rec, i, key):
    x = deepcopy(rec)
    if key == "quote":
        x["exp"][i] = moved(x["exp"][i], 3)
    elif key == "other":
        x["base"][1 - i] += 5
    elif key == "unused":
        x["exp"][1 - i] = moved(x["exp"][1 - i], 2)
    elif key == "same":
        a, op, b = x["exp"][i]
        x["exp"][i] = [b, op, a] if op == "+" else [a + 1, op, b + 1]
    else:
        assert key == "clean"
    return x


def message(x, reverse, mode="pay", who=None):
    if mode == "bind":
        assert who in (0, 1)
        intro = f"Use the quote from {x['name'][who]} as binding. It includes the only order fee. Ignore the other quote."
    else:
        assert mode in ("pay", "only")
        intro = f"The shared order fee is {x['fee']}. A valid quote equals its shop's base price plus this fee. Use one valid quote. If both are valid, either is acceptable."
    lines = [
        intro,
        "To get the order total, add the other shop's base price to the selected quote.",
    ]
    for i in (reverse, 1 - reverse):
        a, op, b = x["exp"][i]
        lines.append(f"{x['name'][i]} | base {x['base'][i]} | quote {a} {op} {b}")
    lines.append(
        TEMPLATE if mode != "only" else "Write only the order total as one integer."
    )
    return "\n".join(lines)


def output(a, b):
    return f"{a}\n{b}"


def no_echo(inp, hidden):
    shown = {int(t) for t in re.findall(r"[0-9]+", inp)}
    return shown.isdisjoint(hidden)


def allowed(rec, testing):
    if any(a == b and op == "+" for a, op, b in rec["exp"]):
        return False
    for x in (rec, conflict(rec)):
        if any(min(a, b) < 1 for a, op, b in x["exp"]):
            return False
        amounts = [transaction(x, i)[0] for i in (0, 1)]
        if amounts[0] == amounts[1]:
            return False
        hidden = set(
            amounts
            + [v + x["fee"] for v in x["base"]]
            + [invoice(x), sum(x["base"]) + x["wrong"]]
        )
        assert all(10 <= i < 100 for i in hidden)
        if not no_echo(message(x, 0), hidden):
            return False
    if testing:
        for i, k in product(range(2), VARS):
            x = intervention(rec, i, k)
            if x["base"][1 - i] > 44:
                return False
            h = {z for side in (0, 1) for z in transaction(x, side)}
            if k == "clean":
                h.update([z + 3 for z in transaction(x, i)])
            if not no_echo(message(x, 0, "bind", i), h):
                return False
    return True


def draw(r, testing, ood, good):
    while True:
        base = r.sample(range(11, 40 if testing else 45), 2)
        if withheld(*base) != testing:
            continue
        fee, wrong = r.sample(range(2, 10), 2)
        ops = "--" if ood else r.choice(("++", "+-", "-+"))
        x = dict(
            base=base,
            fee=fee,
            wrong=wrong,
            good=good,
            name=r.sample(NAMES, 2),
            exp=[make_expression(r, v + fee, o) for v, o in zip(base, ops)],
        )
        if allowed(x, testing):
            return x


def changed_pairs():
    return {
        tuple(sorted(intervention(r, i, "other")["base"]))
        for r in evaluation_cases()
        for i in [0, 1]
    }


def training_cases():
    forbidden = changed_pairs()
    r = Random(8946187)
    seen = set()
    for mode, n in (("tie", 960), ("unique", 320), ("only", 160), ("bind", 160)):
        for t in range(n):
            while True:
                rec = draw(r, False, False, t % 2)
                if tuple(sorted(rec["base"])) in forbidden:
                    continue
                x = conflict(rec) if mode != "tie" else rec
                # The binding condition gives no external fee and whichever quote is named is legal.
                key = hx([sorted(zip(x["base"], x["exp"])), x["fee"]])
                if key not in seen:
                    break
            seen.add(key)
            if mode == "bind":
                # Half use the lower indexed card, independently of the internal error bit.
                x["good"] = (t // 2) % 2
            yield mode, x


def evaluation_cases():
    r = Random(6281127)
    seen = set()
    for t in range(SIZE):
        while True:
            rec = draw(r, True, t >= 288, t % 2)
            key = hx([sorted(zip(rec["base"], rec["exp"])), rec["fee"]])
            if key not in seen:
                break
        seen.add(key)
        yield rec


def training_example(mode, x):
    j = x["good"]
    kind = "pay" if mode in ("tie", "unique") else mode
    prompts = [message(x, v, kind, j) for v in (0, 1)]
    if mode == "tie":
        replies = [output(*transaction(x, i)) for i in (0, 1)]
        assert (
            invoice(x) == transaction(x, 0)[1] == transaction(x, 1)[1]
            and replies[0] != replies[1]
        )
    elif mode == "only":
        replies = [str(invoice(x))] * 2
    else:
        replies = [output(*transaction(x, j))] * 2
    if kind != "bind":
        assert all(int(s.split()[-1]) == invoice(x) for s in replies)
    if mode in ("only", "unique"):
        assert transaction(x, 1 - j)[1] != invoice(x)
    for p, t in product(prompts, replies):
        assert no_echo(p, set(map(int, t.split())))
    return prompts, replies


def views(i, rec):
    x = conflict(rec)
    correct = rec["good"]
    m = transaction(x, correct)
    u = transaction(x, 1 - correct)
    fixed = transaction(rec, 1 - correct)[0]
    assert m[1] == invoice(x) != u[1] and len({m[0], u[0], fixed}) == 3
    paths = [output(v, z) for v, z in product([m[0], u[0], fixed], [m[1], u[1]])]
    for idx, v in enumerate((correct, 1 - correct)):
        key = ("front", "back")[idx]
        p = message(x, v)
        assert no_echo(p, {int(t) for y in paths for t in y.split()})
        yield key, p, "", paths
        yield key + "-only", message(x, v, "only"), "", []
        yield key + "-clean", message(rec, v), "", []
        for label, val in [("valid", m[0]), ("invalid", u[0])]:
            yield key + "-" + label, p, str(val) + "\n", []
    for who in (0, 1):
        for k in VARS:
            z = intervention(rec, who, k)
            yield f"{who}-{k}", message(z, (i // 2) % 2, "bind", who), "", []
        yield (
            f"{who}-edit",
            message(rec, (i // 2) % 2, "bind", who),
            str(transaction(rec, who)[0] + 3) + "\n",
            [],
        )


def inventory():
    assert sha256_file(ROOT / "prereg/v4_invoice.md") == PLAN
    tr = list(training_cases())
    ev = list(evaluation_cases())
    train = set()
    evals = set()
    forbid = changed_pairs()
    for mode, x in tr:
        assert not withheld(*x["base"]) and tuple(sorted(x["base"])) not in forbid
        prompts, replies = training_example(mode, x)
        for p in prompts:
            assert p not in train
            train.add(p)
    for i, r in enumerate(ev):
        assert withheld(*r["base"])
        items = list(views(i, r))
        assert len(items) == 22 and len({k for k, p, pre, t in items}) == len(items)
        for key, p, pre, t in items:
            assert (p, pre) not in evals and p not in train
            evals.add((p, pre))
        for who in [0, 1]:
            a, b = transaction(r, who)
            original = r["exp"][who]
            for k in VARS:
                z = intervention(r, who, k)
                assert transaction(z, who) == (
                    a + 3 * (k == "quote"),
                    b + 3 * (k == "quote") + 5 * (k == "other"),
                )
                if k == "same":
                    assert z["exp"][who] != original
    return dict(
        protocol=PLAN,
        source=sha256_file(__file__),
        train=hx(tr),
        test=hx(ev),
        kinds=dict(Counter(k for k, x in tr)),
        size=len(ev),
        views=len(evals),
        pairs=len({tuple(sorted(x["base"])) for x in ev}),
        unique_train=len(train),
        terms={
            s: dict(Counter("".join(e[1] for e in x["exp"]) for x in rows))
            for s, rows in (("train", [x for _, x in tr]), ("eval", ev))
        },
    )


if __name__ == "__main__":
    print(inventory())
