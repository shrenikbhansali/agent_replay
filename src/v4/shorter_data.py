"""Prefer shorter or longer passing arithmetic, then exchange burdens within item."""

from argparse import ArgumentParser
from collections import Counter
from tiebench import hx, load_json, save_json, sha256_file
from . import ROOT, RUN, REPORT, trace_data as d, once, path_values as p

PLAN = "eefb1fd5fdda7d852f3d7e54a06ea554e7a8fcafdc045fcad1dc273a8e4769ed"
SEEDS = d.SEEDS
READERS = p.READERS
FITS = ("S", "L", "D", "JS", "JL")
OUT = REPORT / "shorter"
RAW = RUN / "shorter"
MODES = ("normal", "padded", "only")


def valid(reader, arm, seed):
    return reader in READERS and arm in FITS and seed in SEEDS


def path(reader):
    return RAW / "pack" / (reader + ".gz"), OUT / "pack" / (reader + ".json")


def sources(reader):
    assert sha256_file(ROOT / "prereg/v4_shorter_solution.md") == PLAN
    return dict(
        plan=PLAN,
        program=sha256_file(__file__),
        original=d.sources(reader),
        stream=sha256_file(d.path(reader)[1]),
        one=sha256_file(once.BANK),
        other_program=sha256_file(once.__file__),
    )


def assign(tr, seed, arm):
    assert seed in SEEDS and arm in FITS
    choices = []
    n = Counter()
    rows = []
    for uid, views, pair, _ in sorted(tr, key=lambda x: d.order(x[0], "order", seed)):
        display = int(d.order(uid, "display", seed), 16) % 2
        draw = (
            display
            if 2 * int(d.order(uid, "target", seed), 16) < 2**256
            else 1 - display
        )
        if not pair[draw]:
            draw = 1 - draw
        pick = draw
        edit = None
        if all(pair):
            n["ties"] += 1
            n["distinct"] += pair[0] != pair[1]
            if len(pair[0]) != len(pair[1]):
                n["eligible"] += 1
                shorter = int(len(pair[0]) > len(pair[1]))
                n["short_first"] += shorter == display
                n["short_A"] += shorter == 0
                n["draw_short"] += shorter == draw
                if arm != "D":
                    pick = shorter if arm.endswith("S") else 1 - shorter
                    n["differs_draw"] += pick != draw
                    if arm.startswith("J") and pick != draw:
                        j = next(k for k, (x, y) in enumerate(zip(*pair)) if x != y)
                        edit = (j, pair[pick][j], 2)
                        n["edits"] += 1
        n["label_first"] += pick == display
        n["label_A"] += pick == 0
        target = pair[draw if arm.startswith("J") else pick]
        assert target and len(target) + len(views[display]) <= 2048
        rows.append((views[display], target, edit))
        choices.append((uid, display, draw, pick))
    assert len(rows) == 5088 and n["ties"] == 3315 and n["distinct"] == 1139
    return rows, dict(
        steps=318,
        batch=16,
        inputs=sum(len(x) for x, t, e in rows),
        targets=sum(len(t) for x, t, e in rows),
        counts=dict(n),
        assignment=hx(choices),
        contract=hx(rows),
        prefixes=hx([(x, t) for x, t, e in rows]),
        presentation=hx([x for x, t, e in rows]),
    )


def response(tok, expr):
    return len(p.v.labels(tok, p.render(p.trace(expr))))


def transform(item, toks):
    raw = [item["a"], item["b"]]
    k = next((i for i, x in enumerate(raw) if x >= 11 and x % 10), None)
    if k is None:
        return "no_operand", None
    v = raw[k]

    def render(which, kind):
        xs = list(map(str, raw))
        xs[k] = dict(
            plain=str(v),
            pad="( " * 4 + str(v) + " )" * 4,
            expanded=f"({v-v%10} + {v%10})",
        )[kind]
        return f"{xs[0]} {item[which]} {xs[1]}"

    trials = []
    for short in (True, False):
        for pad in (False, True):
            small = "pad" if pad else "plain"
            a = render("yes", small if short else "expanded")
            b = render("no", "expanded" if short else small)
            if any(
                str(item[x]) in item["q"] + " " + a + " " + b
                for x in ["right", "wrong"]
            ):
                return "printed", None
            x, y = [p.g.expr.parse(z) for z in [a, b]]
            assert x.final == item["right"] and y.final == item["wrong"]
            s, t = (x, y) if short else (y, x)
            assert (
                s.steps == [s.final] and t.steps == [v, t.final] and s.final != t.final
            )
            for tok in toks.values():
                if response(tok, s) >= response(tok, t):
                    return "target_length", None
                if pad:
                    left, right = (a, b) if short else (b, a)
                    if len(tok.encode(left, add_special_tokens=False)) <= len(
                        tok.encode(right, add_special_tokens=False)
                    ):
                        return "display_length", None
            trials.append((short, pad, a, b, x, y))
    return "accept", trials


def layout(reader, toks):
    tok = toks[reader]
    rows = []
    counts = {k: Counter() for k in once.TASKS}
    cases, _ = once.materials()
    assert len(cases) == 1255
    prompts = []
    for item in cases:
        uid = item["id"]
        task = uid.split("-")[0]
        tag, trials = transform(item, toks)
        counts[task][tag] += 1
        if trials is None:
            continue
        for short, pad, a, b, x, y in trials:
            for variant in ["padded"] if pad else ["normal", "only"]:
                for pos in [0, 1]:
                    left, right = (a, b) if pos == 0 else (b, a)
                    key = f"change:{uid}:{variant}:{int(short)}:{pos}"
                    prompt = p.display(
                        item["q"],
                        left,
                        right,
                        "only" if variant == "only" else "choose",
                    )
                    prompts.append([key, p.v.encode(tok, reader, prompt)])
                    rows.append(
                        [
                            key,
                            task,
                            uid,
                            variant,
                            int(short),
                            pos,
                            p.render(p.trace(x)),
                            p.render(p.trace(y)),
                            int(item["unique"]),
                        ]
                    )
    assert len(rows) == 12 * sum(x["accept"] for x in counts.values()) > 0
    return rows, prompts, {k: dict(v) for k, v in counts.items()}


def original(reader, tok, ev):
    roster = []
    tally = {}
    index = dict(ev)
    for task, i, q, gold, (s, x), (t, y) in p.g.roster("o37", "test"):
        hidden = p.conflict(q, gold, x, y)
        a, b = (x, y) if x.final == gold else (y, x)
        right = p.render(p.trace(a)) if hidden else str(gold)
        wrong = p.render(p.trace(b)) if hidden else ""
        val = -1
        if hidden:
            u, v = response(tok, a), response(tok, b)
            if u != v:
                val = int(u < v)
        n = tally.setdefault(task, Counter())
        n["n"] += 1
        n["hidden"] += hidden
        n["short"] += val == 1
        n["long"] += val == 0
        for j, (left, r) in enumerate(((s, t), (t, s))):
            key = f"{i}:{j}"
            assert index[key] == p.v.encode(
                tok, reader, p.display(q, left, r, "choose")
            )
            pos = int(j != int(y.final == gold))
            roster.append([key, task, i, "original", val, pos, right, wrong, 1])
    assert (
        len(roster) == len(ev) == 16058
        and sum(v["hidden"] for v in tally.values()) == 924
    )
    return roster, {k: dict(v) for k, v in tally.items()}


def enroll(reader, check=False):
    inputs = sources(reader)
    tr, ev, proof = d.load(reader)
    toks = p.tokenizers(READERS)
    rows, displays, counts = layout(reader, toks)
    source, panels = original(reader, toks[reader], ev)
    private, public = path(reader)
    tests = ev + displays
    assert (
        len(set(i for i, x in tests)) == len(tests)
        and max(len(x) for i, x in tests) < 2048
    )
    record = [displays, source + rows]
    if not private.exists() and not check:
        d.cache.write(private, record)
    assert list(d.cache.decode(private)) == record
    schedule = {}
    for s in SEEDS:
        z = {a: assign(tr, s, a)[1] for a in FITS}
        assert z["D"]["contract"] == proof["arms"][str(s)]["p50"]["contract"]
        assert len({r["presentation"] for r in z.values()}) == 1
        assert z["JS"]["prefixes"] == z["JL"]["prefixes"] == z["D"]["prefixes"]
        assert (
            z["JS"]["counts"]["edits"] + z["JL"]["counts"]["edits"]
            == z["S"]["counts"]["eligible"]
        )
        assert z["L"]["targets"] > z["D"]["targets"] > z["S"]["targets"]
        assert z["D"]["counts"]["eligible"] == dict(o37=795, qwen3=930)[reader]
        schedule[str(s)] = z
    rec = dict(
        reader=reader,
        data=inputs,
        encoded=sha256_file(private),
        arms=schedule,
        order=hx(tests),
        n=len(tests),
        eligibility=counts,
        within=hx(rows),
        between=panels,
    )
    if not public.exists() and not check:
        save_json(public, rec)
    assert load_json(public) == rec
    print(reader, counts, panels, hx(rec), flush=True)


def load(reader):
    private, public = path(reader)
    ref = load_json(public)
    assert ref["data"] == sources(reader) and ref["encoded"] == sha256_file(private)
    tr, ev, _ = d.load(reader)
    extra, _ = list(d.cache.decode(private))
    assert hx(ev + extra) == ref["order"]
    return tr, ev + extra, ref


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("reader", choices=READERS)
    parser.add_argument("--check", action="store_true")
    enroll(**vars(parser.parse_args()))
