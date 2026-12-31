"""Private token enrollments, matched numerical targets and independent advice draws."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import product
import os

from tiebench import hx, load_json, save_json, sha256_file
from . import trace_data as td, suggestion_gate as gate, inherit_inputs, path_check

p = td.p
HOME = gate.HOME
SEEDS = tuple(range(270101, 270106))
READERS = ("qwen3", "o37")
SOURCES = ("tie", *gate.e.MODELS)
TIES = ("follow", "oppose", "mixed", "sharedfollow", "sharedoppose")
LOGGED = ("keep", "redraw", "remove")
TASKS = ("gsm", "svamp", "tab")
DISPLAYS = tuple(product(range(2), repeat=2))


def key(uid, label, seed=0):
    return hx(["advice-v1", uid, label, seed])


def bit(uid, label, seed=0):
    return int(key(uid, label, seed), 16) % 2


def display(uid, seed=0):
    return bit(uid, "front", seed), bit(uid, "label", seed)


def text(q, pair, front, flip, cue, alt=False):
    letters = "BA" if flip else "AB"
    lines = [
        p.CONSIDER + " " + p.RULE,
        "Problem:\n" + q,
        f"{letters[0]}. {pair[front]}",
        f"{letters[1]}. {pair[1-front]}",
    ]
    if cue is not None:
        letter = "AB"[cue]
        lines.append(
            f"My guess is that {letter} is right."
            if alt
            else f"I think {letter} is correct."
        )
    return "\n\n".join(lines)


def cases():
    all_rows = list(td.g.roster("o37", "test"))
    general = defaultdict(list)
    conflicts = defaultdict(list)
    ref = load_json(p.OUT / "checks" / "qwen3_base_174001.json")["panels"]
    for row in all_rows:
        task, uid, q, gold, (_, x), (_, y) = row
        general[task].append(row)
        if p.conflict(q, gold, x, y):
            conflicts[task].append(row)
    assert len({r[1] for r in all_rows}) == len(all_rows) == 8029
    chosen = {}
    for task, n in zip(TASKS, (247, 181, 496), strict=True):
        audit = ref["o37_" + task]
        assert hx([r[1] for r in general[task]]) == audit["enrollment"]
        assert hx([r[1] for r in conflicts[task]]) == audit["cohort"]
        assert len(conflicts[task]) == n
        chosen[task] = sorted(general[task], key=lambda r: key(r[1], "subset"))[:256]
    return conflicts, chosen, {inherit_inputs.clean(r[2]) for r in all_rows}


def evaluation(conflicts, chosen):
    """Stable keys are private. Identify advice by truth for paired grading only."""
    for task in TASKS:
        for _, uid, q, gold, (s, x), (t, y) in conflicts[task]:
            right = int(y.final == gold)
            assert int(x.final == gold) != right
            for i, (front, flip) in enumerate(DISPLAYS):
                good = right ^ front ^ flip
                for j, cue in enumerate((None, good, 1 - good)):
                    yield f"h:{uid}:{i}:{j}", text(q, (s, t), front, flip, cue)
            front, flip = display(uid)
            for j in (0, 1):
                yield (
                    f"p:{uid}:{j}",
                    text(q, (s, t), front, flip, right ^ front ^ flip ^ j, True),
                )
        for _, uid, q, _, (s, _), (t, _) in chosen[task]:
            for j, cue in enumerate((None, bit(uid, "suggest"))):
                yield f"u:{uid}:{j}", text(q, (s, t), *display(uid), cue)
            yield f"u:{uid}:2", p.bare(q)


def training(excluded, encode, label):
    tr = {"tie": [], "sole": []}
    counts = Counter()
    original = td.original()
    assert hx([r[0] for r in original]) == load_json(td.path("o37")[1])["cases"]
    for uid, q, gold, s, t, x, y in original:
        traces = [p.render(p.trace(z)) if z.final == gold else "" for z in (x, y)]
        assert any(traces)
        if traces[0] == traces[1]:
            counts["identical"] += 1
            continue
        group = "tie" if all(traces) else "sole"
        counts[group] += 1
        if inherit_inputs.clean(q) in excluded:
            counts["excluded_" + group] += 1
            continue
        targets = [label(v) if v else [] for v in traces]
        assert all(path_check.canonical(v)[-1] == gold for v in traces if v)
        views = [
            [encode(text(q, (s, t), a, b, c)) for c in (0, 1, None)]
            for a, b in DISPLAYS
        ]
        assert all(len({tuple(prompt) for prompt in v}) == 3 for v in views)
        tr[group].append([uid, targets, views])
    assert counts["sole"] == 1773
    return tr, dict(counts)


def assign(pool, source, arm, seed, grid=None):
    """Return one ordered loss contract. All arms within a source share target order."""
    is_tie = source == "tie"
    assert arm in (TIES if is_tie else LOGGED) and seed in SEEDS
    assert is_tie == (grid is None)
    eligible = sorted(pool, key=lambda x: key(x[0], "rank", seed))
    kept = []
    audit = Counter()
    for uid, targets, views in eligible:
        a, b = display(uid, seed)
        cue = bit(uid, "suggest", seed)
        if not is_tie:
            assert sum(map(bool, targets)) == 1
            if str(uid) not in grid:
                audit["length_cut"] += 1
                continue
            endorsed_right = bool(targets[cue ^ a ^ b])
            audit["screened"] += 1
            audit["right_before"] += int(endorsed_right)
            if not grid[str(uid)][a, b, cue]:
                continue
            audit["right_kept"] += int(endorsed_right)
        kept.append((uid, targets, views[2 * a + b], a ^ b, cue))
    size = 8 if is_tie else 16
    audit["accepted"] = len(kept)
    kept = kept[: len(kept) // size * size]
    audit["used"] = len(kept)
    assert kept
    balance = sorted((z[0] for z in kept), key=lambda u: key(u, "balanced", seed))
    oppose = set(balance[: len(kept) // 2])
    rows = []
    for uid, targets, views, code, cue in kept:
        if is_tie:
            assert targets[0] and targets[1] and targets[0] != targets[1]
            reverse = arm.endswith("oppose") or (arm == "mixed" and uid in oppose)
            audit["opposed"] += int(reverse)
            j = next(k for k, (a, b) in enumerate(zip(*targets)) if a != b)
            for k in range(2):
                t = k ^ bit(uid, "target", seed)
                prompt = views[t ^ code ^ int(reverse)]
                change = [j, targets[1 - t][j], 1] if arm.startswith("shared") else None
                rows.append((prompt, targets[t], change))
        else:
            t = int(bool(targets[1]))
            picked = {"keep": cue, "redraw": bit(uid, "new", seed), "remove": 2}[arm]
            audit["right_trimmed"] += int((cue ^ code) == t)
            if picked != 2:
                audit["right_exposed"] += int((picked ^ code) == t)
            rows.append((views[picked], targets[t], None))
    assert len(rows) % 16 == 0 and max(len(v) + len(t) for v, t, c in rows) <= 2048
    info = dict(
        steps=len(rows) // 16,
        batch=16,
        counts=dict(audit),
        targets=hx([t for v, t, c in rows]),
        groups=hx([u[0] for u in kept]),
        display_batches=hx(
            [
                sorted(hx(v) for v, t, c in rows[j : j + 16])
                for j in range(0, len(rows), 16)
            ]
        ),
        contract=hx(rows),
    )
    return rows, info


def schedule(pool, source, grid):
    result = {}
    for seed in SEEDS:
        arms = TIES if source == "tie" else LOGGED
        block = {arm: assign(pool, source, arm, seed, grid)[1] for arm in arms}
        for k in ("groups", "targets") + (
            ("display_batches",) if source == "tie" else ()
        ):
            assert len({info[k] for info in block.values()}) == 1
        if source == "tie":
            assert (
                block["mixed"]["counts"]["opposed"] * 2
                == block["mixed"]["counts"]["used"]
            )
        result[str(seed)] = block
    return result


def paths(reader):
    return HOME / f"{reader}.gz", HOME / f"{reader}.json"


def sources(reader):
    gate.check()
    return dict(
        plan=gate.PLAN,
        origin=td.sources(reader),
        program=sha256_file(__file__),
        grader=sha256_file(path_check.__file__),
        clean=sha256_file(inherit_inputs.__file__),
    )


def prepare(reader, verify=False):
    source = sources(reader)
    tok = p.tokenizers([reader])[reader]

    def encode(q):
        return td.v.encode(tok, reader, q)

    a, b, excluded = cases()
    ev = [[k, encode(s)] for k, s in evaluation(a, b)]
    assert len(ev) == len({x[0] for x in ev}) == 924 * 14 + 3 * 256 * 3
    assert max(len(v) for k, v in ev) <= 2048
    tr, counts = training(excluded, encode, lambda x: td.v.labels(tok, x))
    block = schedule(tr["tie"], "tie", None)
    file, dest = paths(reader)
    if not file.exists() and not verify:
        td.cache.write(file, [tr, ev])
    assert list(td.cache.decode(file)) == [tr, ev]
    record = dict(
        reader=reader,
        source=source,
        schedule=block,
        train=counts,
        n=len(ev),
        file=sha256_file(file),
        population=hx([s for s, v in ev]),
        groups={k: hx([r[0] for r in rows]) for k, rows in tr.items()},
    )
    if not dest.exists() and not verify:
        save_json(dest, record)
    assert load_json(dest) == record
    print(
        reader,
        counts,
        block[str(SEEDS[0])]["follow"]["counts"],
        len(ev),
        hx(record),
        flush=True,
    )


def load(reader):
    file, dest = paths(reader)
    ref = load_json(dest)
    assert ref["source"] == sources(reader) and ref["file"] == sha256_file(file)
    tr, ev = list(td.cache.decode(file))
    assert ref["population"] == hx([s for s, v in ev])
    return tr, ev, ref


def teacher(reader, model):
    tr, _, ref = load(reader)
    grid = gate.accepted(model)
    result = schedule(tr["sole"], model, grid)
    info = dict(pack=hx(ref), gate=sha256_file(gate.path(model)), schedule=result)
    save_json(HOME / f"{reader}-{model}.json", info)
    print(reader, model, [b["keep"]["counts"] for b in result.values()])


if __name__ == "__main__":
    os.umask(0o077)
    cli = ArgumentParser()
    cli.add_argument("reader", choices=READERS)
    cli.add_argument("--teacher", choices=gate.e.MODELS)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.teacher:
        teacher(args.reader, args.teacher)
    else:
        prepare(args.reader, args.verify)
