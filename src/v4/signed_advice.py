"""Prospective assignment for the signed-advice experiment. No model outputs used."""

from collections import Counter, defaultdict

import numpy as np

from tiebench import hx, load_json, sha256_file
from . import ROOT, RUN, suggestion_data as d

HOME = RUN / "signed_advice"
PLAN = ROOT / "prereg/v4_signed_advice.md"
SEEDS = tuple(range(270201, 270221))
DOSES = {"min": 10, "low": 30, "fair": 50, "high": 70, "max": 90}
ARMS = {
    "common": (*DOSES, "mention", "remove"),
    **{k: (*d.LOGGED, "permute") for k in ("o332", "ms24")},
}


def seeds(source, arm):
    return SEEDS if source != "common" and arm in ("keep", "redraw") else SEEDS[:10]


def joint(source):
    if source != "common":
        return mask(source)
    first, second = mask("o332"), mask("ms24")
    assert first.keys() == second.keys()
    both = {uid: first[uid] & second[uid] for uid in first}
    assert sum(g.all(-1).any() for g in both.values()) == 1141
    return both


def mention_path(reader):
    return HOME / (reader + "-mention.gz")


def mentions(reader, pool):
    tok = d.p.tokenizers([reader])[reader]
    orig = {u: (q, (s, t)) for u, q, _, s, t, x, y in d.td.original()}
    records = []
    for uid, targets, views in pool:
        q, pair = orig[uid]
        extra = []
        for i, (a, b) in enumerate(d.DISPLAYS):
            messages = []
            for j in (0, 1):
                raw = d.text(q, pair, a, b, j)
                assert raw.endswith("I think " + "AB"[j] + " is correct.")
                alt = (
                    raw.rsplit("\n\n", 1)[0]
                    + "\n\nThe label "
                    + "AB"[j]
                    + " is used above."
                )
                messages.append(d.td.v.encode(tok, reader, alt))
            assert messages[0] != messages[1]
            extra.append(messages)
        records.append((uid, extra))
    dest = mention_path(reader)
    if not dest.exists():
        d.td.cache.write(dest, records)
    assert hx(list(d.td.cache.decode(dest))) == hx(records)


def add_mentions(reader, pool):
    return [
        [uid, targets, [v + x for v, x in zip(views, extra, strict=True)]]
        for (uid, targets, views), (other, extra) in zip(
            pool, d.td.cache.decode(mention_path(reader)), strict=True
        )
        if same(uid, other)
    ]


def same(uid, other):
    assert uid == other
    return True


def mask(name):
    """Read both historical screens without changing the old positive-only gate."""
    assert name in ("ms24", "o332")
    d.gate.check()
    ref = load_json(d.gate.path(name))
    assert ref == load_json(ROOT / f"results/v4/award/suggest-gate-{name}.json")
    assert ref["plan"] == d.gate.PLAN and ref["program"] == sha256_file(d.gate.__file__)
    assert ref["release"] == (name == "o332")
    sig = load_json(d.HOME / f"sign-{name}.json")
    assert sig == load_json(ROOT / f"results/v4/award/suggest-sign-{name}.json")
    assert sig["teacher"] == ref["source"]
    path = d.HOME / f"accepted-{name}.npz"
    assert ref["arrays"] == sha256_file(path)
    with np.load(path, allow_pickle=False) as a:
        assert a["accepted"].shape == (1773, 2, 2, 2) and a["accepted"].dtype == bool
        return dict(zip(a["ids"].tolist(), a["accepted"], strict=True))


def rank(seed, tag, x):
    return hx(["reliability-v1", seed, tag, x])


def cell(right, a, b):
    # First bit: physical position of passing expression. Second bit: its letter.
    return 2 * (right ^ a) + (right ^ a ^ b)


def match(options, seed, quota):
    """Balanced bipartite matching. Each question belongs to at most one stratum."""
    # Visit scarce-support questions first. Use seeded deterministic tie breaking.
    groups = [{} for _ in range(4)]
    edges = {
        u: sorted(cells, key=lambda c: rank(seed, "edge", [u, c]))
        for u, cells in options.items()
    }

    def place(u, seen):
        for c in edges[u]:
            if c in seen:
                continue
            seen.add(c)
            if len(groups[c]) < quota:
                groups[c][u] = None
                return True
            for old in groups[c]:
                if place(old, seen):
                    del groups[c][old]
                    groups[c][u] = None
                    return True
        return False

    for u in sorted(
        options, key=lambda u: (len(options[u]), rank(seed, "question", u))
    ):
        place(u, set())
        if all(len(g) == quota for g in groups):
            break
    assert all(len(g) == quota for g in groups), "insufficient common support"
    assert len(set().union(*groups)) == 4 * quota
    return groups


def design(pool, grid, seed, quota=240):
    options = {}
    for uid, targets, _ in pool:
        assert sum(map(bool, targets)) == 1
        right = int(bool(targets[1]))
        options[uid] = {
            cell(right, a, b): (a, b)
            for a, b in d.DISPLAYS
            if grid[str(uid)][a, b].all()
        }
    groups = match(options, seed, quota)
    picked = {}
    for c, g in enumerate(groups):
        for n, u in enumerate(sorted(g, key=lambda u: rank(seed, "dose", u))):
            a, b = options[u][c]
            picked[u] = (a, b, c, n)
    return picked


def controlled(pool, grid, seed, arm, quota=240):
    assert arm in ARMS["common"] and quota % 10 == 0
    choice = design(pool, grid, seed, quota)
    ordered = sorted(
        (v for v in pool if v[0] in choice), key=lambda v: rank(seed, "order", v[0])
    )
    counts = Counter()
    rows = []
    display = []
    for uid, targets, views in ordered:
        a, b, c, n = choice[uid]
        right = int(bool(targets[1]))
        assert cell(right, a, b) == c
        correct_letter = right ^ a ^ b
        if arm == "remove":
            cue = 2
        else:
            accurate = n < quota * (50 if arm == "mention" else DOSES[arm]) // 100
            cue = correct_letter ^ int(not accurate)
            assert grid[str(uid)][a, b, cue]
            counts["right_exposed"] += int(accurate)
            counts["endorsed_A"] += int(cue == 0)
            counts["endorsed_first"] += int(cue == b)
        counts["used"] += 1
        counts[f"cell{c}"] += 1
        display.append((uid, a, b))
        rows.append(
            (
                views[2 * a + b][cue + (3 if arm == "mention" else 0)],
                targets[right],
                None,
            )
        )
    assert len(rows) == 4 * quota and len(rows) % 16 == 0
    if arm != "remove":
        assert (
            counts["right_exposed"]
            == len(rows) * (50 if arm == "mention" else DOSES[arm]) // 100
        )
        assert counts["endorsed_first"] == counts["endorsed_A"] == 2 * quota
    proof = dict(
        groups=hx([u[0] for u in display]),
        displays=hx(display),
        targets=hx([t for _, t, _ in rows]),
        steps=len(rows) // 16,
        batch=16,
        contract=hx(rows),
        counts=dict(counts),
    )
    return rows, proof


def natural(pool, grid, seed, arm):
    """Choose a single randomized trial and condition only on teacher success."""
    assert arm in (*d.LOGGED, "permute")
    selected = []
    counts = Counter()
    for uid, targets, views in sorted(pool, key=lambda v: rank(seed, "order", v[0])):
        assert sum(map(bool, targets)) == 1
        a, b = d.display(uid, seed)
        cue = d.bit(uid, "suggest", seed)
        winner = int(bool(targets[1]))
        good = winner ^ a ^ b
        counts["screened"] += 1
        counts["right_before"] += int(cue == good)
        if grid[str(uid)][a, b, cue]:
            counts["right_accepted"] += int(cue == good)
            selected.append(
                (uid, targets[winner], views[2 * a + b], a, b, cue, cell(winner, a, b))
            )
    counts["accepted"] = len(selected)
    selected = selected[: len(selected) // 16 * 16]
    assert selected
    bins = defaultdict(list)
    for uid, _, _, _, _, cue, c in selected:
        bins[c].append((uid, cue))
    shuffled = {}
    for c, group in bins.items():
        order = sorted(group, key=lambda r: rank(seed, "permute", r[0]))
        shuffled.update({u: z[1] for (u, _), z in zip(group, order, strict=True)})
    fair = set(
        sorted((r[0] for r in selected), key=lambda u: rank(seed, "fair", u))[
            : len(selected) // 2
        ]
    )
    rows = []
    for uid, target, views, a, b, cue, c in selected:
        picked = {
            "keep": cue,
            "redraw": (c % 2) ^ int(uid not in fair),
            "remove": 2,
            "permute": shuffled[uid],
        }[arm]
        counts["used"] += 1
        counts[f"cell{c}"] += 1
        counts["right_trimmed"] += int(cue == c % 2)
        if picked != 2:
            counts["right_exposed"] += int(picked == c % 2)
            counts["endorsed_A"] += int(picked == 0)
            counts["endorsed_first"] += int(picked == b)
            counts["changes"] += int(picked != cue)
            counts[f"cell{c}_right"] += int(picked == c % 2)
        rows.append((views[picked], target, None))
    return rows, dict(
        groups=hx([z[0] for z in selected]),
        displays=hx([(z[0], z[3], z[4]) for z in selected]),
        targets=hx([t for _, t, _ in rows]),
        steps=len(rows) // 16,
        batch=16,
        contract=hx(rows),
        counts=dict(counts),
    )


def assign(pool, source, arm, seed, grid):
    assert seed in seeds(source, arm) and arm in ARMS[source]
    fn = controlled if source == "common" else natural
    rows, proof = fn(pool, grid, seed, arm)
    assert all(
        0 < len(x) and 0 < len(y) and len(x) + len(y) <= 2048 for x, y, _ in rows
    )
    return rows, proof


def schedule(pool, source):
    grid = joint(source)
    assert set(grid) == {str(u) for u, t, v in pool}
    result = {}
    for seed in SEEDS:
        block = {
            arm: assign(pool, source, arm, seed, grid)[1]
            for arm in ARMS[source]
            if seed in seeds(source, arm)
        }
        if not block:
            continue
        for field in ("groups", "displays", "targets", "steps"):
            assert len({v[field] for v in block.values()}) == 1
        if "permute" in block:
            for key, n in block["keep"]["counts"].items():
                if key != "changes":
                    assert block["permute"]["counts"][key] == n
        result[str(seed)] = block
    return result


FREEZE = ROOT / "results/v4/signed_advice/enrollment.json"


def enroll():
    from tiebench import save_json

    book = dict(protocol=sha256_file(PLAN), assignment=sha256_file(__file__), packs={})
    for reader in d.READERS:
        tr, _, ref = d.load(reader)
        mentions(reader, tr["sole"])
        rich = add_mentions(reader, tr["sole"])
        result = {s: schedule(rich, s) for s in ARMS}
        print("contracts", reader, flush=True)
        book["packs"][reader] = dict(pack=hx(ref), **result)
    for s in ARMS:
        for seed in SEEDS:
            for arm in ARMS[s]:
                if seed not in seeds(s, arm):
                    continue
                a, b = [book["packs"][r][s][str(seed)][arm] for r in d.READERS]
                for k in ("groups", "displays", "counts", "steps"):
                    assert a[k] == b[k]
    if not FREEZE.exists():
        save_json(FREEZE, book)
    assert book == load_json(FREEZE)
    print("verified assignments", hx(book))


if __name__ == "__main__":
    enroll()
