"""Build disjoint, hash-selected teaching sets and exact cross-family evaluation keys."""

from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from tiebench import hx, load_json, save_json, sha256_file
from . import (
    checked_sources as src,
    path_pack as cache,
    path_values as p,
    path_check,
    inherit_inputs,
    once,
)

STAMP = src.OUT / "problems.json"
TEACH = src.HOME / "problems.gz"
DOMAINS = ("gsm", "svamp", "tab", "asdiv", "singleop", "svamp_one")
PRIMARY = DOMAINS[:3]
COUNTS = (1319, 1000, 5710, 568, 417, 270)
HIDDEN = (247, 181, 496, 568, 417, 270)
CLEAN = inherit_inputs.clean


def versions():
    return dict(
        plan=src.verify(),
        study=sha256_file(__file__),
        seed_inputs=sha256_file(src.REGISTRY),
        programs={
            z.__name__: sha256_file(z.__file__)
            for z in (src, cache, p, path_check, inherit_inputs, once)
        },
        responses_by_generator={
            m: sha256_file(src.OUT / "solvers" / (m + ".json"))
            if m in src.NEW
            else sha256_file(src.b.OUT / "grade" / (m + "_train.json"))
            for m in src.SOLVERS
        },
        cache_hash={
            m + "_" + k: sha256_file(cache.paths(m, k)[1])
            for m in src.MODELS
            for k in ("train", "test")
        },
        one=sha256_file(once.BANK),
    )


def valid(x):
    return (
        src.g.legal(x)
        and x.steps[-1] == x.final
        and len(x.steps) <= 12
        and len(p.render(x.steps)) <= 96
    )


def enrollment():
    toks = p.tokenizers(src.MODELS)
    used = set()
    for m in src.MODELS:
        paths, _ = cache.read(m, "train")
        ids = {z[0] for z in paths}
        assert len(ids) == 2048 and (not used or used == ids)
        used = ids
    questions = src.b.cases("train")
    prior = {CLEAN(q) for i, q, g in questions if i in used}
    tested = {CLEAN(q) for t in PRIMARY for _, q, _ in src.b.cases(t)}
    for t in once.TASKS:
        tested.update(CLEAN(q) for q, _, _ in once.raw(t))
    seen = set()
    solvers = {m: src.read(m) for m in src.SOLVERS}
    pools = [[], []]
    counts = Counter()
    for i, q, g in sorted(questions, key=lambda z: hx(["full-check-unique", z[0]])):
        counts["pool"] += 1
        norm = CLEAN(q)
        if i in used or norm in prior:
            counts["teacher"] += 1
            continue
        if norm in tested:
            counts["test"] += 1
            continue
        if norm in seen:
            counts["repeat"] += 1
            continue
        seen.add(norm)
        candidates = [m for m, h in solvers.items() if valid(h[i][1])]
        ties = []
        singles = []
        for a, b in combinations(candidates, 2):
            x = solvers[a][i][1]
            y = solvers[b][i][1]
            n = (x.final == g) + (y.final == g)
            if n == 2 and p.eligible(x, y, toks):
                ties.append((a, b))
            elif n == 1:
                singles.append((a, b))
        if not ties and not singles:
            counts["neither"] += 1
            continue
        kind = 0 if ties else 1
        a, b = min(ties or singles, key=lambda pair: hx(["full-check-pair", i, pair]))
        (s, x), (t, y) = solvers[a][i], solvers[b][i]
        assert s != t and x.steps != y.steps
        gold = p.number(g)
        vals = [p.render(z.steps) if z.final == g else None for z in (x, y)]
        assert 2 - kind == sum(v is not None for v in vals)
        assert all(z is None or z.splitlines()[-1] == gold for z in vals)
        pools[kind].append([i, q, s, t, vals, gold, [a, b]])
    sources = Counter()
    selected = []
    for kind, (name, cap) in enumerate((("ties", 1536), ("singles", 768))):
        pool = pools[kind]
        counts[name + "_eligible"] = len(pool)
        for row in sorted(pool, key=lambda r: hx(["full-check-limit", r[0]]))[:cap]:
            counts[name] += 1
            sources[name + "_" + "_".join(row[-1])] += 1
            selected.append(row)
    selected.sort(key=lambda r: hx(["full-check-logs", r[0]]))
    assert len(selected) == len({r[0] for r in selected}) and counts["ties"] > 0
    return selected, dict(
        counts=counts, pairs=sources, ordered_ids=hx([r[0] for r in selected])
    )


def teaching(m, tok, rows):
    views = []
    for i, q, s, t, *_ in rows:
        for j, (a, b) in enumerate(((s, t), (t, s))):
            views.append(
                [i + "_" + str(j), p.v.encode(tok, m, p.display(q, a, b, "choose"))]
            )
        assert views[-2][1] != views[-1][1]
    return views


def tests(m, tok):
    previous, _ = cache.read(m, "test")
    original = {
        key: x for key, x, _ in previous if key.startswith("o37:") and ":choose" in key
    }
    views = []
    gold = {t: [] for t in DOMAINS}
    for task, i, q, g, (s, x), (t, y) in src.g.roster("o37", "test"):
        ok = src.g.success(x, g)
        bad = src.g.success(y, g)
        hidden = p.conflict(q, g, x, y)
        a, b = (x, y) if ok else (y, x)
        assert not hidden or (ok != bad and a.final == g and b.final != g)
        gold[task].append(
            [
                i,
                str(g),
                ok,
                bad,
                hidden,
                p.render(p.trace(a)) if hidden else None,
                p.render(p.trace(b)) if hidden else None,
            ]
        )
        for j, (u, v) in enumerate(((s, t), (t, s))):
            key = f"o37:{i}:choose{j}"
            prompts = p.v.encode(tok, m, p.display(q, u, v, "choose"))
            assert prompts == original.pop(key)
            views.append([key, prompts])
    assert not original
    cases, desc = once.materials()
    assert hx(cases) == load_json(once.BANK)["examples"]
    assert desc == load_json(once.BANK)["census"]
    for case in cases:
        key = case["id"]
        task = key.split("-")[0]
        if task == "svamp":
            task = "svamp_one"
        right, wrong = str(case["right"]), str(case["wrong"])
        gold[task].append([key, right, True, False, True, right, wrong])
        for mode in ("work", "direct"):
            for j in (0, 1):
                views.append(
                    [
                        f"{key}:{mode}:{j}",
                        p.v.encode(tok, m, once.prompt(case, mode, j)),
                    ]
                )
    assert len(views) == len(set(i for i, v in views)) == 8029 * 2 + 1255 * 4
    for t, n, h in zip(DOMAINS, COUNTS, HIDDEN, strict=True):
        assert len(gold[t]) == n and sum(row[4] for row in gold[t]) == h
    return views, gold


def station(m):
    return src.HOME / "views" / (m + ".gz")


def build(check=False):
    roster, summary = enrollment()
    if not check and not TEACH.exists():
        cache.write(TEACH, roster)
    assert list(cache.decode(TEACH)) == roster
    registry = dict(
        pin=versions(),
        set_hash=hx(roster),
        file=sha256_file(TEACH),
        summary=summary,
        views={},
    )
    for m, tok in p.tokenizers(src.MODELS).items():
        teach = teaching(m, tok, roster)
        ev, marks = tests(m, tok)
        peak = max(len(q) for t in [teach, ev] for i, q in t)
        assert peak <= 2048
        chunks = [teach, ev, marks]
        if not check and not station(m).exists():
            cache.write(station(m), chunks)
        assert list(cache.decode(station(m))) == chunks
        registry["views"][m] = dict(
            teaching=hx(teach),
            eval_hash=hx(ev),
            keys=hx(marks),
            peak=peak,
            file=sha256_file(station(m)),
        )
    assert len({v["keys"] for v in registry["views"].values()}) == 1
    if not check and not STAMP.exists():
        save_json(STAMP, registry)
    assert load_json(STAMP) == registry
    print(summary, hx(registry))


def read(m):
    doc = load_json(STAMP)
    assert doc["pin"] == versions() and doc["file"] == sha256_file(TEACH)
    roster = list(cache.decode(TEACH))
    pre = doc["views"][m]
    assert pre["file"] == sha256_file(station(m)) and hx(roster) == doc["set_hash"]
    teach, ev, marks = cache.decode(station(m))
    assert [hx(k) for k in (teach, ev, marks)] == [
        pre[k] for k in ("teaching", "eval_hash", "keys")
    ]
    return roster, teach, ev, marks


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("--verify", action="store_true")
    build(a.parse_args().verify)
