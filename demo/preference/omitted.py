"""Compare equally rated alternatives omitted when creating a binary preference."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
import sentencepiece as sp

import decisions as dec
import duels as d
import heads
import records
import readout


BANKS = {"mean": "tulu-aspects", "overall": "tulu-overall"}


def alternatives(scores, a, b):
    """First or later selected member vs the last equal alternative. No cap on rank."""
    if scores[a] != max(scores) or scores[b] >= scores[a]:
        raise ValueError("A strict pair with the highest-rated winner is required")
    hold = [k for k in range(4) if k not in (a, b)]
    comparisons = {}
    for name, i in (("positive", a), ("negative", b)):
        others = [j for j in hold if scores[j] == scores[i]]
        if others:
            comparisons[name] = (i, others[-1])
    if scores[hold[0]] == scores[hold[1]]:
        comparisons["unused"] = tuple(hold)
    return comparisons


def lookup(cache):
    out = defaultdict(dict)
    original, _ = records.original(cache, "revised-original")
    for k, b in BANKS.items():
        data, info = records.read(cache, b)
        assert len(data) == info["counts"]["ok"]
        for q, x, y, *_ in data:
            if not original.get(q):
                continue
            if k in out[q]:
                raise ValueError("A duplicated question requires an explicit match")
            out[q][k] = (x, y)
    return out


def select(cache):
    pairs = lookup(cache)
    sizes = Counter()
    census = Counter()
    selected = defaultdict(list)
    seen = Counter()
    for raw in records.rows("revised-original", cache):
        q, items = records.convert_source(raw)
        seen[q] += 1
        if q not in pairs or len(items) != 4:
            continue
        texts = [v["response"] for v in raw["completions"]]
        keys = [v[0] for v in items]
        if len(set(keys)) != 4:
            continue
        for k, (x, y) in pairs[q].items():
            if x == y or x not in keys or y not in keys:
                continue
            a, b = keys.index(x), keys.index(y)
            scores = [v[2 if k == "mean" else 1] for v in items]
            if None in scores or scores[a] <= scores[b]:
                continue
            assert scores[a] == max(scores) and scores.index(scores[a]) == a
            sizes[k, q] += 1
            for label, (i, j) in alternatives(scores, a, b).items():
                marker = ("earlier",) if i < j else ("later",)
                if items[i][3] == items[j][3]:
                    marker += ("same_model",)
                selected[k + "_" + label].append((q, d.half(d.PROMPT, q), texts[i], texts[j], marker))
    for (k, q), n in sizes.items():
        if seen[q] == 1:
            assert n == 1
            census[k + "_strict"] += 1
    assert census["mean_strict"] == 49790 and census["overall_strict"] == 46794
    panels = {k: [r for r in rows if seen[r[0]] == 1] for k, rows in selected.items()}
    assert len(panels["mean_positive"]) == 13039 and len(panels["mean_negative"]) == 9947
    assert len(panels["overall_negative"]) == 16921
    return dict(census), panels


def conflict(cache):
    maps = {}
    for key in d.TAGS:
        out = defaultdict(list)
        path = records.get(cache, heads.models()[key]["pairs"])
        for r in records.streams(path):
            _, texts = d.exposure.pair(r)
            if texts is None:
                continue
            x, y = (records.identifier(t) for t in texts)
            if x == y:
                continue
            context = d.key("group", r["chosen"][:-1])
            out[(context, min(x, y), max(x, y))].append(int(x < y))
        maps[key] = out
    stats = {}
    detect = defaultdict(list)
    for a, b in combinations(d.TAGS, 2):
        p = maps[a]
        q = maps[b]
        common = set(p) & set(q)
        single = {k for k in common if len(p[k]) == len(q[k]) == 1}
        reverse = {k[0] for k in single if p[k][0] != q[k][0]}
        stats[a + "_" + b] = dict(common=len(common), single=len(single), flipped_prompts=len(reverse))
        if reverse:
            detect[a].append((b, {k for k in single if p[k][0] != q[k][0]}))
    panels = defaultdict(list)
    for a, targets in detect.items():
        path = records.get(cache, heads.models()[a]["pairs"])
        for r in records.streams(path):
            _, texts = d.exposure.pair(r)
            if texts is None:
                continue
            context = d.key("group", r["chosen"][:-1])
            x, y = (records.identifier(t) for t in texts)
            for b, reverse in targets:
                if (context, min(x, y), max(x, y)) in reverse:
                    panels["reverse_" + a + "_" + b].append(
                        (context, d.half(d.PROMPT, context), *texts, ())
                    )
    return stats, panels


def pack(cache, kind):
    start = time.monotonic()
    output = cache / "duels" / (kind + "_ledger.json")
    stats, panels = select(cache) if kind == "omitted" else conflict(cache)
    print(stats, flush=True)
    tok = sp.SentencePieceProcessor(
        model_file=str(heads.small(cache, "base", "tokenizer.model", False))
    )
    meta = dict(
        kind=kind,
        raw=records.SIGNATURE,
        authority=heads.ROOT,
        analysis=heads.digest(Path(__file__)),
        parser=heads.digest(Path(records.__file__)),
        counts=stats,
    )
    for name, rows in sorted(panels.items()):
        h = d.join(rows, tok)
        d.store(cache, name, h, meta)
        print(name, len(rows), round(time.monotonic() - start, 1), flush=True)
    output.write_text(json.dumps(dict(meta=meta, keys=sorted(panels)), sort_keys=True) + "\n")


def cached(cache, ref):
    card = cache / "duels" / "projection.json"
    path = card.with_suffix(".npz")
    meta = dict(analysis=heads.digest(Path(dec.__file__)), parent=heads.digest(ref), root=heads.ROOT)
    if card.exists():
        expected = json.loads(card.read_bytes())
        assert expected["meta"] == meta and expected["file"] == heads.digest(path)
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k] for k in d.TAGS}, data["proj"]
    _, cal, proj = dec.prepare(cache, ref)
    np.savez(path, **cal, proj=proj)
    card.write_text(json.dumps(dict(meta=meta, file=heads.digest(path)), sort_keys=True) + "\n")
    return cal, proj


def trial(h, proj, cal, task):
    out = {"length": dec.baseline(h)}
    if task.startswith("reverse"):
        _, base, other = task.split("_")
        omit = (base, other)
        target = 1
    else:
        base, kind = task.split("_")
        target = -1 if kind == "negative" else 1
        omit = tuple(BANKS)
        other = "overall" if base == "mean" else "mean"
    hist = d.counts(h)
    for mode in dec.MODES:
        f = d.features(h, mode == "fork")
        n = hist[int(mode == "fork")].sum(0)
        preds = {}
        pos = {}
        for m in d.TAGS:
            z = dec.direction(proj, cal, m, mode, omit)
            weights = dec.influence(n, z, mode)
            y = dec.value(h, f, weights) * target
            preds[m] = y
            pos[m] = dec.describe(h, y, subsets=m in omit or mode == "tail")
        q = dict(
            models=pos,
            paired_against={
                m: dec.compare(h, preds[base], preds[m], full=m == other) for m in d.TAGS if m != base
            },
            target=base,
            control=other,
            sign=target,
        )
        if task.startswith("reverse"):
            assert dec.compare(h, preds[base], preds[base])["all"]["value"] == 0
            q["interaction"] = dec.describe(h, preds[base] - preds[other])
        out[mode] = q
    return out


def report(cache, ref, kind):
    cal, proj = cached(cache, ref)
    saved = json.loads((cache / "duels" / (kind + "_ledger.json")).read_bytes())
    assert saved["meta"]["analysis"] == heads.digest(Path(__file__))
    panels = {}
    for name in saved["keys"]:
        h, info = d.read(cache, name)
        if info["source"] != saved["meta"]:
            raise ValueError("Different analysis")
        value = trial(h, proj, cal, name)
        panels[name] = dict(inputs=info, score=value)
        stat = value["tail"]["models"][value["tail"]["target"]]["all"]["accuracy"]
        print(name, stat, flush=True)
    return dict(
        panels=panels, source=saved, readout=heads.digest(Path(dec.__file__)), parent=heads.digest(ref)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("kind", choices=("omitted", "conflict"))
    p.add_argument("--reference", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--check", action="store_true")
    cfg = p.parse_args()
    if cfg.reference is None:
        pack(cfg.cache, cfg.kind)
    else:
        assert cfg.out is not None
        out = report(cfg.cache, cfg.reference, cfg.kind)
        raw = json.dumps(out, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
        if cfg.check:
            readout.verify(json.loads(raw), json.loads(cfg.out.read_bytes()))
        else:
            with cfg.out.open("x") as f:
                f.write(raw)
