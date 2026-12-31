"""Couple the two views within every step, preserving all accepted targets."""

from collections import Counter
from pathlib import Path
import os
import random
import sys
from tiebench import hx, model_path, sha256_file
from . import award_matrix as m, award_train as tr
from . import replay_panel as p, replay_stats as stats, replay_teacher as teacher
from .award_data import read, store
from .award_bank import KEYS

ARMS = ("aligned", "crossed")
HOME = p.HOME / "students"


def location(d, key, arm, seed):
    return HOME / d / f"{key}-{arm}-{seed}"


def source(d):
    return dict(
        script=sha256_file(Path(__file__)),
        panel=p.source(),
        support=sha256_file(stats.paths(d)[1]),
        exposure=sha256_file(p.HOME / f"panel-{d}.json"),
        engine=tr.identity(),
        renderer=sha256_file(m.__file__),
        guide=sha256_file(m.ROOT / "src/v4/derivation_data.py"),
        tokenizers={k: sha256_file(m.ROOT / f"env/{k}.json") for k in KEYS},
    )


def inputs(d):
    valid = p.verify(d)
    dest, receipt = stats.paths(d)
    meta = read(receipt)
    assert meta["config"] == teacher.config() and meta["source"] == sha256_file(
        stats.__file__
    )
    assert meta["cohort"] == sha256_file(dest) and meta["domain"] == d
    train = read(dest)
    assert all(r["domain"] == d and r["id"] for r in train)
    assert not ({r["id"] for r in train} & {r["id"] for r in valid})
    assert len({(r["id"], r["bank"]) for r in train}) == len(train)
    op = read(p.HOME / f"panel-{d}.json")["opportunity"]
    direction = meta["direction"] * ((op["delta_pp"] > 0) - (op["delta_pp"] < 0))
    return train, valid, meta, op, direction


def order_indices(lengths, seed):
    # Invert the stock runner's row shuffle so no accepted pair is ever split.
    rng = random.Random(seed)
    offsets = {1: [], 2: []}
    count = 0
    for n in lengths:
        offsets[n].append(list(range(count, count + n)))
        count += n
    for group in (2, 1):
        rng.shuffle(offsets[group])
    a = [i for n in (2, 1) for pp in offsets[n] for i in pp]
    batches = [a[i : i + 4] for i in range(0, count - count % 4, 4)]
    rng.shuffle(batches)
    desired = [x for b in batches for x in b] + a[len(batches) * 4 :]
    assert sorted(desired) == list(range(count))
    internal = list(range(count))
    random.Random(seed).shuffle(internal)
    out = [None] * count
    for position, index in zip(internal, desired, strict=True):
        out[position] = index
    return out, desired


def pairs(r):
    picks = r["picks"]
    assert len(picks) == 2 and all(i in range(4) for i in picks)
    offered = [
        (side, r["candidates"][j])
        for side, j in enumerate(picks)
        if j in r["pass_idxs"]
    ]
    assert offered and all(y for _, y in offered)
    changed = len(set(y for _, y in offered)) > 1
    return [(side, 1 - side if changed else side, y) for side, y in offered]


def make_train(tok, k, train):
    grouped = []
    for r in train:
        a = r["candidates"]
        rendered = [tr.encode(tok, k, m.content(r, v)) for v in (a, a[::-1])]
        batch = []
        for orig, cross, target in pairs(r):
            y = tr.response(tok, target)
            batch.append(
                tuple(tr.row(rendered[b], None, y, [0] * len(y)) for b in (orig, cross))
            )
        grouped.append(batch)
    return grouped


def render(tok, k, valid):
    seq = []
    for r in valid:
        seq.extend(tr.encode(tok, k, m.content(r, cs)) for cs in p.displays(r))
        seq.append(tr.encode(tok, k, m.content(r, solo=True)))
    assert (
        len(seq) == 4 * p.N
        and 0 < min(map(len, seq)) <= max(map(len, seq)) <= 8192 - 512
    )
    return seq


def compile_order(grouped, seed):
    flat = [a for group in grouped for a in group]
    indices, target = order_indices([len(v) for v in grouped], seed)
    markers = []
    for start in range(0, len(target), 4):
        block = [flat[i] for i in target[start : start + 4]]
        displays = [Counter(hx(a[j][0]) for a in block) for j in (0, 1)]
        assert displays[0] == displays[1]
        assert all(a[0][2:] == a[1][2:] for a in block)
        markers.append([displays[0], [hx(a[0][2]) for a in block]])
    return [flat[i] for i in indices], hx(markers)


def admit(d):
    from transformers import AutoTokenizer

    train, valid, meta, op, direction = inputs(d)
    checks = {}
    c = meta["all_lists"]["counts"]
    tokens = [z for r in train for z in pairs(r)]
    assert sum(int(a != b) for a, b, _ in tokens) == 2 * c["exchange"]
    assert len(tokens) == c["accepted"]
    supported = bool(meta["supported"] and op["supported"] and direction)
    if supported:
        for k in KEYS:
            tok = AutoTokenizer.from_pretrained(model_path(k), local_files_only=True)
            prompts = render(tok, k, valid)
            grouped = make_train(tok, k, train)
            assert (
                len(
                    {
                        r["id"]
                        for r, g in zip(train, grouped, strict=True)
                        if len(g) == 2 and g[0][0][0] != g[0][1][0]
                    }
                )
                == c["exchange_groups"]
            )
            receipts = {str(sd): compile_order(grouped, sd)[1] for sd in p.SEEDS}
            checks[k] = dict(
                steps=receipts,
                prompts=hx(prompts),
                max_eval=max(map(len, prompts)),
                max_train=max(
                    len(x[0]) + len(x[2])
                    for row in grouped
                    for pair in row
                    for x in pair
                ),
                tokens=sum(len(pair[0][2]) for row in grouped for pair in row),
            )
    result = dict(
        release=supported,
        direction=direction,
        checks=checks,
        source=source(d),
        opportunities=op["discordant"],
        delta=op["delta_pp"],
        received=c["accepted"],
        exchanged=c["exchange_groups"],
        job=os.environ["SLURM_JOB_ID"],
    )
    store(HOME / f"{d}.json", result)
    print(d, result, flush=True)


def released(d):
    obj = read(HOME / f"{d}.json")
    assert obj["release"] and obj["source"] == source(d)
    return obj


def run(d, k, arm, seed):
    base = arm == "base"
    assert (base and seed == 0) or (arm in ARMS and seed in p.SEEDS)
    obj = released(d)
    train, valid, _, _, _ = inputs(d)
    proof = obj["checks"][k]

    def compile_fn(tok):
        ids = render(tok, k, valid)
        assert proof["prompts"] == hx(ids)
        if base:
            return [], ids
        records, marker = compile_order(make_train(tok, k, train), seed)
        assert marker == proof["steps"][str(seed)]
        return [a[ARMS.index(arm)] for a in records], ids

    tr.run(
        location(d, k, arm, seed), k, arm, seed, source(d), compile_fn, 512, base=base
    )


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "admit":
        admit(sys.argv[2])
    else:
        run(*sys.argv[1:4], int(sys.argv[4]))
