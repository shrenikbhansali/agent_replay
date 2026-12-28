"""Inputs for the order-even and order-odd logit measurements.

Proposal grades are used to verify bank identity and count strata. No grade
enters a prompt, target, comparison token or derangement.
"""

import argparse
from collections import defaultdict

from tiebench import hx, load_json, model_path, save_json, sha256_file
from . import REPORT, ROOT, RUN
from . import name_design as base, single_data as logged
from . import opposition, token_design as matched
from . import decode_plan as plan

KEY = "two_orders"
HOME = REPORT / KEY
LIVE = RUN / KEY
LOCK = "773706ef4b8d48ba0813f8efeab4956b4d332a519ef7d02d7ab71042155e74f4"
READERS = matched.READERS
SPLITS = matched.SPLITS
ARMS = ("oppF", "oppL", "sym", "base", "F", "L", "Lottery")
PANEL = ("primary", "transfer")
PAIRS = {
    "primary": base.PAIR,
    "transfer": dict(sql=("ms24", "o332"), python=("ms24", "o332")),
}


def design(arm):
    assert arm in ARMS
    if arm.startswith("opp"):
        return opposition
    return matched if arm in ("base", "sym") else logged


def identity(reader):
    m = model_path(reader)
    return {
        k: sha256_file(m / k)
        for k in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
        )
        if (m / k).exists()
    }


def configuration(mode, reader, arm, seed, panel):
    assert panel in PANEL and reader in READERS and mode in SPLITS
    d = design(arm)
    assert seed in d.SEEDS and (arm != "base" or seed == d.SEEDS[0])
    folder = LIVE / f"{panel}_{mode}_{reader}_{arm}_{seed}"
    prev, cfg = d.station(mode, reader, "sym" if arm == "base" else arm, seed)
    lock = enrollment(mode, reader, panel)
    assert cfg["identity"] == identity(reader)
    proof = dict(source=sha256_file(d.__file__), args=cfg) if arm != "base" else None
    main = dict(
        mode=mode,
        reader=reader,
        panel=panel,
        arm=arm,
        seed=seed,
        protocol=LOCK,
        enrollment=sha256_file(lock),
        identity=cfg["identity"],
        train=proof,
    )
    return folder, main, d, prev, cfg


def enrollment(mode, reader, panel):
    return HOME / "enrolled" / f"{panel}_{mode}_{reader}.json"


def rotation(keys, strata):
    assert len(keys) == len(strata) == len(set(keys))
    groups = defaultdict(list)
    for i, g in enumerate(strata):
        groups[g].append(i)
    out = [None] * len(keys)
    for indices in groups.values():
        ix = sorted(indices, key=lambda i: hx(["two_orders_v1", keys[i]]))
        for i, j in zip(ix, ix[1:] + ix[:1], strict=True):
            assert strata[i] == strata[j] and (i != j or len(ix) == 1)
            out[i] = j
    assert sorted(out) == list(range(len(keys)))
    return out


def bank(task, panel):
    mode = "python" if task == "apps" else "sql"
    pair = PAIRS[panel][mode]
    orig, examples, catalog, ix = logged.sample_bank(task)
    if panel == "primary":
        p = orig
    elif task == "apps":
        from .apps_generate import panel as python_bank

        p = python_bank(pair)
    else:
        from .published import panel as sql_bank

        p = sql_bank(task, pair)
    assert [r["id"] for r in orig.rows] == [r["id"] for r in p.rows]
    assert list(range(len(p.rows))) == ix and (orig.cluster == p.cluster).all()
    return p, examples, catalog


def dataset(mode, task, reader, panel, tok):
    assert mode in SPLITS and task in SPLITS[mode]
    pair = PAIRS[panel][mode]
    p, examples, catalog = bank(task, panel)
    ids = [r["id"] for r in p.rows]
    strata = [e["db_id" if mode == "sql" else "testtype"] for e in examples]
    rotate = rotation(ids, strata)
    maxlen = load_json(model_path(reader) / "config.json")["max_position_embeddings"]
    data = []
    lengths = []
    for i, y in enumerate(rotate):
        text = [p.proposals[who][i] for who in pair]
        templates = [
            [
                base.tag_messages(mode, examples[case], text, s, None, catalog)
                for s in (0, 1)
            ]
            for case in (i, y)
        ]
        display = [[base.encode(tok, reader, t) for t in v] for v in templates]
        assert all(x for v in display for x in v)
        body = [
            base.response(tok, mode, w) if w or mode == "python" else [tok.eos_token_id]
            for w in text
        ]
        assert all(t[-1] == tok.eos_token_id for t in body)
        cut = plan.first(*body)
        size = max(len(pr) for v in display for pr in v) + max(map(len, body))
        lengths.append(size)
        data.append((display, body, cut, size > maxlen))
    real = [hx([hx(x[0][0][a]) for x in data]) for a in (0, 1)]
    if panel == "primary":
        saved = load_json(logged.enrollment(mode, reader, logged.SEEDS[0]))
        assert real == [
            saved["views"][task + "_plain" + str(s)]["tokens"] for s in (0, 1)
        ]
    a, b = pair
    cut = [x[2] for x in data]
    valid = [i for i, x in enumerate(data) if x[2] is not None and not x[3]]
    conflict = p.ok[a] != p.ok[b]
    visible = conflict & (p.signal[a] == 1) & (p.signal[b] == 1)

    def by_winner(keep):
        return [int(p.ok[k][keep].sum()) for k in pair]

    report = dict(
        task=task,
        n=len(ids),
        pair=list(pair),
        bank=p.hashes,
        ids=hx(ids),
        main=real,
        frozen=hx([hx(x) for x in data]),
        rotation=hx(rotate),
        singleton=sum(i == j for i, j in enumerate(rotate)),
        unchanged=sum(x[0][0] == x[0][1] for x in data),
        maxlen=maxlen,
        longest=max(lengths),
        too_long=sum(x[3] for x in data),
        identical=cut.count(None),
        scored=len(valid),
        positions=hx(cut),
        groups=len(set(p.cluster)),
        conflict=by_winner(conflict),
        visible=by_winner(visible),
        prompt_tokens=[
            [sum(len(x[0][k][s]) for x in data) for s in (0, 1)] for k in (0, 1)
        ],
        body_tokens=[sum(len(x[1][s]) for x in data) for s in (0, 1)],
    )
    if panel == "primary":
        assert sum(report["visible"]) == dict(bird=167, spider=168, apps=57)[task]
    return data, report


def enroll(mode, reader, panel, check):
    from transformers import AutoTokenizer

    assert sha256_file(ROOT / "prereg/v4_two_orders.md") == LOCK
    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    assert tok.eos_token_id is not None
    tasks = {}
    for task in SPLITS[mode]:
        _, r = dataset(mode, task, reader, panel, tok)
        print(
            task,
            panel,
            reader,
            {
                k: r[k]
                for k in [
                    "conflict",
                    "visible",
                    "longest",
                    "too_long",
                    "identical",
                    "singleton",
                    "unchanged",
                ]
            },
        )
        tasks[task] = r
    z = dict(
        mode=mode,
        reader=reader,
        panel=panel,
        identity=identity(reader),
        protocol=LOCK,
        tasks=tasks,
        digests=[
            sha256_file(f)
            for f in (__file__, base.__file__, logged.__file__, plan.__file__)
        ],
    )
    out = enrollment(mode, reader, panel)
    if not (check or out.exists()):
        save_json(out, z)
    assert z == load_json(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=SPLITS)
    p.add_argument("reader", choices=READERS)
    p.add_argument("panel", choices=PANEL)
    p.add_argument("--check", action="store_true")
    enroll(**vars(p.parse_args()))
