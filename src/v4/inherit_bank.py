"""Pair naturally accepted transcripts; hold every question and its two displays fixed."""

from argparse import ArgumentParser
from collections import Counter
import re
import numpy as np
from tiebench import hx, sha256_file, load_json, save_json
from . import inherit_inputs as d, inherit_teacher as teacher, draft_check as checkup
from . import verified_answers as va, box_filter as joint

PATTERN = re.compile(
    r"\b(?:first|second|earlier|later|former|latter)\b|\b(?:proposal|solution|candidate|calculation|option)\s*#?\s*[12ab]\b",
    re.I,
)
WEIGHTED = True


def paths(m, seed):
    k = f"{m}_{seed}"
    return d.LOCAL / "pairs" / (k + ".gz"), d.OUT / "pairs" / (k + ".json")


def components(m, seed):
    assert m in d.READERS and seed in d.SEEDS
    return dict(
        contract=d.sources(m),
        verify=sha256_file(checkup.__file__),
        logic=sha256_file(va.__file__),
        study=sha256_file(__file__),
        driver=sha256_file(teacher.__file__),
        input_pack=sha256_file(d.paths(m)[1]),
    )


def pair_arms(responses, seed, arm):
    assert len(responses) % 8 == 0 and arm in d.ARMS
    rev = arm.startswith("R")
    source = 0 if arm.endswith("F") else 1
    data = []
    history = []
    for epoch in (1, 2):
        for i, views, answers in sorted(
            responses, key=lambda row: hx(["student-order", seed, epoch, row[0]])
        ):
            reply = answers[source]
            for j in (0, 1):
                q = views[j]
                a = reply[j ^ int(rev)]
                assert 0 < len(a) and len(a) + len(q) <= 2048
                data.append((q, a, [1] * len(a)))
            history.append(i)
    assert len(data) == 4 * len(responses) and len(data) % 16 == 0
    per_update = [
        sum(len(t) for q, t, w in data[i : i + 16]) for i in range(0, len(data), 16)
    ]
    return data, dict(
        steps=len(per_update),
        tokens=sum(per_update),
        denominator=hx(per_update),
        rows=len(data),
        order=hx(history),
        display=hx([q for q, t, w in data]),
        labels=hx([t for q, t, w in data]),
        response_bag=hx(
            [sorted([data[i][1], data[i + 1][1]]) for i in range(0, len(data), 2)]
        ),
        credit=hx(data),
    )


def verify_arms(responses, seed):
    proofs = {}
    for arm in d.ARMS:
        data, proof = pair_arms(responses, seed, arm)
        assert all(w == [1] * len(a) for q, a, w in data)
        proofs[arm] = proof
    for key in ("steps", "order", "rows", "display"):
        assert len({p[key] for p in proofs.values()}) == 1
    for arm in ("F", "L"):
        for key in ("response_bag", "denominator", "tokens"):
            assert proofs[arm][key] == proofs["R" + arm][key]
    return proofs


def teaching_history(m, seed, doc, encoded):
    rr = {}
    ids = {}
    endpoints = {}
    head = []
    for arm in d.PRE:
        folder, cfg = teacher.station(m, arm, seed, doc)
        audit, rows = teacher.t.collect(folder, cfg)
        assert audit["training"]["contract"] == cfg["contract"]
        head.append(audit["training"]["initial"])
        endpoints[arm] = audit["training"]["final"]
        ids[arm] = sha256_file(folder / "complete.json")
        matches = {}
        for (i, z), row in zip(encoded, rows, strict=True):
            assert i not in matches and i == row["id"] and row["n_in"] == len(z)
            matches[i] = row
        rr[arm] = matches
    assert len(set(head)) == 1 and len(set(endpoints.values())) == 2
    return rr, dict(initial=head[0], finals=endpoints, teaching=ids)


def collect(m, seed, check):
    pin = components(m, seed)
    teach, _, doc = d.read(m)
    raw, verified = teaching_history(m, seed, doc, teach)
    records, log = d.teaching_set()
    assert log == doc["train"]
    tok = d.d.p.tokenizers([m])[m]
    prompts = dict(teach)
    examples = []
    scores = []
    flags = []
    counter = Counter()
    passed = []
    for i, q, g, s, t, x, y in records:
        drafts = (x, y) if x.final == g else (y, x)
        valid, err = [tuple(d.d.p.trace(z)) for z in drafts]
        assert valid[-1] == g and err[-1] != g
        pp = d.d.parent.prompts({m: tok}, q, s, t)[m]
        ids = [i + ":" + tag for tag in d.prose.MODES[1:]]
        assert pp == [prompts[idx] for idx in ids]
        values = [[raw[arm][idx] for idx in ids] for arm in d.PRE]
        grades = np.asarray(
            [
                [checkup.grade(v, g, err[-1], valid, err) for v in pair]
                for pair in values
            ]
        )
        scores.append(grades)
        flags.append(x.final == g)
        ok = bool(grades[:, :, checkup.NAMES.index("yes")].all())
        passed.append(ok)
        counter["presented"] += 1
        if not ok:
            continue
        counter["accepted"] += 1
        labels = []
        good = True
        for pair in values:
            yy = []
            for v in pair:
                text = v["raw"]
                tokens = tok.encode(text, add_special_tokens=False)
                if tok.decode(tokens) != text or tok.eos_token_id in tokens:
                    good = False
                yy.append(tokens + [tok.eos_token_id])
            labels.append(yy)
        if not good:
            counter["encoding"] += 1
            continue
        if max(map(len, pp)) + max(len(z) for row in labels for z in row) > 2048:
            counter["length"] += 1
            continue
        examples.append([i, pp, labels])
    n = len(examples) // 8 * 8
    selected = sorted(examples, key=lambda a: hx(["verified-teach", seed, a[0]]))[:n]
    keep = {z[0] for z in selected}
    used = np.array([r[0] in keep for r in records], bool)
    counter["unused_tail"] = len(examples) - n
    counter["retained"] = n
    counter["references"] = sum(
        bool(PATTERN.search(raw[arm][i + ":" + mode]["raw"]))
        for i in keep
        for arm in d.PRE
        for mode in d.prose.MODES[1:]
    )
    assert int(used.sum()) == n and (np.asarray(passed)[used]).all()
    x = np.stack(scores).transpose(1, 0, 2, 3)
    y = {
        k: va.align(x[None, ..., checkup.NAMES.index(k), None], flags)
        for k in joint.NAMES
    }
    v = va.concordance(y)
    assert np.array_equal(v["accepted"][0], np.asarray(passed))
    stats = {}
    for key, mask in (
        ("all", np.ones(len(records), bool)),
        ("accepted", np.array(passed, bool)),
        ("selected", used),
    ):
        if not mask.any():
            continue
        stats[key] = {k: 100 * float(z[0, mask].mean()) for k, z in v.items()}
        stats[key]["format"] = 100 * float(
            x[:, mask, :, checkup.NAMES.index("block")].mean()
        )
        stats[key]["n"] = int(mask.sum())
    f, ref = paths(m, seed)
    if not f.is_file() and not check:
        d.d.cache.write(f, selected)
    assert list(d.d.cache.decode(f)) == selected
    schedules = verify_arms(selected, seed) if n >= 128 else {}
    publication = dict(
        pin=pin,
        seed=seed,
        reader=m,
        teachers=verified,
        measures=stats,
        counts=dict(counter),
        source=hx(selected),
        archive=sha256_file(f),
        schedules=schedules,
        advance=n >= 128,
    )
    if not check and not ref.exists():
        save_json(ref, publication)
    assert load_json(ref) == publication
    print(m, seed, counter, hx(publication), flush=True)


def training(cfg, tok):
    m, seed, arm = cfg["model"], cfg["seed"], cfg["arm"]
    f, ref = paths(m, seed)
    report = load_json(ref)
    assert sha256_file(f) == report["archive"] and report["pin"] == components(m, seed)
    bank = list(d.d.cache.decode(f))
    assert hx(bank) == report["source"] and len(bank) == report["counts"]["retained"]
    data, proof = pair_arms(bank, seed, arm)
    assert proof == cfg["contract"] == report["schedules"][arm]
    return data, proof


def toy():
    rows = [[i, [[i], [i + 1]], [[[2], [3, 4]], [[6], [5, 7]]]] for i in range(8)]
    x = verify_arms(rows, 183001)
    assert len({r["credit"] for r in x.values()}) == 4
    for arm in ("F", "L"):
        a, _ = pair_arms(rows, 183001, arm)
        b, _ = pair_arms(rows, 183001, "R" + arm)
        assert all(t == b[j ^ 1][1] and q == b[j][0] for j, (q, t, w) in enumerate(a))
    va.check_examples()


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("m", choices=d.READERS)
    ap.add_argument("seed", type=int, choices=d.SEEDS)
    ap.add_argument("--check", action="store_true")
    toy()
    collect(**vars(ap.parse_args()))
