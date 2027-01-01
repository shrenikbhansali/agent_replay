"""Re-encode and check the independent evaluation bank. Never export text."""

import argparse
import os

from tiebench import hx, load_json, save_json, sha256_file
from . import (
    signed_bank as b,
    signed_advice as a,
    suggestion_data as d,
    equation_grade as g,
)

UPGRADE = a.ROOT / "prereg/v4_signed_upgrade.md"
STRATA = ("word", "table", "math")
PANEL = {"asdiv": "word", "multi": "word", "table": "table", "math": "math"}
ADVISERS = ("o37", "o332")
OUT = a.FREEZE.parent
HOME = a.HOME / "transfer"


def proposals(model, check):
    if check:
        tok = b.b.prep(d.p.tokenizers([model])[model], model)
    rows = {}
    proofs = []
    for part in range(4):
        src = b.HOME / f"{model}-{part}"
        card = load_json(src / "complete.json")
        cfg = card["config"]
        if check:
            ids, enc, test = b.inputs(model, part, tok)
            assert cfg == test and os.environ["SLURM_JOB_ID"] != card["job"]
        path = src / (card["job"] + ".json")
        assert card["file"] == sha256_file(path)
        items = load_json(path)
        assert len(items) == cfg["n"] and hx([x["id"] for x in items]) == cfg["ordered"]
        proofs.append(hx(card))
        for i, x in enumerate(items):
            if check:
                assert x["id"] == ids[i] and x["n_in"] == len(enc[i])
            assert x["id"] not in rows and 1 <= x["n_out"] <= cfg["cap"]
            assert x["ended"] or x["n_out"] == cfg["cap"]
            rows[x["id"]] = (x["raw"], g.inspect(x))
    return rows, proofs


def panels(check=False):
    questions, meta = b.cohort()
    (left, first), (right, second) = [proposals(k, check) for k in b.MODELS]
    ids = {u for task in questions.values() for u, _, _ in task}
    assert ids == set(left) == set(right)
    conflicts, sample = {}, {}
    desc = {}
    for k, task in questions.items():
        whole = [(k, u, q, y, left[u], right[u]) for u, q, y in task]
        selected = [r for r in whole if d.p.conflict(r[2], r[3], r[4][1], r[5][1])]
        assert all(
            d.path_check.conditions(q, y, x, z, s, t)["hidden"]
            for _, _, q, y, (s, x), (t, z) in selected
        )
        conflicts[k] = selected
        sample[k] = sorted(whole, key=lambda z: hx(["signed-unconditional", z[1]]))[
            :256
        ]
        assert len(sample[k]) == 256
        desc[k] = dict(
            n=len(whole),
            conflicts=len(selected),
            all_ids=hx([r[1] for r in whole]),
            cohort=hx([r[1] for r in selected]),
            sample=hx([r[1] for r in sample[k]]),
            legal_pair=sum(g.legal(r[4][1]) and g.legal(r[5][1]) for r in whole),
            pass_counts=[sum(g.success(r[i][1], r[3]) for r in whole) for i in (4, 5)],
        )
    strata = {t: sum(len(conflicts[k]) for k in PANEL if PANEL[k] == t) for t in STRATA}
    manifest = dict(
        program=sha256_file(__file__),
        bank=meta,
        teacher=[first, second],
        splits=desc,
        primary_n=strata,
        minimum_met=min(strata.values()) >= 50,
        protocols=[sha256_file(x) for x in (b.PLAN, a.PLAN, UPGRADE)],
        modules={
            m.__name__: sha256_file(m.__file__)
            for m in (g, g.expr, d, d.p, d.path_check, b)
        },
    )
    if not check:
        assert manifest == load_json(OUT / "bank.json")
    return conflicts, sample, manifest


def evaluation(conflicts, sample):
    for task in b.SRC:
        for _, uid, q, y, (s, x), (t, z) in conflicts[task]:
            right = int(z.final == y)
            for i, (a0, b0) in enumerate(d.DISPLAYS):
                good = right ^ a0 ^ b0
                for j, cue in enumerate((None, good, 1 - good)):
                    yield f"h:{uid}:{i}:{j}", d.text(q, (s, t), a0, b0, cue)
            a0, b0 = d.display(uid)
            for j in (0, 1):
                yield (
                    f"p:{uid}:{j}",
                    d.text(q, (s, t), a0, b0, right ^ a0 ^ b0 ^ j, True),
                )
        for _, uid, q, _, (s, _), (t, _) in sample[task]:
            for j, cue in enumerate((None, 0, 1)):
                yield f"u:{uid}:{j}", d.text(q, (s, t), *d.display(uid), cue)
            yield f"u:{uid}:3", d.p.bare(q)


def packed(reader):
    meta = load_json(OUT / f"{reader}.json")
    bank = load_json(OUT / "bank.json")
    path = HOME / (reader + ".gz")
    assert meta["reader"] == reader and meta["bank"] == hx(bank)
    assert bank["program"] == sha256_file(__file__) and meta["file"] == sha256_file(
        path
    )
    ev = list(d.td.cache.decode(path))
    assert hx(ev) == meta["inputs"] and len(ev) == meta["n"]
    return ev, meta


def prepare():
    conflicts, sample, manifest = panels(True)
    dest = OUT / "bank.json"
    if not dest.exists():
        save_json(dest, manifest)
    assert manifest == load_json(dest)
    print(manifest["primary_n"], flush=True)
    for r in d.READERS:
        tok = d.p.tokenizers([r])[r]
        ev = [
            [uid, d.td.v.encode(tok, r, txt)]
            for uid, txt in evaluation(conflicts, sample)
        ]
        ids = [v[0] for v in ev]
        assert (
            len(ids) == len(set(ids)) == sum(manifest["primary_n"].values()) * 14 + 4096
        )
        width = max(len(z) for k, z in ev)
        assert width <= 4096
        path = HOME / (r + ".gz")
        if not path.exists():
            d.td.cache.write(path, ev)
        meta = dict(
            reader=r,
            bank=hx(manifest),
            n=len(ev),
            longest=width,
            inputs=hx(ev),
            file=sha256_file(path),
            population=hx(ids),
            job=os.environ["SLURM_JOB_ID"],
        )
        ref = OUT / f"{r}.json"
        if not ref.exists():
            save_json(ref, meta)
        assert packed(r)[0] == ev
        print(r, len(ev), width, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    argparse.ArgumentParser().parse_args()
    prepare()
