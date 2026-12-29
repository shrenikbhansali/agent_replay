"""Score the initial block and the box of each response independently; keep every question."""

from collections import defaultdict
from fractions import Fraction
from tiebench import hx, sha256_file, save_json, load_json
import numpy as np
from . import draft_run as run, draft_data as d, prose_check as scorer, path_check
from .order_inputs import digest

EXTRA = ("block", "draft", "draft_error", "path", "wrong_path", "first", "first_wrong")
NAMES = tuple(scorer.LABELS) + EXTRA


def numbers(reply):
    header, beg = d.HEADER, d.BRIDGE
    if not reply.startswith(header) or beg not in reply:
        return ()
    x = reply[len(header) :].split(beg, 1)[0]
    return path_check.parse(dict(raw=x, ended=True))[0]


def grade(z, gold, wrong, a, b):
    draft = numbers(z["raw"])
    valid = bool(draft)
    return list(scorer.point(z, gold, wrong)) + [
        valid,
        valid and draft[-1] == gold,
        valid and wrong is not None and draft[-1] == wrong,
        valid and draft == a,
        valid and draft == b,
        valid and bool(a) and draft[0] == a[0],
        valid and bool(b) and draft[0] == b[0],
    ]


def smoke():
    k = d.HEADER + "2.0\n5/2\n7" + d.BRIDGE
    assert numbers(k + "4") == tuple(map(Fraction, ["2", "2.5", "7"]))
    assert numbers(k.replace("\n7", "\nx")) == ()
    assert numbers(k[1:]) == numbers(k[:-1]) == ()
    s = k + "These five words give the answer " + r"\boxed{8}"
    item = dict(raw=s, n_in=9, n_out=10, ended=True)
    for end in [False, True]:
        item["ended"] = end
        out = grade(item, Fraction(8), Fraction(7), (8,), numbers(k))
        vals = dict(zip(NAMES, out, strict=True))
        assert vals["yes"] == end and vals["verbose_right"] == end
        assert vals["draft_error"] and vals["wrong_path"] and not vals["draft"]


def confirm(m, arm, seed, check):
    smoke()
    folder, cfg = run.station(m, arm, seed)
    meta, rows = run.t.collect(folder, cfg)
    assert meta["training"]["contract"] == cfg["contract"]
    tok = d.p.tokenizers([m])[m]
    indexed = iter(zip(run.inputs(cfg), rows, strict=True))
    grouped = defaultdict(list)
    census = 0
    for sample in d.parent.evaluation():
        _, (task, i, q, g, (s, x), (t, y)), flags, use = sample
        ok = flags["hidden"]
        if ok:
            v, w = (x, y) if flags["s0"] else (y, x)
            assert v.final == g and w.final != g
            yes, no = tuple(d.p.trace(v)), tuple(d.p.trace(w))
            ids = dict(
                free="", valid=d.header(v), invalid=d.header(w), bypass=d.header(None)
            )
        else:
            yes = no = ()
            ids = dict(free="")
        scores = np.zeros((2, len(d.MODES), len(NAMES)), np.int32)
        count = 0
        for k, (ident, inp) in enumerate(d.prompts(m, tok, sample)):
            (actual, tokens), z = next(indexed)
            assert (
                ident == actual == z["id"]
                and tokens == inp
                and len(tokens) == z["n_in"]
            )
            a, mo = divmod(k, len(ids))
            pre = d.MODES[mo]
            assert ident.endswith(":" + pre)
            answer = {**z, "raw": ids[pre] + z["raw"]}
            scores[a, mo] = grade(answer, g, no[-1] if no else None, yes, no)
            if mo:
                assert ok
                assert numbers(answer["raw"]) == (yes, no, ())[mo - 1]
                assert tuple(scores[a, mo, 0:2]) == tuple(
                    scorer.point(z, g, no[-1])[:2]
                )
            count += 1
            census += 1
        assert count == len(ids) * 2
        grouped[task].append(
            (i, scores, [flags[k] for k in ("s0", "s1", "conflict", "hidden")] + [use])
        )
    assert next(indexed, None) is None and census == len(rows)
    tables = {}
    panels = {}
    for task, target, n in zip(
        d.parent.ROWS, (1319, 1000, 1000), (247, 181, 496), strict=True
    ):
        entries = grouped[task]
        key = [r[0] for r in entries]
        scores = np.stack([r[1] for r in entries])
        masks = np.array([r[2] for r in entries], bool)
        assert len(entries) == len(set(key))
        assert scores.shape == (len(entries), 2, 4, len(NAMES))
        assert (
            masks[:, 3].sum() == n
            and masks[:, 4].sum() == target
            and masks[:, 3:].any(axis=1).all()
        )
        assert (scores[~masks[:, 3], :, 1:] == 0).all()
        assert (scores[..., 0] + scores[..., 1] <= 1).all()
        assert (
            scores[..., NAMES.index("draft")] + scores[..., NAMES.index("draft_error")]
            <= scores[..., NAMES.index("block")]
        ).all()
        tables[task] = scores
        tables[task + "_f"] = masks
        panels[task] = dict(
            n=len(entries),
            ids=hx(key),
            totals=scores.sum(0).tolist(),
            flags=masks.sum(0).tolist(),
        )
    path = folder / "scores.npz"
    if not check and not path.exists():
        np.savez_compressed(path, **tables)
    with np.load(path, allow_pickle=False) as r:
        assert sorted(r.files) == sorted(tables) and all(
            np.array_equal(tables[k], r[k]) for k in tables
        )
    doc = dict(
        reader=m,
        arm=arm,
        seed=seed,
        protocol=d.PLAN,
        registry=cfg["registry"],
        program=sha256_file(__file__),
        source=sha256_file(folder / "complete.json"),
        output=meta["file"],
        job=meta["job"],
        early=meta["training"]["initial"],
        late=meta["training"]["final"],
        digest=digest(tables),
        measured=sha256_file(path),
        panels=panels,
    )
    record = d.OUT / "checks" / (folder.name + ".json")
    if not check and not record.exists():
        save_json(record, doc)
    assert load_json(record) == doc
    print(folder.name, hx(doc), len(rows))


if __name__ == "__main__":
    confirm(**run.options(True))
