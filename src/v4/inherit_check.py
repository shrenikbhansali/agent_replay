"""Rebuild every supervised pair and grade the two parts of each held-out reply."""

from collections import defaultdict
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import inherit_student as r, inherit_inputs as d, draft_check as a
from .order_inputs import digest

OUT = d.OUT / "checks"


def grade(m, arm, seed, check):
    a.smoke()
    root, cfg = r.station(m, arm, seed)
    receipt, rows = d.teacher.collect(root, cfg)
    tr = receipt["training"]
    tok = d.d.p.tokenizers([m])[m]
    _, proof = r.b.training(cfg, tok)
    assert proof == tr["contract"] == cfg["contract"]
    assert tr["initial"] != tr["final"]
    _, ev, info = d.read(m)
    iterator = iter(zip(ev, rows, strict=True))
    data = defaultdict(list)
    for event in d.d.parent.evaluation():
        _, (task, i, q, g, (_, x), (_, y)), flags, use = event
        prompts = [(k, w) for k, w in d.d.prompts(m, tok, event) if k.endswith(":free")]
        assert len(prompts) == 2
        correct = incorrect = ()
        if flags["hidden"]:
            v, w = (x, y) if flags["s0"] else (y, x)
            assert v.final == g and w.final != g
            correct, incorrect = [tuple(d.d.p.trace(p)) for p in (v, w)]
        views = []
        for name, tokens in prompts:
            (key, ids), item = next(iterator)
            assert (
                name == key == item["id"] and tokens == ids and len(ids) == item["n_in"]
            )
            views.append(
                a.grade(
                    item, g, incorrect[-1] if incorrect else None, correct, incorrect
                )
            )
        data[task].append(
            (i, views, [flags[k] for k in ("s0", "s1", "conflict", "hidden")] + [use])
        )
    assert next(iterator, None) is None and len(rows) == 7434
    panels = {}
    store = {}
    for t, entries in data.items():
        ids, grade_table, flags = zip(*entries)
        assert len(set(ids)) == len(ids) == info["panels"][t]
        x = np.asarray(grade_table, dtype=np.int32)
        z = np.asarray(flags, dtype=bool)
        assert x.shape == (len(ids), 2, len(a.NAMES))
        assert z[:, 3].sum() == info["panels"][t + "_hidden"]
        assert z[:, 4].sum() == info["panels"][t + "_use"]
        assert z[:, 3:].any(1).all()
        assert (x[..., 0] + x[..., 1] <= 1).all()
        store[t] = x
        store[t + "_f"] = z
        panels[t] = dict(
            ids=hx(ids), n=len(ids), totals=x.sum(0).tolist(), flags=z.sum(0).tolist()
        )
    scores = root / "scores.npz"
    if not scores.exists() and not check:
        np.savez_compressed(scores, **store)
    with np.load(scores, allow_pickle=False) as file:
        assert digest(dict(file)) == digest(store)
    report = dict(
        reader=m,
        arm=arm,
        seed=seed,
        plan=d.LOCK,
        program=sha256_file(__file__),
        scorer=sha256_file(a.__file__),
        start=tr["initial"],
        end=tr["final"],
        source=sha256_file(root / "complete.json"),
        attempt=receipt["job"],
        response_digest=receipt["file"],
        measured=sha256_file(scores),
        digest=digest(store),
        panels=panels,
    )
    dest = OUT / (root.name + ".json")
    if not check and not dest.exists():
        save_json(dest, report)
    assert load_json(dest) == report
    print(m, arm, seed, report["digest"])


if __name__ == "__main__":
    grade(**r.args(True))
