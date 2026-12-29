"""Paired terminal and entire-path grades for the ordinary teaching protocol."""

from fractions import Fraction
import numpy as np
from tiebench import hx, sha256_file, save_json, load_json
from . import logged_learn as fit, logged_data as d, checked_grade as g
from .order_inputs import digest

CHECKS = d.OUT / "checks"
FIELDS = (*g.NAMES, "one", "one_error", "one_valid")


def single(item, good, bad, one):
    result = g.single(item, good[-1], good, bad, one)
    if one:
        return result + result[:2] + (result[4],)
    parsed = d.d.path_check.parse(item)[0]
    return result + (
        len(parsed) == 1 and parsed[0] == good[-1],
        len(parsed) == 1 and parsed[0] == bad[-1],
        len(parsed) == 1,
    )


def grade(m, a, s, reader, arm, verify):
    folder, cfg = fit.station(m, a, s, reader, arm)
    rec, data = fit.io.collect(folder, cfg)
    _, contract = fit.b.training(cfg, None)
    proof = rec["training"]
    assert contract == proof["contract"] and proof["initial"] != proof["final"]
    rows, truth = fit.evaluation(cfg)
    by = {}
    for (i, x), raw in zip(rows, data, strict=True):
        assert i == raw["id"] and len(x) == raw["n_in"] and i not in by
        by[i] = raw
    store = {}
    counts = {}
    for t, n in zip(d.d.DOMAINS, d.d.HIDDEN, strict=True):
        ids = []
        points = []
        for i, answer, left, right, hit, r, w in truth[t]:
            assert hit and left != right
            good, bad = d.d.path_check.canonical(r), d.d.path_check.canonical(w)
            assert good[-1] == Fraction(answer) != bad[-1]
            pair = []
            for mode in ("work", "direct"):
                one = mode == "direct" or t not in d.d.PRIMARY
                # The final-only task needs one value, even on multi-stage cases.
                positive = (good[-1],) if mode == "direct" else good
                negative = (bad[-1],) if mode == "direct" else bad
                views = [
                    single(by.pop(f"{i}:{mode}:{j}"), positive, negative, one)
                    for j in (0, 1)
                ]
                pair.append(views if left else views[::-1])
            points.append(pair)
            ids.append(i)
        x = np.array(points, dtype=np.uint8)
        assert x.shape == (n, 2, 2, len(FIELDS)) and len(set(ids)) == n
        assert np.all(x[..., 0] + x[..., 1] <= x[..., 4]) and np.all(
            x[..., 6] + x[..., 7] <= x[..., 8]
        )
        assert np.all(x[..., 2:4] <= x[..., :2]) and np.all(x[..., 4] + x[..., 5] <= 1)
        store[t] = x
        counts[t] = dict(ids=hx(ids), n=n, totals=x.sum(0).tolist())
    assert not by
    file = folder / "scores.npz"
    if not verify and not file.exists():
        np.savez_compressed(file, **store)
    with np.load(file, allow_pickle=False) as f:
        assert digest(dict(f)) == digest(store)
    meta = dict(
        plan=d.PLAN,
        teacher=m,
        policy=a,
        seed=s,
        reader=reader,
        arm=arm,
        file=sha256_file(file),
        digest=digest(store),
        program=sha256_file(__file__),
        bank=cfg["bank"],
        origin=sha256_file(folder / "complete.json"),
        attempt=rec["job"],
        panels=counts,
        fields=list(FIELDS),
        initial=proof["initial"],
        final=proof["final"],
    )
    out = CHECKS / (folder.name + ".json")
    if not verify and not out.exists():
        save_json(out, meta)
    assert load_json(out) == meta
    print(folder.name, hx(meta))


def load(m, a, s, reader, arm):
    folder, cfg = fit.station(m, a, s, reader, arm)
    path = CHECKS / (folder.name + ".json")
    doc = load_json(path)
    assert (
        doc["plan"] == d.PLAN
        and doc["bank"] == cfg["bank"]
        and doc["program"] == sha256_file(__file__)
    )
    assert (doc["teacher"], doc["policy"], doc["seed"], doc["reader"], doc["arm"]) == (
        m,
        a,
        s,
        reader,
        arm,
    )
    assert doc["fields"] == list(FIELDS) and doc["origin"] == sha256_file(
        folder / "complete.json"
    )
    source = load_json(folder / "complete.json")
    assert source["config"] == cfg and source["file"] == sha256_file(
        folder / (source["job"] + ".json.gz")
    )
    assert (
        doc["initial"] == source["training"]["initial"]
        and doc["final"] == source["training"]["final"]
    )
    assert doc["file"] == sha256_file(folder / "scores.npz")
    with np.load(folder / "scores.npz", allow_pickle=False) as f:
        data = dict(f)
    assert digest(data) == doc["digest"]
    for t in d.d.DOMAINS:
        assert doc["panels"][t]["totals"] == data[t].sum(0).tolist()
    return data, doc, sha256_file(path)


if __name__ == "__main__":
    grade(**fit.options(True))
