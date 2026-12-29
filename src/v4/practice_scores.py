"""Recover the strict and relaxed grades of each new student."""

from fractions import Fraction
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import practice_fit as fit, practice_data as cohort, checked_grade as prev
from .order_inputs import digest
from .checked_data import DOMAINS, PRIMARY, HIDDEN

OUT = cohort.OUT / "checks"
FIELDS = ("correct", "error", "valid", "last", "last_error", "numeric", "capped")
MODES = ("work", "direct")


def score(item, r, w, require_one):
    parsed = prev.d.path_check.parse(item)[0]
    strict = bool(parsed) and (not require_one or len(parsed) == 1)
    last = parsed[-1] if parsed else None
    assert r != w
    return (
        strict and last == r,
        strict and last == w,
        strict,
        last == r,
        last == w,
        bool(parsed),
        not item["ended"],
    )


def grade(m, a, s, verify):
    folder, cfg = fit.station(m, a, s)
    report, rows = fit.io.collect(folder, cfg)
    train = report["training"]
    _, contract = cohort.training(cfg, None)
    assert contract == train["contract"] and train["initial"] != train["final"]
    _, inputs, info, _ = cohort.read(m, s)
    assert cfg["evaluation"] == hx(inputs) and len(rows) == len(inputs)
    by = {}
    for (key, prompt), row in zip(inputs, rows, strict=True):
        assert row["id"] == key and row["n_in"] == len(prompt) and key not in by
        by[key] = row
    store = {}
    panels = {}
    for task, n in zip(DOMAINS, HIDDEN, strict=True):
        points = []
        ids = []
        ones = []
        for i, g, left, right, ok, r, w in info[task]:
            assert ok and left != right
            good, bad = prev.d.path_check.canonical(r), prev.d.path_check.canonical(w)
            assert good[-1] == Fraction(g) != bad[-1]
            single = len(good) == len(bad) == 1
            assert single or task in PRIMARY
            ones.append(single)
            ids.append(i)
            pair = []
            for mode in MODES:
                grades = [
                    score(
                        by.pop(f"{i}:{mode}:{j}"),
                        good[-1],
                        bad[-1],
                        mode == "direct" or task not in PRIMARY,
                    )
                    for j in (0, 1)
                ]
                pair.append(grades if left else grades[::-1])
            points.append(pair)
        x = np.array(points, dtype=np.uint8)
        assert len(set(ids)) == n and x.shape == (n, 2, 2, len(FIELDS))
        correct, error, valid, last, wrong, num, capped = np.moveaxis(x, -1, 0)
        assert np.all(correct + error <= valid) and np.all(valid <= num)
        assert np.array_equal(correct, last * valid) and np.array_equal(
            error, wrong * valid
        )
        assert np.all(last + wrong <= num) and np.all(num + capped <= 1)
        # "svamp_one" is itself a complete test set. Use disjoint mask names.
        assert task not in store and task + "_single_mask" not in DOMAINS
        store[task] = x
        store[task + "_single_mask"] = np.array(ones, dtype=bool)
        panels[task] = dict(
            n=n, ids=hx(ids), single=sum(ones), totals=x.sum(0).tolist()
        )
    assert not by
    assert store["tab_single_mask"].sum() == 137
    assert len(store) == 2 * len(DOMAINS)
    if (folder / "scores.npz").exists():
        with np.load(folder / "scores.npz", allow_pickle=False) as old:
            # The initial files had six correct score arrays and one shadowed mask.
            expected = {
                k if k in DOMAINS else k.removesuffix("_single_mask") + "_one": v
                for k, v in store.items()
                if k != "svamp_single_mask"
            }
            assert set(old) == set(expected)
            assert all(np.array_equal(old[k], v) for k, v in expected.items())
    file = folder / "scores_v2.npz"
    if not verify and not file.exists():
        np.savez_compressed(file, **store)
    with np.load(file, allow_pickle=False) as f:
        assert digest(dict(f)) == digest(store)
    rec = dict(
        plan=cohort.PLAN,
        program=sha256_file(__file__),
        teacher=m,
        reader=cfg["reader"],
        seed=s,
        arm=a,
        bank=cfg["bank"],
        receipt=sha256_file(folder / "complete.json"),
        attempt=report["job"],
        measured=sha256_file(file),
        digest=digest(store),
        panels=panels,
        fields=list(FIELDS),
        initial=train["initial"],
        final=train["final"],
    )
    path = OUT / (folder.name + ".json")
    if not verify and not path.exists():
        save_json(path, rec)
    assert load_json(path) == rec
    print(folder.name, rec["digest"])


def load(m, a, s):
    folder, cfg = fit.station(m, a, s)
    path = OUT / (folder.name + ".json")
    ref = load_json(path)
    assert ref["program"] == sha256_file(__file__) and ref["fields"] == list(FIELDS)
    assert ref["plan"] == cohort.PLAN and ref["bank"] == cfg["bank"]
    assert (ref["teacher"], ref["reader"], ref["seed"], ref["arm"]) == (
        m,
        cfg["reader"],
        s,
        a,
    )
    assert ref["receipt"] == sha256_file(folder / "complete.json")
    r = load_json(folder / "complete.json")
    assert r["job"] == ref["attempt"] and r["config"] == cfg
    assert r["file"] == sha256_file(folder / (r["job"] + ".json.gz"))
    assert (
        r["training"]["initial"] == ref["initial"]
        and r["training"]["final"] == ref["final"]
    )
    assert ref["measured"] == sha256_file(folder / "scores_v2.npz")
    with np.load(folder / "scores_v2.npz", allow_pickle=False) as f:
        data = dict(f)
    assert ref["digest"] == digest(data)
    for t in DOMAINS:
        assert data[t].sum(0).tolist() == ref["panels"][t]["totals"]
        assert data[t + "_single_mask"].sum() == ref["panels"][t]["single"]
    return data, ref, sha256_file(path)


if __name__ == "__main__":
    grade(**fit.args(True))
