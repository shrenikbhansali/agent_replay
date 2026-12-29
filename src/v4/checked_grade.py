"""Evaluate the unchanged path and one-operation tests for fully verified transfer."""

from fractions import Fraction
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import checked_student as student, checked_sources as src, checked_data as d
from .order_inputs import digest

CHECKS = src.OUT / "checks"
NAMES = ("correct", "error", "exact_path", "wrong_path", "parsed", "cap")


def single(item, gold, ok, bad, one):
    seq = d.path_check.parse(item)[0]
    parsed = bool(seq) and (not one or len(seq) == 1)
    last = seq[-1] if parsed else None
    assert (ok is None) == (bad is None)
    if ok is not None:
        assert ok[-1] == gold and bad[-1] != gold
        assert not one or len(ok) == len(bad) == 1
    right = last == gold
    error = bad is not None and last == bad[-1]
    exact = seq == ok
    wrong = seq == bad
    assert not (right and error) and (not exact or right) and (not wrong or error)
    assert not one or (right, error) == (exact, wrong)
    return right, error, exact, wrong, parsed, not item["ended"]


def grade(m, arm, seed, verify):
    root, cfg = student.station(m, arm, seed)
    report, rows = student.collect(root, cfg)
    child = student.bank.other(m)
    assert cfg["reader"] == child and cfg["teacher"] == m
    proof = report["training"]
    _, contract = student.bank.training(cfg, None)
    assert (
        contract == proof["contract"] == cfg["contract"]
        and proof["initial"] != proof["final"]
    )
    _, _, ev, marks = d.read(child)
    assert hx(ev) == cfg["evaluation"] and len(ev) == len(rows) == 21078
    entry = {}
    for (key, ids), row in zip(ev, rows, strict=True):
        assert row["id"] == key and key not in entry and row["n_in"] == len(ids)
        entry[key] = row
    store = {}
    panels = {}
    for task, n, h in zip(d.DOMAINS, d.COUNTS, d.HIDDEN, strict=True):
        one = task not in d.PRIMARY
        modes = ("work", "direct") if one else ("choose",)
        ids = []
        results = []
        flags = []
        for i, g, a, b, conflict, right, wrong in marks[task]:
            assert conflict == (right is not None) == (wrong is not None)
            if conflict:
                assert bool(a) != bool(b)
                right = d.path_check.canonical(right)
                wrong = d.path_check.canonical(wrong)
            ids.append(i)
            flags.append([a, b, conflict])
            records = []
            for mode in modes:
                pair = []
                for j in (0, 1):
                    key = f"{i}:{mode}:{j}" if one else f"o37:{i}:choose{j}"
                    pair.append(single(entry.pop(key), Fraction(g), right, wrong, one))
                records.append(pair)
            results.append(records)
        x = np.array(results, dtype=np.uint8)
        z = np.array(flags, dtype=bool)
        assert len(set(ids)) == n and x.shape == (n, len(modes), 2, len(NAMES))
        assert z.shape == (n, 3) and int(z[:, 2].sum()) == h
        assert np.all(x[..., 0] + x[..., 1] <= x[..., 4]) and np.all(
            x[..., 4] + x[..., 5] <= 1
        )
        store[task] = x
        store[task + "_f"] = z
        panels[task] = dict(
            ids=hx(ids), n=n, totals=x.sum(0).tolist(), flags=z.sum(0).tolist()
        )
    assert not entry
    graded = root / "scores.npz"
    if not verify and not graded.exists():
        np.savez_compressed(graded, **store)
    with np.load(graded, allow_pickle=False) as file:
        assert digest(dict(file)) == digest(store)
    record = dict(
        plan=src.verify(),
        source=sha256_file(root / "complete.json"),
        reader=child,
        teacher=m,
        arm=arm,
        seed=seed,
        program=sha256_file(__file__),
        initial=proof["initial"],
        final=proof["final"],
        attempt=report["job"],
        response_digest=report["file"],
        measured=sha256_file(graded),
        bank=cfg["bank"],
        fields=list(NAMES),
        digest=digest(store),
        panels=panels,
    )
    out = CHECKS / (root.name + ".json")
    if not verify and not out.exists():
        save_json(out, record)
    assert load_json(out) == record
    print(m, child, arm, seed, record["digest"])


if __name__ == "__main__":
    grade(**student.args(True))
