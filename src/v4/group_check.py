"""Regenerate the raw expressions and the entire question order, then parse all outputs."""

from collections import defaultdict
from fractions import Fraction
import gzip
import json
import numpy as np

from tiebench import hx, sha256_file, save_json, load_json
from . import group_data as d, group_bank as bank, group_run as launch, path_check
from .order_inputs import digest

FIELDS = (
    "correct",
    "specific",
    "subtotal",
    "bad_subtotal",
    "right_steps",
    "bad_steps",
    "single",
    "multi",
    "other",
    "cap",
    "loose",
    "overlap",
    "tokens",
)
INSTRUCTIONS = ("work", "direct")


def grade(output, good, bad):
    success = tuple(map(Fraction, good))
    wrong = tuple(map(Fraction, bad))
    result, loose = path_check.parse(output)
    first = result[0] if result else None
    end = result[-1] if result else None
    varying = bool(wrong) and success[-1] != wrong[-1]
    return [
        end == success[-1],
        varying and end == wrong[-1],
        len(success) == 2 and first == success[0],
        bool(wrong) and first == wrong[0],
        result == success,
        bool(wrong) and result == wrong,
        len(result) == 1,
        len(result) > 1,
        not result,
        not output["ended"],
        loose == success[-1],
        bool(wrong) and success[0] == wrong[0],
        output["n_out"],
    ]


def check_all(reader, dose, arm, seed, check):
    folder, cfg = launch.station(reader, dose, arm, seed)
    dest = folder / "complete.json"
    rec = load_json(dest)
    assert rec["config"] == cfg
    source = folder / (rec["job"] + ".json.gz")
    assert sha256_file(source) == rec["output_hash"]
    with gzip.open(source, "rt") as f:
        records = json.load(f)
    tr, te, meta = bank.load(reader)
    tok = d.p.tokenizers([reader])[reader]
    cases, numbers = d.cases()
    assert numbers == meta["tests"]["source"] and hx(cases) == meta["tests"]["raw"]
    assert bank.queries(reader, tok) == (te, meta["tests"])
    if arm == "base":
        assert rec["train"] is None
        initial = final = None
    else:
        selected, proof = bank.batch(tr, dose, seed, arm)
        assert rec["train"]["contract"] == proof == meta["schedules"][f"{dose}_{seed}"]
        assert len(selected) == 8192
        initial, final = rec["train"]["initial"], rec["train"]["final"]
        assert initial != final
    assert len(te) == len(records) == rec["n"] == len(cases) * 2
    lookup = iter(zip(records, te, strict=True))
    lists = defaultdict(lambda: defaultdict(list))
    positions = defaultdict(list)
    stamps = defaultdict(list)
    specific = defaultdict(list)
    for panel, i, j, q, assignment, wrong, pos in cases:
        assert j == len(lists[panel][i])
        row = []
        for mode in INSTRUCTIONS:
            r, (tag, ids) = next(lookup)
            assert tag == r["id"] == f"{panel}:{i}:{j}:{mode}"
            assert (
                r["n_in"] == len(ids)
                and 1 <= r["n_out"] <= 96
                and (r["ended"] or r["n_out"] == 96)
            )
            row.append(grade(r, assignment, wrong))
        lists[panel][i].append(row)
        stamps[panel].append((i, j))
        if j == 0:
            positions[panel].append(-1 if pos is None else pos)
            specific[panel].append(
                [(Fraction(a), Fraction(b)) for a, b in zip(assignment, wrong)]
            )
        elif not panel.startswith("assoc_"):
            assert positions[panel][-1] == 1 - pos and specific[panel][-1] == [
                (Fraction(a), Fraction(b)) for a, b in zip(assignment, wrong)
            ]
        else:
            assert all(
                x == Fraction(y) and z == Fraction(b)
                for (x, z), y, b in zip(specific[panel][-1], wrong, assignment)
            )
    assert next(lookup, None) is None
    table = {}
    report = {}
    for key, groups in lists.items():
        a = np.array(list(groups.values()), np.int16)
        assert a.shape == (len(groups), 2 if key in d.PANELS else 1, 2, len(FIELDS))
        assert (a[:, :, :, 6:9].sum(-1) == 1).all()
        assert (a[:, :, :, 0] + a[:, :, :, 1] <= 1).all()
        assert (a[:, :, :, 4] <= a[:, :, :, 0]).all()
        assert len(stamps[key]) == meta["tests"]["panels"][key]
        if not key.startswith("assoc"):
            assert (a[:, :, :, 5] <= a[:, :, :, 1]).all()
        table[key] = a
        table[key + "_side"] = np.array(positions[key], np.int8)
        report[key] = dict(
            n=len(groups),
            ids=hx(stamps[key]),
            counts=a.sum(0).tolist(),
            sides=np.bincount(table[key + "_side"] + 1, minlength=3).tolist(),
        )
    output = folder / "grades.npz"
    if not check and not output.exists():
        np.savez_compressed(output, **table)
    with np.load(output, allow_pickle=False) as f:
        assert set(f.files) == set(table) and all(
            np.array_equal(f[k], v) for k, v in table.items()
        )
    proof = dict(
        reader=reader,
        arm=arm,
        seed=seed,
        dose=dose,
        archive=sha256_file(dest),
        outputs=sha256_file(source),
        axes=list(FIELDS),
        validator=sha256_file(__file__),
        parse=sha256_file(path_check.__file__),
        early=initial,
        late=final,
        protocol=d.LOCK,
        summary=report,
        grades=sha256_file(output),
        digest=digest(table),
        job=rec["job"],
    )
    target = d.OUT / "checks" / (folder.name + ".json")
    if not check and not target.exists():
        save_json(target, proof)
    assert load_json(target) == proof
    print(reader, dose, arm, seed, "checked", len(cases))


if __name__ == "__main__":
    check_all(**launch.args(True))
