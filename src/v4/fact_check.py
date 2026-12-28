"""Regenerate the pairs of stories and the entire question order, then parse all outputs."""

from fractions import Fraction
import gzip
import json
import numpy as np

from tiebench import hx, sha256_file, save_json, load_json
from . import fact_data as d, fact_bank as bank, fact_run as launch, path_check
from .order_inputs import digest

FIELDS = (
    "accuracy",
    "first_right",
    "strict",
    "other",
    "first_other",
    "strict_other",
    "any_other",
    "joint",
    "wrong_extra",
    "single",
    "many",
    "invalid",
    "cap",
    "loose",
    "right_then_other",
    "other_then_right",
)


def grade(output, good, bad=None, total=None):
    answer = Fraction(good)
    wrong = None if bad is None else Fraction(bad)
    assert answer != wrong
    values, loose = path_check.parse(output)
    first = values[0] if values else None
    end = values[-1] if values else None
    return [
        end == answer,
        first == answer,
        values == (answer,),
        wrong is not None and end == wrong,
        wrong is not None and first == wrong,
        wrong is not None and values == (wrong,),
        wrong is not None and wrong in values,
        total is not None and end == total,
        len(values) > 1 and end != answer,
        len(values) == 1,
        len(values) > 1,
        not values,
        not output["ended"],
        loose == answer,
        wrong is not None and first == answer and end == wrong,
        wrong is not None and first == wrong and end == answer,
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
    cases = d.cases()
    assert hx(cases) == meta["tests"]["raw"]
    assert bank.assemble(reader, tok) == (tr, meta["tokens"])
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

    assert len(te) == len(records) == rec["n"] == 33972
    source_rows = iter(zip(records, te, strict=True))
    report = {}
    table = {}
    for t, rows in cases.items():
        pages = []
        assert meta["tests"]["panels"][t] == dict(n=len(rows), digest=hx(rows))
        for i, row in enumerate(rows):
            cells = []
            for tag, _ in d.prompts(t, row):
                if tag.startswith(("ask", "read", "only")):
                    key = "answer" if not tag.startswith("read") else "read"
                    k = int(tag[4] if not tag.startswith("ask") else tag[3])
                    good = row[key][k]
                    wrong = row[key][1 - k]
                    total = sum(row["answer"])
                elif tag.startswith("joint"):
                    good = sum(row["answer"])
                    wrong = total = None
                else:
                    assert tag.startswith("ic")
                    key = int(tag.split("_")[0][2:])
                    good = row[key]["answer"]
                    wrong = total = None
                pair = []
                for mode in (0, 1):
                    reply, (name, ids) = next(source_rows)
                    assert name == reply["id"] == f"{t}:{i}:{tag}:{mode}"
                    assert reply["n_in"] == len(ids) and 1 <= reply["n_out"] <= 96
                    assert reply["ended"] or reply["n_out"] == 96
                    pair.append(grade(reply, good, wrong, total))
                cells.append(pair)
            pages.append(cells)
        columns = [tag for tag, _ in d.prompts(t, rows[0])]
        a = np.array(pages, dtype=np.uint8)
        assert a.shape == (len(rows), len(columns), 2, len(FIELDS))
        assert (a[:, :, :, 9:12].sum(-1) == 1).all() and (
            a[..., 0] + a[..., 3] <= 1
        ).all()
        assert np.all(a[..., 2] <= a[..., 0]) and np.all(a[..., 5] <= a[..., 3])
        report[t] = dict(
            columns=columns,
            n=len(rows),
            ids=hx(rows),
            by_instruction=a.sum((0, 1)).tolist(),
        )
        table[t] = a
    assert next(source_rows, None) is None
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
