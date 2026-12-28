"""Recreate every question and token path, then verify counts and grades by case."""

from collections import defaultdict
from itertools import product
import gzip
import json
import math
import numpy as np

from tiebench import sha256_file, load_json, save_json, hx
from . import once_run as run, once as d, path_check
from .order_inputs import digest

OUTCOMES = (
    "correct",
    "wrong",
    "other",
    "multiple",
    "invalid",
    "cap",
    "last",
    "string",
    "wrong_string",
    "mass",
    "bad_mass",
    "branch",
    "bad_branch",
    "one_token",
    "bad_one_token",
    "coverage",
    "shared",
)


def point(row, item, paths, lp):
    # In production, decoding removes special tokens and outer whitespace before parsing.
    ans = path_check.parse(row)[0]
    yes = item["right"]
    no = item["wrong"]
    assert yes != no and len(lp) == len(paths) == 2
    valid = ans == (yes,)
    wrong = ans == (no,)
    other = len(ans) == 1 and not valid and not wrong
    multiple = len(ans) > 1
    invalid = row["ended"] and not ans
    cap = not row["ended"]
    assert sum([valid, wrong, other, multiple, invalid, cap]) == 1
    last = bool(ans and ans[-1] == yes)
    canonical = row["ended"] and row["raw"] == str(yes)
    exact_bad = row["ended"] and row["raw"] == str(no)
    assert not canonical or valid
    assert not exact_bad or wrong
    for path, logs in zip(paths, lp):
        assert len(logs) == len(path) and all(
            math.isfinite(z) and z <= 1e-8 for z in logs
        )
    j = next(k for k, (u, v) in enumerate(zip(*paths)) if u != v)
    assert paths[0][:j] == paths[1][:j] and lp[0][:j] == lp[1][:j]
    a, b = [math.exp(sum(y)) for y in lp]
    c, e = [math.exp(y[j]) for y in lp]
    assert a + b < 1 + 1e-7 and c + e < 1 + 1e-7
    assert a <= c + 1e-7 and b <= e + 1e-7
    return (
        valid,
        wrong,
        other,
        multiple,
        invalid,
        cap,
        last,
        canonical,
        exact_bad,
        a,
        b,
        c,
        e,
        (j == 0) * c,
        (j == 0) * e,
        a + b,
        j,
    )


def grade(reader, arm, seed, check):
    folder, cfg = run.station(reader, arm, seed)
    receipt = folder / "complete.json"
    rec = load_json(receipt)
    assert rec["config"] == cfg
    f = folder / (rec["job"] + ".json.gz")
    assert sha256_file(f) == rec["saved"]
    src = load_json(d.BANK)
    tok = d.p.tokenizers([reader])[reader]
    rows, info = d.materials()
    inputs, desc = d.encoded(tok, reader, rows)
    assert (
        info == src["census"]
        and hx(rows) == src["examples"]
        and desc == src["model"][reader]
    )
    trained = rec["train"]
    assert (
        trained["contract"]
        == load_json(d.pack.paths(reader, "train")[1])["summary"]["seeds"][str(seed)]
        and trained["initial"] != trained["final"]
    )
    with gzip.open(f, "rt") as stream:
        data = json.load(stream)
    logs = data["lp"]
    answers = data["rows"]
    assert (
        len(inputs)
        == len(answers)
        == len(logs)
        == len(rows) * len(d.MODES) * 2
        == rec["n"]
    )
    by = defaultdict(list)
    source = iter(zip(inputs, answers, strict=True))
    keyset = set()
    for item in rows:
        stimuli = []
        for mode, pos in product(d.MODES, (0, 1)):
            (k, ids, paths), g = next(source)
            assert k == g["id"] == f"{item['id']}_{mode}_{pos}" and k not in keyset
            keyset.add(k)
            assert (
                len(ids) == g["n_in"]
                and 1 <= g["n_out"] <= 96
                and (g["ended"] or g["n_out"] == 96)
            )
            for path, label in zip(paths, ("right", "wrong")):
                assert (
                    tok.decode(path[:-1]) == str(item[label])
                    and path[-1] == tok.eos_token_id
                )
            stimuli.append(point(g, item, paths, logs[k]))
        assert len({a[-1] for a in stimuli}) == 1
        by[item["id"].split("-")[0]].append((item, stimuli))
    assert keyset == set(logs) and next(source, None) is None
    arrays = {}
    tasks = {}
    for key, xs in by.items():
        array = np.asarray([v for s, v in xs], dtype=float).reshape(
            len(xs), len(d.MODES), 2, len(OUTCOMES)
        )
        assert (
            np.isfinite(array).all()
            and (array >= 0).all()
            and (array[:, :, :, :6].sum(-1) == 1).all()
        )
        mask = array[:, 0, 0, -1] == 0
        assert int(mask.sum()) == desc["by_task"][key]["first_token_distinct"]
        unique = np.array([s["unique"] for s, _ in xs])
        words = np.array([s["words"] for s, _ in xs])
        assert unique.sum() == info[key]["design"]["unique"]
        arrays.update(
            {
                key: array,
                key + "_unique": unique,
                key + "_initial": mask,
                key + "_words": words,
            }
        )
        tasks[key] = dict(
            n=len(xs),
            cases=hx([s["id"] for s, _ in xs]),
            distinct=int(mask.sum()),
            correct=array[:, :, :, 0].mean((0, 2)).tolist(),
            bad=array[:, :, :, 1].mean((0, 2)).tolist(),
        )
    path = folder / "scores.npz"
    if not check and not path.exists():
        np.savez_compressed(path, **arrays)
    with np.load(path, allow_pickle=False) as store:
        assert set(arrays) == set(store.files) and all(
            np.array_equal(v, store[k]) for k, v in arrays.items()
        )
    report = dict(
        source=sha256_file(receipt),
        run=rec["saved"],
        measured=sha256_file(path),
        digest=digest(arrays),
        reader=reader,
        arm=arm,
        seed=seed,
        protocol=d.LOCK,
        program=sha256_file(__file__),
        tasks=tasks,
        early=trained["initial"],
        late=trained["final"],
        input=cfg["cache"],
        job=rec["job"],
    )
    dest = d.OUT / "checks" / (folder.name + ".json")
    if not check and not dest.exists():
        save_json(dest, report)
    assert load_json(dest) == report
    print("verified", folder.name, len(keyset))


if __name__ == "__main__":
    grade(**run.args(True))
