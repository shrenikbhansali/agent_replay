"""Recreate every question and token path, then verify counts and grades by case."""

from collections import defaultdict
from itertools import product
import gzip
import json
import math
import numpy as np

from tiebench import sha256_file, load_json, save_json, hx
from . import dual_run as run, once as d, dual_prompts as dual, once_check as base
from .order_inputs import digest


OUTCOMES = base.OUTCOMES + ("relative", "log_odds")


def point(row, item, paths, lp):
    observed = base.point(row, item, paths, lp)
    delta = sum(lp[0]) - sum(lp[1])
    # Stable restricted probability, including extremely improbable answers.
    prob = math.exp(-float(np.logaddexp(0.0, -delta)))
    if observed[15] > 1e-45:
        assert abs(prob - observed[9] / observed[15]) < 1e-7
    return observed + (prob, delta)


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
        trained["contract"] == run.teacher(reader, arm, seed)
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
        assert len({a[-3] for a in stimuli}) == 1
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
            and (array[..., :-1] >= 0).all()
            and (array[:, :, :, :6].sum(-1) == 1).all()
        )
        mask = array[:, 0, 0, -3] == 0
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
        protocol=dual.LOCK,
        parent_grade=sha256_file(base.__file__),
        program=sha256_file(__file__),
        tasks=tasks,
        early=trained["initial"],
        late=trained["final"],
        input=cfg["cache"],
        job=rec["job"],
    )
    dest = dual.OUT / "checks" / (folder.name + ".json")
    if not check and not dest.exists():
        save_json(dest, report)
    assert load_json(dest) == report
    print("verified", folder.name, len(keyset))


if __name__ == "__main__":
    grade(**run.args(True))
