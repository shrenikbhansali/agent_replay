"""Frozen single-chain scoring with hybrid display contracts."""

from argparse import ArgumentParser
from fractions import Fraction
import os
import numpy as np
from tiebench import load_json, save_json, sha256_file, hx
from . import relay_channels as g, practice_scores as p, checked_data as d
from .order_inputs import digest

NAMES = p.FIELDS + ("exact_path", "wrong_path")
DIR = g.OUT / "checks"


def grade(m, s, a, z, verify=False):
    folder, cfg, doc, raw, info = g.outputs(m, s, a, z)
    job = os.environ["SLURM_JOB_ID"]
    assert doc["job"] != job and doc["training"]["contract"] == g.training(cfg, None)[1]
    by = {r["id"]: r for r in raw[-8716:]}
    assert len(by) == 8716 and len(raw) == 8716
    data = {}
    names = {}
    for t, n in zip(d.DOMAINS, d.HIDDEN, strict=True):
        points = []
        keys = []
        for i, gold, left, right, ok, r, w in info[t]:
            assert ok and left != right
            yes, no = d.path_check.canonical(r), d.path_check.canonical(w)
            assert yes[-1] == Fraction(gold) != no[-1]
            pair = []
            for mode in p.MODES:
                need = mode == "direct" or t not in d.PRIMARY
                answers = []
                for j in (0, 1):
                    record = by.pop(f"{i}:{mode}:{j}")
                    base = p.score(record, yes[-1], no[-1], need)
                    parsed = d.path_check.parse(record)[0]
                    good, bad = parsed == yes, parsed == no
                    if mode == "direct":
                        good, bad = parsed == yes[-1:], parsed == no[-1:]
                    assert good <= base[0] and bad <= base[1]
                    if need:
                        assert (good, bad) == base[:2]
                    answers.append((*base, good, bad))
                pair.append(answers if left else answers[::-1])
            keys.append(i)
            points.append(pair)
        x = np.array(points, np.uint8)
        assert x.shape == (n, 2, 2, len(NAMES)) and len(set(keys)) == n
        assert (x[..., 0] + x[..., 1] <= x[..., 2]).all() and (
            x[..., 2] <= x[..., 5]
        ).all()
        assert (x[..., 3] + x[..., 4] <= x[..., 5]).all()
        assert np.array_equal(x[..., :2], x[..., 3:5] * x[..., 2:3])
        assert (x[..., 5] + x[..., 6] <= 1).all()
        data[t] = x
        names[t] = dict(ids=hx(keys), n=n, counts=x.sum(0).tolist())
    assert not by
    path = folder / "scores.npz"
    if not verify and not path.exists():
        np.savez_compressed(path, **data)
    with np.load(path, allow_pickle=False) as f:
        assert digest(dict(f)) == digest(data)
    rec = dict(
        plan=g.PLAN,
        program=sha256_file(__file__),
        fields=list(NAMES),
        contract=hx(cfg["contract"]),
        middle=m,
        seed=s,
        history=a,
        display=z,
        grade=sha256_file(p.__file__),
        bank=cfg["bank"],
        initial=doc["training"]["initial"],
        final=doc["training"]["final"],
        job=doc["job"],
        source=sha256_file(folder / "complete.json"),
        npz=sha256_file(path),
        arrays=digest(data),
        tasks=names,
    )
    check = DIR / (folder.name + ".json")
    if not verify and not check.exists():
        save_json(check, dict(**rec, verified=job))
    saved = load_json(check)
    assert saved.pop("verified") != doc["job"] and saved == rec
    print(folder.name, hx(rec))


def load(m, s, a, z):
    folder, cfg = g.station(m, s, a, z)
    path = DIR / (folder.name + ".json")
    check = load_json(path)
    done = load_json(folder / "complete.json")
    assert check["program"] == sha256_file(__file__) and check["fields"] == list(NAMES)
    assert check["grade"] == sha256_file(p.__file__)
    assert cfg == done["config"] and check["source"] == sha256_file(
        folder / "complete.json"
    )
    assert check["plan"] == g.PLAN and check["bank"] == cfg["bank"]
    assert done["job"] == check["job"] != check["verified"]
    assert check["npz"] == sha256_file(folder / "scores.npz")
    with np.load(folder / "scores.npz", allow_pickle=False) as f:
        values = dict(f)
    assert digest(values) == check["arrays"]
    for k in d.DOMAINS:
        assert values[k].sum(0).tolist() == check["tasks"][k]["counts"]
    return values, check, sha256_file(path)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("m", choices=g.parent.src.MODELS)
    cli.add_argument("s", type=int, choices=g.parent.SEEDS)
    cli.add_argument("a", choices=g.parent.HISTORIES)
    cli.add_argument("z", choices=g.SIDES)
    cli.add_argument("--verify", action="store_true")
    grade(**vars(cli.parse_args()))
