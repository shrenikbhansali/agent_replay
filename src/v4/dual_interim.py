"""Dated draft snapshot. All paired primary seeds without the pending equal-credit control."""

from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import (
    dual_prompts as dual,
    dual_check as audit,
    dual_run as run,
    path_report,
    once as d,
    once_check,
)
from .order_inputs import digest


from . import dual_report


def collect(reader, mode, stage):
    assert (mode, stage) == ("paired", "interim")
    arms, seeds = dual.ARMS[:2], dual.SEEDS
    groups = {}
    files = {}
    masks = {}
    anchors = {}
    repl = {}
    start = defaultdict(set)
    end = defaultdict(set)
    for arm in arms:
        cases = defaultdict(list)
        for seed in seeds:
            folder, cfg = run.station(reader, arm, seed)
            path = dual.OUT / "checks" / (folder.name + ".json")
            proof = load_json(path)
            assert proof["source"] == sha256_file(folder / "complete.json")
            assert proof["run"] == sha256_file(folder / (proof["job"] + ".json.gz"))
            assert proof["measured"] == sha256_file(folder / "scores.npz")
            rec = load_json(folder / "complete.json")
            assert rec["config"] == cfg and proof["protocol"] == dual.LOCK
            assert proof["input"] == sha256_file(d.BANK)
            assert proof["program"] == sha256_file(audit.__file__)
            assert proof["parent_grade"] == sha256_file(once_check.__file__)
            assert (reader, arm, seed) == tuple(
                proof[x] for x in ("reader", "arm", "seed")
            )
            start[seed].add(proof["early"])
            end[seed].add(proof["late"])
            files[folder.name] = sha256_file(path)
            with np.load(folder / "scores.npz", allow_pickle=False) as f:
                x = {k: f[k] for k in f.files}
            assert digest(x) == proof["digest"]
            for k, v in x.items():
                if k not in d.TASKS:
                    assert np.array_equal(masks.setdefault(k, v), v)
                    continue
                a = proof["tasks"][k]
                assert anchors.setdefault(k, a["cases"]) == a["cases"]
                assert v.shape == (a["n"], 6, 2, len(audit.OUTCOMES))
                assert np.allclose(v[:, :, :, 0].mean((0, 2)), a["correct"])
                cases[k].append(v)
        groups[arm] = {t: np.stack(cases[t]) for t in d.TASKS}
    assert all(len(start[s]) == 1 and len(end[s]) == len(arms) for s in seeds)
    return (
        groups,
        masks,
        dict(
            files=files,
            anchors=anchors,
            replayed=repl,
            arms=list(arms),
            seeds=list(seeds),
        ),
    )


def interim(check):
    data = {}
    for reader in d.MODELS:
        groups, masks, meta = collect(reader, "paired", "interim")
        tests = {
            task: dual_report.analyze(groups, masks, task, 177801 + 70 * j)
            for j, task in enumerate(d.TASKS)
        }
        data[reader] = dict(anchors=meta, panels=tests)
    doc = dict(
        program=sha256_file(__file__),
        source=sha256_file(dual_report.__file__),
        protocol=dual.LOCK,
        analysis=sha256_file(path_report.__file__),
        results=data,
    )
    path = dual.OUT / "pair_3fits_interim.json"
    if not check and not path.exists():
        save_json(path, doc)
    assert load_json(path) == doc
    print(sha256_file(path))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--check", action="store_true")
    interim(**vars(cli.parse_args()))
