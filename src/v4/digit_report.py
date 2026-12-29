"""Verify identical matched initializations and score every outcome of the label exchange."""

from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import (
    digit_check as check,
    inherit_digit as b,
    inherit_report as ref,
    digit_effects as calc,
)
from .order_inputs import digest


def load(m, stage):
    old = "reverse" if stage == "screen" else "all"
    data, pointer = ref.load(m, old)
    arms, seeds = ref.SETS[old]
    assert calc.ORDER == (*arms, *b.ARMS)
    extra = defaultdict(list)
    manifest = {}
    for seed in seeds:
        baseline = load_json(ref.grade.OUT / f"{m}_F_{seed}.json")
        for arm in b.ARMS:
            root, cfg = check.r.station(m, arm, seed)
            out = root / "complete.json"
            record = load_json(out)
            assert record["config"] == cfg
            f = check.OUT / (root.name + ".json")
            proof = load_json(f)
            manifest[root.name] = sha256_file(f)
            assert sha256_file(out) == proof["source"] and proof["reader"] == m
            assert proof["arm"] == arm and proof["seed"] == seed
            assert proof["plan"] == b.PLAN and proof["program"] == sha256_file(
                check.__file__
            )
            assert record["training"]["initial"] == proof["start"] == baseline["start"]
            assert record["training"]["final"] == proof["end"]
            assert record["training"]["contract"] == cfg["contract"]
            par, oldcfg = ref.grade.r.station(m, arm[-1], seed)
            before = load_json(par / "complete.json")
            assert (
                before["config"] == oldcfg
                and oldcfg["contract"] == cfg["contract"]["parent"]
            )
            for k in (
                "model",
                "evaluation",
                "batch",
                "budget",
                "limit",
                "cap",
                "seed",
                "checkpoint",
                "probe",
            ):
                assert cfg[k] == oldcfg[k]
            assert sha256_file(root / "scores.npz") == proof["measured"]
            assert (
                sha256_file(root / (record["job"] + ".json.gz"))
                == record["file"]
                == proof["response_digest"]
            )
            with np.load(root / "scores.npz", allow_pickle=False) as score:
                assert proof["digest"] == digest(dict(score))
                for t, (base, flags) in data.items():
                    tab = proof["panels"][t]
                    assert tab["ids"] == baseline["panels"][t]["ids"]
                    assert np.array_equal(flags, score[t + "_f"])
                    y = score[t]
                    assert (
                        y.shape == base.shape[2:] and y.sum(0).tolist() == tab["totals"]
                    )
                    extra[t].append(y)
    for t, (x, flags) in data.items():
        allx = np.stack(extra[t]).reshape(len(seeds), 2, *x.shape[2:])
        table = np.concatenate([x, allx], 1)
        data[t] = ({k: table[..., check.a.NAMES.index(k)] for k in calc.READOUT}, flags)
    return data, pointer, manifest


def tests(y):
    def joint(k):
        return y[k]["joint"]

    def avg(k):
        return y[k]["mean"]

    pair = ("draft", "draft_error")
    main = (
        all(joint(k + "_H")[0] > 0 for k in pair)
        and min(y["draft_H"]["fits"]) > 0
        and min(avg("draft_early"), avg("draft_late")) > 0
    )
    v = [avg(k + "_H") for k in pair]
    return dict(
        advance=min(v) > 0 and max(v) > 3,
        shift=main,
        half=main and all(joint(k + "_half")[0] > 0 for k in pair),
        negative=main and all(joint(k + "_label")[1] < 0 for k in pair),
        box_small=all(max(map(abs, joint(k + "_H"))) < 5 for k in ("yes", "bad")),
    )


def score(m, stage, checkout):
    dataset, parent, records = load(m, stage)
    panels = {}
    for j, t in enumerate(("gsm", "svamp", "tab")):
        features, flags = dataset[t]
        f = flags[:, 3]
        metrics, utility = calc.values(features, f, flags[:, 0])
        seed = 712903 + 10 * j
        main = ref.boot.stats(metrics, np.ones(int(f.sum()), bool), seed)
        rates = ref.boot.stats(utility, flags[:, 4], seed + 1)
        z = main["values"]
        passed = tests(z)
        print(
            m,
            t,
            stage,
            passed,
            [
                round(z[k]["mean"], 3)
                for k in ("draft_H", "draft_error_H", "yes_H", "bad_H")
            ],
        )
        panels[t] = dict(questions=main, full=rates, decisions=passed)
    advance = sum(a["decisions"]["advance"] for a in panels.values()) >= 2
    out = dict(
        protocol=b.PLAN,
        reader=m,
        stage=stage,
        program=sha256_file(__file__),
        analysis=sha256_file(calc.__file__),
        bootstrap=sha256_file(ref.boot.__file__),
        grading=sha256_file(check.__file__),
        parent=parent,
        checks=records,
        panels=panels,
        advance=advance,
    )
    path = b.OUT / "results" / f"{m}_{stage}.json"
    if not checkout and not path.exists():
        save_json(path, out)
    assert load_json(path) == out
    print(hx(out), advance)


if __name__ == "__main__":
    calc.example()
    p = ArgumentParser()
    p.add_argument("m", choices=b.d.READERS)
    p.add_argument("stage", choices=("all", "screen"))
    p.add_argument("--check", action="store_true", dest="checkout")
    score(**vars(p.parse_args()))
