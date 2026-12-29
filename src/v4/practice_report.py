"""Report simultaneous student comparisons and verify the repeated reference."""

from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from tiebench import hx, sha256_file, load_json, save_json
from . import practice_scores as grade, practice_metrics as pm, practice_data as cohort
from . import checked_report as prior
from .order_inputs import digest


def bundle(m, stage):
    assert (
        stage in ("pilot", "all")
        and pm.NAMES == cohort.ARMS
        and pm.MEASURES == grade.FIELDS
    )
    width = 1 if stage == "pilot" else 3
    old, receipts = prior.collect(m, stage)
    data = defaultdict(list)
    seen = {}
    original = {}
    flags = {}
    docs = {}
    initial = {}
    for s in cohort.src.SEEDS[:width]:
        ordered = set()
        for arm in pm.NAMES:
            x, ref, pointer = grade.load(m, arm, s)
            docs[f"{m}_{arm}_{s}"] = pointer
            assert initial.setdefault(s, ref["initial"]) == ref["initial"]
            if arm.startswith("W"):
                path = prior.g.CHECKS / f"{m}_{arm[1:]}_{s}.json"
                prev = load_json(path)
                assert prev["initial"] == ref["initial"]
                original[f"{arm}_{s}"] = ref["final"] == prev["final"]
            for t in grade.DOMAINS:
                meta = ref["panels"][t]["ids"]
                assert seen.setdefault(t, meta) == meta
                assert np.array_equal(
                    flags.setdefault(t, x[t + "_single_mask"]), x[t + "_single_mask"]
                )
                data[t].append(x[t])
            ordered.add(ref["final"])
        assert len(ordered) == len(pm.NAMES)
    arrays = {
        t: np.stack(rows).reshape(width, len(pm.NAMES), *rows[0].shape)
        for t, rows in data.items()
    }
    repeat = {}
    # The earlier study uses source order. The new scores always put the display
    # with the right calculation first at index zero.
    for t, (a, mask) in old.items():
        hidden = mask[:, 2]
        side = mask[hidden, 0]
        assert np.array_equal(~side, mask[hidden, 1])
        r = a[:, :, hidden]
        r = np.where(side[None, None, :, None, None, None], r, r[:, :, :, :, ::-1])
        r = r[..., [0, 1, 4, 5]]
        both = arrays[t][:, :3, :, : r.shape[3]][..., [0, 1, 2, 6]]
        assert r.shape == both.shape
        repeat[t] = dict(
            n=int(np.prod(r.shape[:-1])),
            match=int((r == both).all(-1).sum()),
            correct=int((r[..., 0] == both[..., 0]).sum()),
            error=int((r[..., 1] == both[..., 1]).sum()),
        )
    arrays["tab_single"] = arrays["tab"][:, :, flags["tab"]]
    return arrays, dict(
        checks=docs,
        base=receipts,
        initial=hx(initial),
        weights_agree=original,
        ids=seen,
        repeat=repeat,
        digest=digest(arrays),
    )


def output(m, stage, verify):
    arrays, proof = bundle(m, stage)
    pm.example()
    panels = pm.report(arrays, 10000)
    report = dict(
        plan=cohort.PLAN,
        teacher=m,
        reader=cohort.bank.other(m),
        stage=stage,
        audit=proof,
        program=sha256_file(__file__),
        calculator=sha256_file(pm.__file__),
        panels=panels,
    )
    path = cohort.OUT / f"{m}_{stage}.json"
    if not verify and not path.exists():
        save_json(path, report)
    assert load_json(path) == report
    print(path.name, hx(report), flush=True)
    for task, a in panels.items():
        print(
            task,
            [
                round(a["values"]["direct_" + key + "_C"]["mean"], 2)
                for key in pm.RECIPES
            ],
        )
    return report


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("m", choices=cohort.src.MODELS)
    cli.add_argument("stage", choices=("pilot", "all"))
    cli.add_argument("--verify", action="store_true")
    output(**vars(cli.parse_args()))
