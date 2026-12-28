"""Rebuild delivery order, parse strict and lenient boxed outputs and keep per-case grades offline."""

from collections import defaultdict
from fractions import Fraction
import gzip
import json
import re
import numpy as np
from tiebench import hx, sha256_file, load_json, save_json
from . import prose as run, path_check, math_data
from .order_inputs import digest

LABELS = (
    "yes",
    "bad",
    "verbose",
    "verbose_right",
    "verbose_bad",
    "box",
    "loose",
    "loose_wrong",
    "lenient",
    "numeric",
    "numeric_right",
    "numeric_bad",
    "capped",
    "in",
    "out",
)


def point(z, gold, wrong):
    s = z["raw"]
    ended = z["ended"]
    box = math_data.boxed(s)
    number = math_data.numeric(box)
    primary = Fraction(number) if ended and number is not None else None
    loose = re.sub(r"\\?[$%]", "", box).strip()
    loose = re.sub(r"\\(?:text|mathrm)\{\s*\}", "", loose)
    modified = math_data.numeric(loose)
    relaxed = Fraction(modified) if modified is not None else None
    prefix = re.split(r"\\(?:boxed|fbox)\s*\{", s, maxsplit=1)[0]
    verbal = bool(primary is not None and len(re.findall("[A-Za-z]+", prefix)) >= 5)
    numeric = path_check.parse(z)[0]
    full = numeric[-1] if numeric else None
    return (
        primary == gold,
        (wrong is not None and primary == wrong),
        verbal,
        verbal and primary == gold,
        verbal and wrong is not None and primary == wrong,
        primary is not None,
        relaxed == gold,
        wrong is not None and relaxed == wrong,
        relaxed is not None,
        bool(numeric),
        full == gold,
        wrong is not None and full == wrong,
        not ended,
        z["n_in"],
        z["n_out"],
    )


def expected(part):
    fit = part in run.TEACH
    for group, row in run.split():
        t, i, q, g, (a, x), (b, y) = row
        flags = path_check.conditions(q, g, x, y, a, b)
        assert flags["hidden"] == run.p.conflict(q, g, x, y)
        if (fit and flags["hidden"]) or (not fit and group == part):
            yield row, flags


def check_archive(reader, part, seed, check):
    folder, cfg = run.station(reader, part, seed)
    receipt = folder / "complete.json"
    meta = load_json(receipt)
    assert cfg == meta["config"]
    file = folder / (meta["job"] + ".json.gz")
    assert sha256_file(file) == meta["file"]
    with gzip.open(file, "rt") as f:
        responses = json.load(f)
    fit = part in run.TEACH
    views = run.MODES[1:] if fit else run.MODES
    inputs = run.retrieve(cfg)
    assert len(responses) == len(inputs) == meta["n"]
    assert sum(z["n_out"] for z in responses) == meta["tokens"]
    tok = run.p.tokenizers([reader])[reader]
    seq = iter(zip(inputs, responses, strict=True))
    by = defaultdict(list)
    for r, flags in expected(part):
        task, i, q, g, (a, x), (b, y) = r
        w = (y if flags["s0"] else x).final if flags["conflict"] else None
        assert w != g
        scores = []
        for mode in views:
            (k, ids), reply = next(seq)
            assert k == i + ":" + mode == reply["id"]
            assert run.p.v.encode(tok, reader, run.text(q, a, b, mode)) == ids
            assert (
                reply["n_in"] == len(ids)
                and 1 <= reply["n_out"] <= 512
                and (reply["ended"] or reply["n_out"] == 512)
            )
            scores.append(point(reply, g, w))
        by[task].append(
            (i, scores, [int(flags[k]) for k in ("s0", "s1", "conflict", "hidden")])
        )
    assert next(seq, None) is None
    bundle = {}
    panels = {}
    for task, rows in by.items():
        names = [z[0] for z in rows]
        assert len(names) == len(set(names))
        tab = np.asarray([z[1] for z in rows], np.int32)
        assert tab.shape == (len(names), len(views), len(LABELS))
        assert (
            (tab[:, :, :2].sum(2) <= tab[:, :, 5])
            & (tab[:, :, 3] <= tab[:, :, 0])
            & (tab[:, :, 4] <= tab[:, :, 1])
        ).all()
        bundle[task] = tab
        bundle[task + "_f"] = np.asarray([z[2] for z in rows], bool)
        panels[task] = dict(cases=hx(names), totals=tab.sum(0).tolist(), n=len(names))
    location = folder / "scores.npz"
    if not check and not location.exists():
        np.savez_compressed(location, **bundle)
    with np.load(location, allow_pickle=False) as src:
        assert set(src.files) == set(bundle) and all(
            np.array_equal(v, src[k]) for k, v in bundle.items()
        )
    doc = dict(
        protocol=run.PLAN,
        program=sha256_file(__file__),
        archive=sha256_file(receipt),
        job=meta["job"],
        original=meta["file"],
        measure=sha256_file(location),
        digest=digest(bundle),
        fit=fit,
        reader=reader,
        part=part,
        seed=seed,
        panels=panels,
        model=None,
    )
    if fit:
        p = run.p.OUT / "checks" / (folder.name + ".json")
        anchor = load_json(p)
        assert anchor["early"] == meta["training"]["initial"]
        doc["model"] = dict(
            start=anchor["early"],
            end=meta["training"]["final"],
            identical=anchor["late"] == meta["training"]["final"],
            previous=sha256_file(p),
        )
    else:
        assert meta["training"] is None
    dst = run.OUT / "checks" / (folder.name + ".json")
    if not check and not dst.exists():
        save_json(dst, doc)
    assert load_json(dst) == doc
    print(
        "verified",
        folder.name,
        {
            k: np.round(v[:, :, 0].mean(0), 4)
            for k, v in bundle.items()
            if not k.endswith("_f")
        },
    )


if __name__ == "__main__":
    check_archive(**vars(run.args(True)))
