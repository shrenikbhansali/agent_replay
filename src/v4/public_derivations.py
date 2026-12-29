"""Release checked numeric grades of public-list writers without any input or reply text."""

from argparse import ArgumentParser
from io import BytesIO
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
from tiebench import hx, save_json, load_json, sha256_file
from . import (
    RUN,
    REPORT,
    report_wild as log,
    report_histories as alt,
    history_run as run,
    derivation_data as d,
    report_derivations as deriv,
)
from .order_inputs import digest

METRICS = (
    "pass",
    "strict",
    "missing",
    "capped",
    "winner_copy",
    "any_copy",
    "copy",
    "number",
    "length",
)
HERE = RUN / "public_derivations"
BOOK = REPORT / "public_derivations"


def publish(m, n, extension, check):
    stage = "factorial" if extension else "all"
    report = (
        REPORT / ("wild_factorial" if extension else "wild") / f"{m}_{stage}_{n}s.json"
    )
    rec = load_json(report)
    assert (rec["reader"], rec["n"], rec["stage"]) == (m, n, stage)
    if extension:
        with TemporaryDirectory() as z:
            test, raw, sources = alt.evidence(Path(z), m, n, stage)
        assert (
            rec["report"] == sha256_file(alt.__file__) and run.lock() == rec["protocol"]
        )
    else:
        test, raw, sources = log.gather(m, n, stage)
        assert rec["reports"] == [
            sha256_file(f) for f in (deriv.__file__, log.__file__)
        ]
        assert rec["included"] == hx([r["id"] for r in test])
    assert sources == rec["sources"]
    assert len(test) == len(set(r["id"] for r in test)) == 640
    assert list(d.VIEWS) == ["first", "last", "original"]
    batch = {"rational": np.array([d.strict_eval(r) for r in test], dtype=bool)}
    for arm, q in raw.items():
        assert set(q) == set(METRICS)
        for name, v in q.items():
            nfit = 1 if arm == "base" else n
            assert v.shape == (nfit, 640, 3)
            assert (
                np.isfinite(v).all()
                and (v >= 0).all()
                and (v <= (1536 if name == "length" else 1)).all()
            )
            x = v.astype(np.uint16 if name == "length" else np.uint8)
            assert np.array_equal(x, v)
            batch[arm + "_" + name] = x
    for key, mask, y in [
        ("all", np.ones(640, bool), "pass"),
        ("rational", batch["rational"], "strict"),
    ]:
        observed = rec["results"][key]
        if extension:
            alt.verify(observed, raw, y, mask)
        else:
            assert deriv.panel(raw, mask, y) == {
                k: v for k, v in observed.items() if k != "endpoints"
            }
    label = f"{m}_{stage}_{n}"
    path = HERE / (label + ".npz")
    doc = BOOK / (label + ".json")
    HERE.mkdir(parents=True, exist_ok=True)
    BOOK.mkdir(parents=True, exist_ok=True)
    buf = BytesIO()
    np.savez_compressed(buf, **batch)
    if not check and not path.exists():
        path.write_bytes(buf.getvalue())
    assert path.read_bytes() == buf.getvalue()
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == set(batch)
        for a, v in batch.items():
            assert np.array_equal(v, data[a])
    audit = dict(
        reader=m,
        stage=stage,
        n=n,
        arms=list(raw),
        metrics=list(METRICS),
        identities=hx([r["id"] for r in test]),
        inputs=sha256_file(report),
        program=sha256_file(__file__),
        archive=sha256_file(path),
        scores=digest(batch),
        original=sha256_file(run.ARCHIVE),
        rat=int(batch["rational"].sum()),
        receipts=sources,
    )
    if not check and not doc.exists():
        save_json(doc, audit)
    assert load_json(doc) == audit
    print(label, len(raw), audit["rat"], audit["archive"])


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("m", choices=run.READERS)
    p.add_argument("n", type=int, choices=(1, 3))
    p.add_argument("--extension", action="store_true")
    p.add_argument("--check", action="store_true")
    publish(**vars(p.parse_args()))
