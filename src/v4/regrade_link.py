"""Verify the raw keyed association and freeze hardware rerun inputs."""

from argparse import ArgumentParser
from hashlib import sha256
import os
import sys
import numpy as np

from . import ROOT, REPORT, NEW, RUN
from . import regrade_inputs as d, regrade_pin as pin, regrade_score as prod
from .order_bench import record
from tiebench import load_json, sha256_file

sys.path.insert(0, str(ROOT / "demo/matching"))
import keyed

PLAN = ROOT / "prereg/v4_keyed_replay.md"
DIGEST = "4be13a8435506938bb1300457f3fe7764f358e5981473a7e5be2640210f264b2"
PRIVATE = NEW / "independent" / "keyed"
PUBLIC = REPORT / "matching" / "regrade" / "keyed"
STORE = RUN / "reward_keys"


def content(x):
    return {k: sha256(v.tobytes()).hexdigest() for k, v in x.items()}


def receipt():
    assert sha256_file(PLAN) == DIGEST
    return dict(
        decision=DIGEST,
        link=sha256_file(__file__),
        mapping=sha256_file(keyed.__file__),
        implementation=sha256_file(prod.__file__),
        inputs=sha256_file(d.__file__),
        model=sha256_file(pin.MODEL),
    )


def lookup(spec, encoded, which):
    table = keyed.join(spec, encoded)
    path = prod.DEST / ("gpqa_" + which + ".npz")
    meta = load_json(path.with_suffix(".json"))
    with np.load(path, allow_pickle=False) as z:
        y = z["score"]
    assert sha256(y.tobytes()).hexdigest() == meta["values"]
    assert y.shape == (len(table),)
    z = keyed.unroll(spec, {k: y[i] for k, i in table.items()})
    return table, z, meta["values"]


def run(style, check):
    assert style in ("replay", "context")
    pin.inputs()
    spec = keyed.rebuild(NEW / "ppe", pin.LOCAL, style == "context")
    encoded = d.load("gpqa", style)
    table = keyed.join(spec, encoded)
    info = dict(receipt=receipt(), measurement=keyed.info(spec, table))
    bad = encoded["ref"].copy()
    i = next(i for i, v in enumerate(bad.flat) if v != bad.flat[0])
    bad.flat[i] = bad.flat[0]
    try:
        keyed.join(spec, dict(encoded, ref=bad))
    except ValueError as exc:
        assert "Stored indices" in str(exc)
    else:
        raise AssertionError("Did not reject wrong occurrence.")
    info["swapped_index_rejected"] = True
    info["results"] = {}
    for which in ["replay", "precision"] if style == "replay" else ["context"]:
        _, z, key = lookup(spec, encoded, which)
        counts, tests, options = keyed.compare(spec, z)
        changes = [r for r, v in tests.items() if v[2] != v[3]]
        hist = load_json(d.OUTPUT / "transfer" / f"gpqa_{which}.json")
        assert sum(counts[r] for r in changes) == hist["changes"]["preference_changes"]
        assert key == hist["evidence"]["values"]
        v = dict(
            distinct=len(tests),
            changed=len(changes),
            occurrences=sum(counts[r] for r in changes),
            ordered_column=sha256(np.concatenate(options).tobytes()).hexdigest(),
            values=key,
        )
        info["results"][which] = v
        if which == "replay":
            assert len(changes) == 4
            small = keyed.narrow(spec, tests)
            info["archives"] = {}
            private = {"near": small, "full": set(table)}
            for label, selected in private.items():
                data = keyed.freeze(spec, selected)
                path = PRIVATE / (label + ".npz")
                PRIVATE.mkdir(exist_ok=True, parents=True)
                info["archives"][label] = dict(n=len(selected), digests=content(data))
                keyed.check_input(data)
                if not path.exists() and not check:
                    with path.open("xb") as f:
                        np.savez(f, **data)
                    os.chmod(path, 0o600)
                with np.load(path, allow_pickle=False) as f:
                    assert all(np.array_equal(f[k], a) for k, a in data.items())
    print(
        style,
        info["measurement"],
        {k: v["changed"] for k, v in info["results"].items()},
        flush=True,
    )
    if style == "replay":
        print({k: v["n"] for k, v in info["archives"].items()}, flush=True)
    record(PUBLIC / (style + ".json"), info, check)


def read(which):
    doc = load_json(PUBLIC / "replay.json")
    assert doc["receipt"] == receipt()
    with np.load(PRIVATE / (which + ".npz"), allow_pickle=False) as f:
        arrays = dict(f)
    assert content(arrays) == doc["archives"][which]["digests"]
    keyed.check_input(arrays)
    return arrays


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("style", choices=("replay", "context"))
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.style, a.check)
