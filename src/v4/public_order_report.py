"""Compare the recorded public history with reversed positions within its pass set."""

from argparse import ArgumentParser
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file, model_path
from . import (
    public_order as data,
    public_order_run as run,
    wild_run as original,
    wild_data as w,
    derivation_data as d,
    report_derivations as stats,
)
from .order_inputs import digest


def collect(reader, n):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    test, _, order, expected = original.resolve(
        original.config(reader, "Logged", w.SEEDS[0])[1], tok
    )
    assert len(test) == 640
    out = {}
    passports = {}
    initial = {}
    for arm, io in [("Logged", original), ("Reflect", run)]:
        blocks = []
        for s in w.SEEDS[:n]:
            path, cfg, rec, replies = io.material(reader, arm, s)
            verified = io.receipt(reader, arm, s)
            doc = load_json(verified)
            assert doc["file_sha"] == sha256_file(path / "complete.json")
            assert expected == rec["mapping"] and doc["config"] == cfg
            assert doc["job"] == rec["job"] != doc["verifier"]
            assert rec["output_sha"] == doc["output_sha"]
            assert initial.setdefault(s, doc["initial"]) == doc["initial"]
            blocks.append(stats.scores(test, replies, order))
            passports[path.name] = sha256_file(verified)
        out[arm] = {k: np.stack([q[k] for q in blocks]) for k in blocks[0]}
    return test, out, passports


def estimate(evidence, grade, mask):
    # The old scorer calls its second argument Draw. Here it is the
    # reflected pass order, and the complete logged target is unchanged.
    raw = stats.panel(
        dict(Logged=evidence["Logged"], Draw=evidence["Reflect"]), mask, grade
    )
    raw["statistics"]["Reflect"] = raw["statistics"].pop("Draw")
    contrasts = raw["contrasts"]
    v = contrasts["Logged_Reflect"] = contrasts.pop("Logged_Draw")
    z = evidence["Logged"][grade][:, mask, :] - evidence["Reflect"][grade][:, mask, :]
    diff = 100 * (z[:, :, 0] - z[:, :, 1]).mean(axis=1)
    assert np.allclose(diff, v["gap"]["each"], rtol=0, atol=1e-9)
    return raw


def report(reader, n, check=False):
    test, ev, refs = collect(reader, n)
    rational = np.asarray([d.strict_eval(row) for row in test])
    two = np.asarray([row["k"] == 2 for row in test])
    assert rational.sum() == 341 and two.sum() == 501
    prior = load_json(w.bank.DIR / f"{reader}_log_{n}s.json")
    assert prior["included"] == hx([row["id"] for row in test])
    results = {}
    for name, mask, metric in [
        ("all", np.ones(len(test), bool), "pass"),
        ("rational", rational, "strict"),
        ("two", two, "pass"),
        ("many", ~two, "pass"),
    ]:
        panel = estimate(ev, metric, mask)
        if name in prior["results"]:
            assert (
                panel["statistics"]["Logged"]
                == prior["results"][name]["statistics"]["Logged"]
            )
        results[name] = panel
    packed = dict(rational=rational, two=two)
    for arm, o in ev.items():
        for field, v in o.items():
            x = v.astype(np.uint16 if field == "length" else np.uint8)
            assert np.array_equal(x, v)
            packed[arm + "_" + field] = x
    path = data.RAW / f"{reader}_{n}.npz"
    if not check and not path.exists():
        np.savez_compressed(path, **packed)
    with np.load(path, allow_pickle=False) as b:
        assert digest(b) == digest(packed)
    output = data.DIR / f"{reader}_{n}.json"
    blob = dict(
        reader=reader,
        n=n,
        program=sha256_file(__file__),
        source=refs,
        plan=data.LOCK,
        archive=sha256_file(path),
        digest=digest(packed),
        test=prior["included"],
        inventory=sha256_file(data.DESIGN),
        results=results,
    )
    if not check and not output.exists():
        save_json(output, blob)
    assert load_json(output) == blob
    print(reader, n, results["all"]["contrasts"]["Logged_Reflect"]["gap"])


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("n", type=int, choices=(1, 3))
    p.add_argument("--check", action="store_true")
    report(**vars(p.parse_args()))
