"""Unlabeled three-response laws, with a separately derived dynamic certificate for earlier laws."""

from argparse import ArgumentParser
import numpy as np
from tiebench import hx, sha256_file, load_json, save_json
from . import ROOT, REPORT, NEW
from . import keyfree_report
import binary_law
import binary_report
import direct_orders as direct
import three_draws
import keyfree

PIN = "78f8daaf328b31f6d8cdf98b0a0326a85b129ec258a14baffee6d0416aae9ea8"


def current(tag, source, destination, omit=False):
    assert sha256_file(ROOT / "prereg/v4_three_draws.md") == PIN
    original, ref, raw = keyfree_report.files(source, tag)
    path = REPORT / source / "identities" / (tag + ".json")
    info = load_json(path)
    assert (
        info["verified"]
        and info["panel"] == sha256_file(ref)
        and info["protocol"] == keyfree_report.PIN
    )
    file = NEW / source / "identities" / (tag + ".npy")
    assert info["stored"] == sha256_file(file) and info["roster"] == original["roster"]
    ids = np.load(file, allow_pickle=False)
    target = original["roster"].index("ms24")
    y, ev, arr = keyfree_report.files(destination, tag)
    assert y["roster"] == original["roster"] and y["lengths"] == original["lengths"]
    z = binary_report.read(arr, len(y["roster"]))
    assert z["hit"].shape == ids.shape
    with np.load(raw, allow_pickle=False) as f:
        assert np.array_equal(f["sizes"], z["sizes"])
    proof = dict(source=sha256_file(path), scores=sha256_file(ev))
    if omit:
        assert tag.startswith("mmlu_all_")
        fn = REPORT / "pilot/partition.json"
        old = load_json(fn)["partitions"]["mmlu"]
        proof["small"] = sha256_file(fn)
        assert old["n"] == 1425 and hx(old["indices"]) == old["ids"]
        keep = np.ones(len(z["sizes"]), bool)
        keep[old["indices"]] = False
        assert keep.sum() == 12617 and len(keep) == 14042
        order = np.repeat(keep, z["sizes"])
        ids = ids[order]
        z = {k: v[keep if len(v) == len(keep) else order] for k, v in z.items()}
        z["start"] = np.cumsum(z["sizes"]) - z["sizes"]
    return ids, z, target, proof


def run(tag, source, destination, kind, omit, check):
    ids, z, target, inputs = current(tag, source, destination, omit)
    out = REPORT / "three_draws" / kind / (source + "-" + destination)
    short = tag.replace("mmlu_all", "mmlu_rest") if omit else tag

    def record(subset, data):
        f = out / f"{short}_{subset}.json"
        obj = dict(
            tag=tag,
            source=source,
            destination=destination,
            omit_small=omit,
            kind=kind,
            inputs=inputs,
            plan=PIN,
            implementation=sha256_file(__file__),
            technique={
                m.__name__: sha256_file(m.__file__)
                for m in [
                    binary_law,
                    binary_report,
                    direct,
                    three_draws,
                    keyfree,
                    keyfree_report,
                ]
            },
            subset=subset,
            results=data,
        )
        if not check and not f.exists():
            save_json(f, obj)
        assert load_json(f) == obj
        print("verified", f.name, flush=True)

    if kind == "verify":
        assert not omit
        fn = REPORT / "keyfree" / (source + "-" + destination) / f"{tag}_all.json"
        inputs["frequency"] = sha256_file(fn)
        grade = None
        if source == destination == "answer_order":
            original = REPORT / source / "reports" / f"{tag}_all_whole.json"
            grade = load_json(original)
            inputs["grade"] = sha256_file(original)
        record("all", direct.verify(z, ids, grade, load_json(fn)))
        return
    for s in ("all", "unflagged", "clean"):
        if kind == "three":
            data = three_draws.calculate(
                ids, z, s, target, s == "all" and ids.shape[1] == 6
            )
        else:
            assert kind == "rest" and omit
            stat, stamps = keyfree.design(ids, z["sizes"])
            data = keyfree.analyze(z, stat, s, target, full=s == "all")
            data["pins"] = stamps
        record(s, data)


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("tag")
    a.add_argument("kind", choices=["three", "verify", "rest"])
    a.add_argument("--source", default="answer_order")
    a.add_argument("--destination", default="answer_order")
    a.add_argument("--check", action="store_true")
    a.add_argument("--omit", action="store_true")
    run(**vars(a.parse_args()))
