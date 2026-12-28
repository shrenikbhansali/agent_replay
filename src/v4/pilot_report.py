"""Disjoint pilot, fixed audited outcomes. Retain each failure and each reference-band size."""

from argparse import ArgumentParser
import sys
from tiebench import sha256_file, load_json, hx
from . import ROOT, REPORT, NEW, order_bench as o, pilot_ids as ids

sys.path.insert(0, str(ROOT / "demo/matching"))
import binary_report
import pilot

TASKS = ("arc", "openbook", "mmlu", "csqa")
MODS = ("answer_order", "answer_retest")
METHODS = ("pilot", "binary_report", "binary_law", "binary_cases", "score_columns")
OUT = REPORT / "pilot"


def path(domain, tag, support, ref):
    return (
        OUT / domain / (tag + "_" + support + ("_reference" if ref else "") + ".json")
    )


def inspect(domain, tag, support, check, ref):
    ids.check()
    key, size = tag.rsplit("_", 1)
    assert size in ("six", "ten") and (key in TASKS or key == "mmlu_all")
    part = load_json(ids.IDS)
    assert part["implementation"] == sha256_file(ids.__file__)
    assert part["inventory"] == sha256_file(o.INVENTORY)
    split = part["partitions"][key]
    indices = split.get("indices", list(range(split["n"])))
    assert hx(indices) == split["ids"]
    source_tag = key + "_ten" if ref else tag
    source = REPORT / domain / "panels" / (source_tag + ".json")
    data = NEW / domain / "panels" / (source_tag + ".npz")
    meta = load_json(source)
    assert meta["archive"] == sha256_file(data)
    assert meta["lengths"]["digest"] == split["original"]
    m = 6 if size == "six" else 10
    size0 = len(meta["roster"])
    assert meta["roster"] == list(o.MODELS[:size0]) and m <= size0
    if ref:
        assert size0 == 10
    tb = binary_report.read(data, size0)
    y, _, _ = binary_report.select(tb, "all", support)
    task = "mmlu" if key == "mmlu_all" else key
    info = pilot.run(task, indices, y, m, ref)
    assert info["split"] == split["mask"]
    if m == 6 and ref:
        earlier = load_json(path(domain, tag, support, False))
        assert earlier["data"]["pilot"] == info["pilot"]
        assert earlier["data"]["test"] == {
            k: v for k, v in info["test"].items() if k != "reference"
        }
    proofs = {k: sha256_file(ROOT / "demo/matching" / (k + ".py")) for k in METHODS}
    rec = dict(
        name=tag,
        support=support,
        roster=meta["roster"][:m],
        data=info,
        source=sha256_file(source),
        partition=sha256_file(ids.IDS),
        methods=proofs,
        implementation=sha256_file(__file__),
    )
    o.record(path(domain, tag, support, ref), rec, check)
    head = info["pilot"]["decisions"][0]
    print(
        "verified",
        domain,
        tag,
        support,
        "pred",
        head["predict"],
        "actual",
        info["test"]["outcome"][0]["win"]["majority"],
        flush=True,
    )


def combine(domain, size, support, check):
    ref = size == "ten"
    sources = {}
    tabs = {}
    for task in TASKS:
        f = path(domain, task + "_" + size, support, ref)
        doc = load_json(f)
        assert doc["implementation"] == sha256_file(__file__)
        assert doc["methods"]["pilot"] == sha256_file(pilot.__file__)
        sources[task] = sha256_file(f)
        tabs[task] = doc["data"]
    results = dict(
        pooled=pilot.counts(tabs),
        tasks={k: pilot.counts({k: v}) for k, v in tabs.items()},
        sources=sources,
        roster=doc["roster"],
        implementation=sha256_file(__file__),
    )
    o.record(
        OUT / domain / ("overview_" + size + "_" + support + ".json"), results, check
    )
    print("overview", size, support, results["pooled"])


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("domain", choices=MODS)
    p.add_argument("tag")
    p.add_argument("--reference", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--support", choices=("whole", "fixed"))
    a = p.parse_args()
    for support in [a.support] if a.support else ["whole", "fixed"]:
        if a.tag in ("six", "ten"):
            combine(a.domain, a.tag, support, a.check)
        else:
            inspect(a.domain, a.tag, support, a.check, a.reference)
