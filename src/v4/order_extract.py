"""Reduce an identity/grade panel to unordered empirical histograms with no item identifiers."""

from argparse import ArgumentParser
import json
from hashlib import sha256
from tiebench import load_json, save_json, sha256_file
from . import REPORT
from .three_report import current
import order_check as oc


def run(name, source, dest, check):
    ids, tab, t, meta = current(name, source, dest)

    def questions():
        for i, n, f in zip(tab["start"], tab["sizes"], tab["flag"], strict=True):
            sl = slice(i, i + n)
            yield (
                ids[sl, t].tolist(),
                tab["hit"][sl].tolist(),
                bool(f),
                bool(tab["tie"][sl].any()),
            )

    folder = source + "-" + dest
    roster = load_json(REPORT / dest / "panels" / (name + ".json"))["roster"]
    assert roster[t] == "ms24"
    doc = oc.compress(roster, t, questions())
    label = name if source == "answer_order" else name + "_new"
    if source != dest:
        label += "_change" if dest == "answer_retest" else "_back"
    root = REPORT / "order_hist"
    root.mkdir(parents=True, exist_ok=True)
    path = root / (label + ".json")
    expected = {}
    anchors = {}
    for s in oc.SUBSETS:
        p = REPORT / "keyfree" / folder / (name + "_" + s + ".json")
        proof = load_json(p)
        assert proof["inputs"] == meta["source"] and proof["outcomes"] == meta["scores"]
        assert (
            proof["roster"] == roster and proof["tag"] == name and proof["subset"] == s
        )
        ev = proof["answer"]
        z = ev["laws"][str(t)]
        expected[s] = dict(
            n=ev["questions"]["n"],
            means=ev["means"],
            independent=z["independent"],
            coin=[a["all"] for a in z["results"]["frequency"]["tests"]],
        )
        anchors[s] = sha256_file(p)
    doc["expected"] = expected
    data = (json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "ascii"
    )
    if not path.exists() and not check:
        path.write_bytes(data)
    assert data == path.read_bytes()
    verified = {}
    for s in oc.SUBSETS:
        res = oc.check(path, s)
        prev = load_json(REPORT / "keyfree" / folder / (name + "_" + s + ".json"))[
            "answer"
        ]["laws"][str(t)]
        assert prev["test"] == res["passes"]
        verified[s] = res
    receipt = root / "receipts" / path.name
    r = dict(
        archive=sha256(data).hexdigest(),
        inputs=meta,
        source=source,
        dest=dest,
        proofs=anchors,
        answers=verified,
        program=sha256_file(__file__),
        audit=sha256_file(oc.__file__),
        arithmetic=sha256_file(oc.dp.__file__),
    )
    if not receipt.exists() and not check:
        save_json(receipt, r)
    assert load_json(receipt) == r


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("tags", nargs="+")
    a.add_argument("--source", default="answer_order")
    a.add_argument("--dest", default="answer_order")
    a.add_argument("--check", action="store_true")
    args = a.parse_args()
    for tag in args.tags:
        run(tag, args.source, args.dest, args.check)
