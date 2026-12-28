"""Check all block sizes against the two endpoints from separately recorded runs."""

from argparse import ArgumentParser
from hashlib import sha256
from tiebench import load_json, save_json, sha256_file, hx
from . import REPORT, three_report as tr
import block_draws as b


def indices(name, n, omit):
    task = name.rsplit("_", 1)[0]
    a = list(range(n))
    if task.startswith("mmlu"):
        panel = load_json(REPORT / "pilot/partition.json")["partitions"]["mmlu"]
        old = panel["indices"]
        assert hx(old) == panel["ids"]
        if omit:
            earlier = set(old)
            a = [j for j in range(14042) if j not in earlier]
        elif task == "mmlu":
            a = old
        task = "mmlu"
    if task == "hellaswag":
        a = sorted(
            sorted(
                range(10042),
                key=lambda i: sha256(f"three-draws-v1/hellaswag/{i}".encode()).digest(),
            )[:1500]
        )
    assert len(a) == n
    return task, a


def run(name, source, dest, omit, check):
    ids, tab, target, proof = tr.current(name, source, dest, omit)
    task, labels = indices(name, len(tab["sizes"]), omit)
    data = b.results(task, labels, target, tab["hit"], ids, tab["sizes"])
    folder = source + "-" + dest
    short = name.replace("mmlu_all", "mmlu_rest") if omit else name
    key = short + "_all.json"
    if omit:
        f = REPORT / "three_draws/rest" / folder / key
    else:
        f = REPORT / "keyfree" / folder / key
    rec = load_json(f)
    info = rec["results" if omit else "answer"]["laws"][str(target)]
    ts = info["results"]["frequency"]["tests"]
    assert [x["all"] for x in ts] == data["rules"]["frequency"]["full_conditional"]
    assert info["independent"] == data["rules"]["frequency"]["1"]
    tf = REPORT / "three_draws/three" / folder / key
    th = load_json(tf)["results"]["laws"][str(target)]
    assert [x["all"] for x in th["tests"]] == data["rules"]["three"]["full_conditional"]
    out = dict(
        source=proof,
        tag=name,
        design=source,
        scores=dest,
        omit=omit,
        plan=tr.PIN,
        check_frequency=sha256_file(f),
        check_three=sha256_file(tf),
        procedure=sha256_file(__file__),
        engine=sha256_file(b.__file__),
        results=data,
    )
    path = REPORT / "blocks" / folder / (short + ".json")
    if not check and not path.exists():
        save_json(path, out)
    assert load_json(path) == out
    print(
        "checked",
        short,
        [(k, round(v[0][0] * 1e-13, 3)) for k, v in data["rules"]["frequency"].items()],
        flush=True,
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--source", default="answer_order")
    p.add_argument("--dest", default="answer_order")
    p.add_argument("--check", action="store_true")
    p.add_argument("--omit", action="store_true")
    a = p.parse_args()
    for name in a.names:
        run(name, a.source, a.dest, a.omit, a.check)
