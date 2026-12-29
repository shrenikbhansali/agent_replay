"""Audit one solver tokenization discrepancy and why stock writers can be ineligible."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from tiebench import save_json, load_json, sha256_file
from . import logged_bank as bank, path_values as p, math_regex as rx


def edits():
    inputs, original, base = rx.eq.contract(
        "test", "ms24", rx.eq.prep(rx.tok(False, False), "ms24")
    )
    fix, modified, _ = rx.eq.contract(
        "test", "ms24", rx.eq.prep(rx.tok(True, False), "ms24")
    )
    assert (
        inputs == fix
        and base == load_json(rx.eq.OUT / "enrollment.json")["inputs"]["ms24_test"]
    )
    diff = {i for i, a, b in zip(inputs, original, modified, strict=True) if a != b}
    proof = load_json(rx.OUT)
    assert (
        sha256_file(rx.__file__) == proof["source"]
        and len(diff) == proof["solver"]["changed"] == 1
    )
    assert not (proof["writer"]["changed"] or proof["judge"]["changed"])
    data = Counter()
    for t, i, q, truth, (_, x), (_, y) in p.g.roster("ms24", "test"):
        data[t] += 1
        data[t + "_conflicts"] += p.conflict(q, truth, x, y)
        if i in diff:
            data[t + "_tokenized_differently"] += 1
            data[t + "_within_conflicts"] += p.conflict(q, truth, x, y)
    return dict(data)


def writers(m, a, s):
    rows, coin, items, ref = bank.writer.read(m, a, s)
    cert = load_json(bank.paths(m, a, s)[1])
    assert cert["origin"] == ref and cert["pin"] == bank.pin()
    c = Counter()
    for (i, q, u, v, valid, answer, group), reply in zip(rows, items, strict=True):
        values = bank.ct.d.path_check.parse(reply)[0]
        ok = bank.ct.exact(reply, valid, answer) is not None
        assert i == reply["id"]
        if ok:
            assert values and values[-1] == Fraction(answer)
        c["n"] += 1
        c["terminated"] += int(reply["ended"])
        c["numeric"] += int(bool(values))
        c["correct_final"] += int(bool(values) and values[-1] == Fraction(answer))
        c["verified"] += ok
        c["alpha"] += int(any(letter.isalpha() for letter in reply["raw"]))
    assert c["verified"] == cert["retained"]
    return dict(verification=sha256_file(bank.paths(m, a, s)[1]), **c)


def run(k, verify):
    rec = dict(program=sha256_file(__file__))
    if k == "solver":
        rec.update(inputs=sha256_file(rx.OUT), solver=edits())
    else:
        m, a, s = k.split("_")
        rec.update(teacher=writers(m, a, int(s)))
    path = bank.d.OUT / "format" / (k + ".json")
    if not verify and not path.exists():
        save_json(path, rec)
    assert load_json(path) == rec
    print(k, rec)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("k")
    cli.add_argument("--verify", action="store_true")
    run(**vars(cli.parse_args()))
