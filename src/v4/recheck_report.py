"""Compute single-file rejection power without giving the answer keys to the test."""

from argparse import ArgumentParser
import numpy as np

from tiebench import load_json, sha256_file, save_json
from . import REPORT, ROOT
from . import three_report as src
import keyfree
import two_rechecks
import recheck_power as rp

PIN = "acf67bee36698c8a873fcdeccbd67a965e706b7515620e40c3a6ed9836aa8863"


def monitor(name, source, dest, check, omit):
    assert sha256_file(ROOT / "prereg/v4_two_rechecks.md") == PIN
    ids, tab, b, proof = src.current(name, source, dest, omit)
    if source == dest:
        ans = ids
        orig = tab
    else:
        ans, orig, j, back = src.current(name, dest, source, omit)
        assert b == j and np.array_equal(orig["sizes"], tab["sizes"])
        proof["replay"] = back
    roster = load_json(REPORT / dest / "panels" / (name + ".json"))["roster"]
    n, m = ids.shape
    assert (n, m) == ans.shape and roster[b] == "ms24"
    fields = {roster[b]: ans[:, b]}
    if m == 6 and source == dest == "answer_order" and not name.startswith("mmlu_all"):
        other = name[:-3] + "ten"
        extended = load_json(REPORT / dest / "panels" / (other + ".json"))
        assert extended["roster"][: m + 1] == roster + ["q257"]
        x, y, _, ref = src.current(other, source, dest)
        assert np.array_equal(y["sizes"], tab["sizes"]) and np.array_equal(
            x[:, :m], ids
        )
        proof["reference"] = ref
        fields["q257"] = x[:, m]
    split = np.cumsum(tab["sizes"])[:-1]
    levels = [keyfree.frequencies(y) for y in np.split(ids[:, b], split)]
    good = np.split(orig["hit"][:, b], split)
    tests = {}
    for who, labs in fields.items():
        orders = rp.columns(levels, good, np.split(labs, split))
        stats = rp.evaluate(orders, m)
        if check:
            # Verify the numeric intervals with the opposite summation order.
            alt = rp.evaluate(orders, m, reverse=True)
            for key, rec in stats.items():
                for k, (lo, hi) in rec.items():
                    low, high = alt[key][k]
                    assert max(lo, low) <= min(hi, high)
        tests[who] = stats
    folder = source + "-" + dest
    short = name.replace("mmlu_all", "mmlu_rest") if omit else name
    destfile = REPORT / "rechecks" / folder / (short + ".json")
    rec = dict(
        name=name,
        source=source,
        destination=dest,
        omit=omit,
        roster=roster,
        n=len(levels),
        plan=PIN,
        records=proof,
        target=roster[b],
        scale=rp.D,
        power=tests,
        programs=dict(
            report=sha256_file(__file__),
            derive=sha256_file(src.__file__),
            law=sha256_file(rp.direct.__file__),
            compute=sha256_file(rp.__file__),
            statistic=sha256_file(keyfree.__file__),
            test=sha256_file(two_rechecks.__file__),
        ),
    )
    if not destfile.exists() and not check:
        save_json(destfile, rec)
    assert load_json(destfile) == rec
    print(
        "confirmed",
        short,
        {k: round(v["frequency"]["single"][0] / rp.D, 5) for k, v in tests.items()},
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
    for t in a.names:
        monitor(t, a.source, a.dest, a.check, a.omit)
