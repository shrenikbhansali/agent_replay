"""Compare removing ordered pairs, unordered pairs and questions from version tests."""

import argparse
import numpy as np

from tiebench import load_json, save_json, sha256_file
from . import split_reversal as split, negative_score as sc, report_negative as neg
from . import uf_revision as v
from tiebench import versions

SOURCE = "0da6e577d3e96a42f1fcbcd497ddb7dda3139fcb47e3193d00a561eed49dd2b3"


def masks(roles, clip):
    col = lambda name, default=0: np.array([r.get(name, default) for r in roles])
    status = col("status")
    all_items = np.ones(len(roles), bool)
    direct = status == "same"
    reversed_ = status == "reverse"
    winner = (col("first") == 1) & (col("second") == 0)
    absent = status == "absent"
    flags = dict(
        all=all_items,
        no_ordered=~direct,
        no_pair=~direct & ~reversed_,
        absent=absent,
        unchanged=direct,
        reversed=reversed_,
        winner=winner,
        winner_strict=winner & ~col("training_tie", False),
        other=~(winner | direct | reversed_ | absent),
    )
    assert np.all(
        sum(
            flags[k].astype(int)
            for k in ("absent", "unchanged", "reversed", "winner", "other")
        )
        == 1
    )
    return dict(
        flags,
        **{
            k + "_uncut": f & ~clip
            for k, f in flags.items()
            if k in ("winner", "no_pair", "all", "absent")
        },
    )


def current():
    test = {r[0]: r[1:] for r in v.load_file("current", "test")["exact"]}
    q, x, c = split.current_scores(test)
    roles = v.read()["strict"]
    assert roles["oct24"] == roles["oct27"]
    ix = [j for j, k in enumerate(q) if test[k][0] != test[k][1]]
    return [q[j] for j in ix], x[ix], masks([roles["oct24"][j] for j in ix], c[ix])


def history():
    previous = load_json(v.PATH / "negative_main_3.json")
    panel = sc.bank.read()["original"]
    docs = sc.bank.read(answers=True)
    assert sc.INPUTS == previous["inputs"]
    arms = [(sc.BASE, 0), (sc.PUBLIC, 0)] + [("released", s) for s in sc.h.SEEDS]
    raw = {}
    for arm, seed in arms:
        a, l, c, d = sc.read(arm, seed)
        assert previous["receipts"][f"{arm}_{seed}"] == d
        if not raw:
            clip, length = c, l
        else:
            assert np.array_equal(clip, c) and np.array_equal(length, l)
        raw[arm, seed] = a
    keep = [r for r in panel if r["strict"]]
    scores, cuts = neg.reduce(keep, raw, length, clip)
    table = np.stack([scores[k][:, [0, 2, 3]] for k in arms[1:]], axis=1)
    raw_file = "0_train_prefs.parquet"
    assert sha256_file(v.locate(raw_file)) == v.verify()["files"][raw_file]["sha256"]
    train = versions.index(v.load_file("current", "train")["exact"])
    oct_test = {row[0]: row[1:] for row in v.load_file("oct24", "test")["exact"]}
    keys, roles = [], []
    for r in keep:
        assert len(r["pairs"]) == 1
        p, q = [docs[j] for j in r["pairs"][0]]
        uid = v.key(p["q"])
        u, w = v.key(p["a"]), v.key(q["a"])
        assert (
            p["q"] == q["q"] and u != w and (u, w) == oct_test[uid][:2] and not r["old"]
        )
        role = versions.role((uid, u, w), train)
        assert r["current"] == (role["status"] != "absent")
        assert role["status"] != "multiple"
        if r["current"]:
            z = train[uid][0]
            role["training_tie"] = z[3] == z[4]
        keys.append(uid)
        roles.append(role)
    assert len(keys) == len(set(keys)) == 1856
    return keys, table, masks(roles, cuts)


def summarize(data, sr):
    keys, x, flags = data
    assert len(keys) == len(x) == sr["all"]["n"]
    results = {}
    for k, mask in flags.items():
        r = split.summarize(x[mask], 1138) if mask.any() else dict(n=0)
        if k in ("all", "absent", "all_uncut"):
            check = sr[k]
            assert r["n"] == check["n"]
            for model, z in check["estimates"].items():
                for metric, report in z.items():
                    assert (
                        abs(report["point"] - r["estimates"][model][metric]["point"])
                        < 1e-8
                    )
        results[k] = r
    return results


def coupled(old, new, draws=10000):
    """Resample each element of the union of prompts only once across files."""
    pos = {q: i for i, q in enumerate(sorted(old.keys() | new.keys()))}
    if not old or not new:
        return dict(n=len(pos))
    arr = np.zeros((len(pos), 4))
    for j, source in enumerate((old, new)):
        for q, x in source.items():
            arr[pos[q], 2 * j : 2 * j + 2] = [1, x]

    def calc(z):
        return z[..., 3] / z[..., 2] - z[..., 1] / z[..., 0]

    rng = np.random.default_rng(14703)
    unique, n = np.unique(arr, axis=0, return_counts=True)
    boots = rng.multinomial(len(pos), n / len(pos), size=draws) @ unique
    assert (boots[:, [0, 2]] > 0).all()
    return dict(
        n=len(pos),
        shared=len(old.keys() & new.keys()),
        revised_minus_original=float(calc(arr.sum(0))),
        ci95=np.percentile(calc(boots), [2.5, 97.5]).tolist(),
    )


def swing(a, b):
    def select(data, k, shared=False):
        q, z, mask = data
        m = z[:, 0, 0] - z[:, 1:, 0].mean(1)
        common = set(a[0]) & set(b[0])
        return {
            x: float(y)
            for x, y, ok in zip(q, m, mask[k], strict=True)
            if ok and (not shared or x in common)
        }

    result = {
        k: coupled(select(a, k), select(b, k))
        for k in (
            "all",
            "no_ordered",
            "no_pair",
            "absent",
            "winner",
            "no_pair_uncut",
            "all_uncut",
        )
    }
    result["shared_only"] = coupled(select(a, "all", True), select(b, "all", True))
    return result


def run(both):
    source = v.PATH / "split_reversal.json"
    assert sha256_file(source) == SOURCE
    groups = load_json(source)["groups"]

    def existing(t):
        return {
            k: groups[j][t]
            for k, j in (
                ("all", "all"),
                ("absent", "clean"),
                ("all_uncut", "unclipped"),
            )
        }

    r = dict(source=SOURCE, analysis=sha256_file(__file__), draws=split.BOOT)
    new = current()
    r["current"] = summarize(new, existing("current"))
    if both:
        old = history()
        r["oct24"] = summarize(old, existing("oct24"))
        r["swing"] = swing(old, new)
        archive = load_json(v.PATH / "split_current.json")
        assert r["current"] == archive["current"]
        assert r["swing"]["shared_only"]["n"] == 201
        print(r["swing"])
    for tag in ["oct24", "current"] if both else ["current"]:
        for k, z in r[tag].items():
            if z["n"]:
                gap = z["estimates"]["public_minus_released"]["win"]
                print(tag, k, z["n"], round(gap["point"], 2), np.round(gap["ci95"], 2))
    out = v.PATH / ("split_joined.json" if both else "split_current.json")
    if out.is_file():
        assert load_json(out) == r
    else:
        print(save_json(out, r))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--both", action="store_true")
    run(**vars(p.parse_args()))
