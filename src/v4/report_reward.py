"""Contrasts for two scalar-reward training mixtures and the resulting PPO policies."""

import argparse
from statistics import NormalDist
import numpy as np

from tiebench import load_json, save_json, sha256_file
from . import reward_score as run, reward_models as m, report_tulu as prev
from . import report_lists as ranking, fine_score as fine

MAIN = ("inverted", "picked_min", "picked_neg")
ARMS = {
    "reward13": ("rm13", "uf13"),
    "reward70": ("rm70", "uf70"),
    "policy13": ("ppo13", "ppouf13"),
    "policy70": ("ppo70", "ppouf70"),
}


def values(x, g):
    r = prev.interval(x, g)
    if r["prompts"] > 1:
        z = NormalDist().inv_cdf(1 - 0.05 / 12)
        r["ci6"] = [r["mean"] - z * r["se"], r["mean"] + z * r["se"]]
    return r


def paired(mix, single, g):
    a, b = prev.win(mix), prev.win(single)
    return dict(
        mixed=values(a, g),
        uf=values(b, g),
        difference=values(a - b, g),
        gains=int(sum(a > b)),
        losses=int(sum(a < b)),
        strict_gains=int(sum((mix > 0) & (single < 0))),
        strict_losses=int(sum((mix < 0) & (single > 0))),
        zero=[int(sum(v == 0)) for v in (mix, single)],
        mean_margin=[float(v.mean()) for v in (mix, single)] if len(g) else None,
    )


def evaluate(task, p, queries, lens, primary, others):
    # In picked_neg the first token sequence is the exposed negative.
    # Everywhere else the event is selection of the first stored answer.
    if task == "picked_neg":
        p = p[:, ::-1]
    a, b = p.T
    groups = queries[a]
    assert np.array_equal(groups, queries[b])
    lens = lens[p]
    x, y = [s[a] - s[b] for s in primary]
    variants, _ = prev.stratify(lens)
    usable = (abs(x) > 0.05) & (abs(y) > 0.05)
    variants["resolved_margins"] = usable
    variants["longer_and_resolved"] = variants["long"] & usable
    variants["shorter_and_resolved"] = variants["short"] & usable
    risk = {}
    # A bound that keeps all rows, unlike conditioning on two large margins.
    for up in (False, True):
        worst = np.where(abs(x) <= 0.05, int(up), prev.win(x))
        alt = np.where(abs(y) <= 0.05, int(not up), prev.win(y))
        risk["upper" if up else "lower"] = values(worst - alt, groups)
    other = {}
    for k, both in others.items():
        v, w = [s[a] - s[b] for s in both]
        other[k] = paired(v, w, groups)
    return dict(
        sides="unused over rejected" if task == "picked_neg" else "first stored",
        groups={k: paired(x[j], y[j], groups[j]) for k, j in variants.items() if not k.startswith("q")},
        sensitivity=other,
        bounded=risk,
        first_shorter=values(prev.win(lens[:, 1] - lens[:, 0]), groups),
    )


def lists(a, valid, scores):
    groups, stats = ranking.map_groups(dict(**a, valid=valid, group=a["query"]), "tulu", "fp16")
    labels, features, indexes = zip(*groups, strict=True)
    assert stats["kept_4"] == 317
    forecasts = {
        s: [x[j][None, :] for j in indexes] for s, x in zip(("mixed", "uf"), scores, strict=True)
    }
    out = ranking.u.analyze(features, forecasts, labels, [("mixed", "uf")])
    return dict(enrollment=stats, **out)


def transform(pair, scores, a, precision):
    if pair.startswith("reward"):
        return [x[:, 0] for x in scores], dict(no_eos=[x[:, 1] for x in scores]), None
    ref, _ = fine.load("base", "orientation", precision, a)
    base = sha256_file(fine.folders("base", "orientation", precision) / "complete.json")
    delta = [prev.convert(x - ref, np.diff(a["offset"]) - a["q"]) for x in scores]
    others = {k: [z[k] for z in delta] for k in ("mean", "body", "body_mean")}
    others["raw"] = [x.sum(1) for x in scores]
    return [z["total"] for z in delta], others, base


def report(pair, precision):
    a, panels, _ = m.data.load()
    raw = {}
    info = {}
    for name in ARMS[pair]:
        x, stamp = run.load(name, a, precision, True)
        raw[name] = x
        proof = m.OUT / precision / (name + ".json")
        assert load_json(proof)["receipt"] == stamp
        info[name] = dict(
            proof=sha256_file(proof),
            minimum=float(x[:, 0].min()),
            maximum=float(x[:, 0].max()),
            mean=float(x[:, 0].mean()),
            sd=float(x[:, 0].std()),
        )
    main, alt, base = transform(pair, list(raw.values()), a, precision)
    result = {
        k: evaluate(k, p, a["query"], np.diff(a["offset"]) - a["q"] - 1, main, alt)
        for k, p in panels.items()
    }
    effect = {}
    for k in MAIN:
        r = result[k]["groups"]["all"]
        effect[k] = dict(
            mixed=r["mixed"]["mean"],
            uf=r["uf"]["mean"],
            delta=r["difference"]["mean"],
            ci6=r["difference"]["ci6"],
            positive=r["difference"]["ci6"][0] > 0,
            majority=r["mixed"]["mean"] > 0.5,
        )
        print(k, effect[k], flush=True)
    ranks = lists(a, panels["valid"], main)
    card = dict(
        pair=pair,
        reference=base,
        protocol=m.DIGEST,
        bank=m.BANK,
        files=m.SOURCES,
        sources=info,
        precision=precision,
        contrasts=effect,
        comparisons=result,
        lists=ranks,
        program_sha256=[sha256_file(f.__file__) for f in (run, ranking, ranking.u, prev)]
        + [sha256_file(__file__)],
    )
    dst = m.OUT / precision / (pair + ".json")
    if dst.exists():
        assert load_json(dst) == card
    else:
        save_json(dst, card)
    print("Verified", dst.name, sha256_file(dst), flush=True)


def combined(family):
    records = {}
    for size in ("13", "70"):
        name = family + size
        available = [p for p in (m.OUT / b / (name + ".json") for b in ("fp16", "fp32")) if p.is_file()]
        assert len(available) == 1
        q = available[0]
        card = load_json(q)
        assert card["protocol"] == m.DIGEST and card["bank"] == m.BANK and card["pair"] == name
        records[name] = dict(
            digest=sha256_file(q), changes=card["contrasts"], precision=card["precision"]
        )
    resolved = all(v["positive"] for r in records.values() for v in r["changes"].values())
    item = dict(
        protocol=m.DIGEST, primary=family == "reward", records=records, all_six_positive=resolved
    )
    dst = m.OUT / (family + ".json")
    if dst.exists():
        assert load_json(dst) == item
    else:
        save_json(dst, item)
    print(dst.name, resolved)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pair", choices=(*ARMS, "reward", "policy"))
    cli.add_argument("--precision", default="fp16", choices=("fp16", "fp32"))
    args = cli.parse_args()
    if args.pair in ARMS:
        report(args.pair, args.precision)
    else:
        combined(args.pair)
