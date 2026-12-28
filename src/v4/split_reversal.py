"""Symmetric split audit for two published H4 test releases and fixed policies.

Use verified prior estimates for the historical file. Restrict the current score
table to distinct answer strings and the same inclusion rule as the historical
one. This retrospective comparison makes no assumptions about which particular
training examples the public checkpoint saw.
"""

from collections import Counter
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import NEW, REPORT
from . import uf_revision as v
from . import hidden_preference as h

PINS = {
    "policy": "b990e138848a2c6cc0e532fcd32eadbd123dbc2c6d58ac217f4d0c6ecdae40b5",
    "negative_main_3": "5cb74bee6b219c0eaf00d1b56d5fd08b54df8a5a85262bf0b65dd674d9fb04e0",
}
TAGS = ("oct24", "current")
METRICS = ("win", "raw", "norm")
MODELS = ("public", "released", "public_minus_released")
BOOT = 10000


def records():
    import pyarrow.parquet as pq

    source = v.verify()["files"]
    train, test, ws = {}, {}, {}
    for tag in TAGS:
        for part in ("train", "test"):
            name = v.VERS[tag].format(part) + ".parquet"
            f = v.locate(name)
            assert source[name]["sha256"] == sha256_file(f)
            if part == "train":
                rows = Counter()
                for b in pq.ParquetFile(f).iter_batches(
                    4096, columns=["prompt"], use_threads=False
                ):
                    for q in b[0].to_pylist():
                        k = v.key(q)
                        rows[k] += 1
                        ws[k] = v.key(v.norm(q))
                train[tag] = rows
            else:
                data = v.load_file(tag, part)
                test[tag] = {}
                for row, norm in zip(data["exact"], data["normalized"], strict=True):
                    q, *rest = row
                    assert q not in test[tag]
                    test[tag][q] = tuple(rest)
                    ws[q] = norm[0]
                assert len(test[tag]) == len({ws[k] for k in test[tag]}) == 2000
    return test, train, ws


def design(test, train, ws):
    """Define both files by exact uniqueness, strict scores and unequal strings."""
    members = set().union(*train.values())
    excluded = {ws[k] for k in members}
    panel, counts, included = {}, {}, {}
    for t, other in (TAGS, TAGS[::-1]):
        unique = {q for q in test[t] if q not in train[t]}
        strict = {q for q in unique if test[t][q][2] > test[t][q][3]}
        allq = {q for q in strict if test[t][q][0] != test[t][q][1]}
        cross = allq & train[other].keys()
        clean = allq - members
        norm = {q for q in allq if ws[q] not in excluded}
        assert clean == norm, "the cached absence filters no longer match"
        assert all(train[other][q] == 1 for q in cross)
        panel[t] = dict(all=allq, cross=cross, clean=clean)
        included[t] = strict
        counts[t] = dict(
            rows=len(test[t]),
            distinct_train_overlap=len(test[t].keys() & train[other].keys()),
            own_overlap=len(test[t]) - len(unique),
            strict_unique=len(strict),
            duplicate_answer=len(strict - allq),
            strict_distinct=len(allq),
            cross=len(cross),
            absent_exact=len(clean),
            absent_ws=len(norm),
        )
        own = {ws[k] for k in train[t]}
        counts[t]["own_ws_in_cross"] = sum(ws[q] in own for q in cross)
    a, b = TAGS
    shared = panel[a]["clean"] & panel[b]["clean"]
    assert shared == panel[a]["all"] & panel[b]["all"]
    kinds = Counter()
    for q in shared:
        first, second = test[a][q][:2], test[b][q][:2]
        if first == second:
            kinds["same"] += 1
        elif first == second[::-1]:
            kinds["opposite"] += 1
        elif first[0] == second[0]:
            kinds["same_winner"] += 1
        else:
            kinds["other"] += 1
    return (
        panel,
        included,
        dict(
            files=counts,
            common_raw=len(test[a].keys() & test[b].keys()),
            common_strict=len(shared),
            kind=dict(kinds),
        ),
    )


def current_scores(test):
    rows, pairs, cluster, _, sig = h.load_pairs("strict")
    tokens = np.load(NEW / "hidden/strict_orientation.npz", allow_pickle=False)
    src = load_json(REPORT / "hidden_preference.json")["sources"]["strict"]
    length, clip = tokens["lengths"], tokens["clipped"]
    assert src["raw"] == sig and src["counts"] == hx(length.tolist())
    assert int(clip.sum()) == src["clipped"]
    assert np.array_equal(tokens["group"], cluster)
    qs = [v.key(row["prompt"]) for row in rows]
    assert len(set(qs)) == len(qs)
    for q, row, (a, b) in zip(qs, rows, pairs, strict=True):
        assert test[q] == (v.key(a), v.key(b), row["score_c"], row["score_r"])
    _, histories, _ = h.archive()
    scores = h.load_scores("strict", rows, histories, length)

    def one(key):
        z = h.features(scores[key], scores["zs_base", 0], length)
        return np.column_stack([z[k] for k in ("reward_win", "raw_win", "norm_win")])

    mats = [one(("zd_released", 0))] + [one(("released", s)) for s in h.SEEDS]
    return qs, np.stack(mats, axis=1), clip


def summarize(x, seed):
    """Resample prompts, compressing identical vectors of rank statistics."""
    assert x.shape[1:] == (4, 3) and len(x) > 0
    public = x[:, 0]
    fit = x[:, 1:].mean(1)
    data = np.stack([public, fit, public - fit], axis=1)
    unique, counts = np.unique(data, return_counts=True, axis=0)
    draws = np.random.default_rng(seed).multinomial(len(x), counts / len(x), size=BOOT)
    sims = draws @ unique.reshape(len(counts), -1) / len(x)
    ci = np.percentile(sims, [2.5, 97.5], axis=0).reshape(2, 3, 3)
    est = data.mean(0)
    per_fit = x[:, 1:].mean(0)
    return dict(
        n=len(x),
        fits=per_fit.tolist(),
        estimates={
            m: {
                k: dict(point=float(est[i, j]), ci95=ci[:, i, j].tolist())
                for j, k in enumerate(METRICS)
            }
            for i, m in enumerate(MODELS)
        },
    )


def old_cached(z):
    keep = [z["columns"].index(c) for c in METRICS]
    return dict(
        n=z["n"],
        fits=[[z["seed_means"][f"released_{s}"][j] for j in keep] for s in h.SEEDS],
        estimates={m: {k: z["estimates"][m][k] for k in METRICS} for m in MODELS},
    )


def run():
    prior = {}
    for k, d in PINS.items():
        path = v.PATH / f"{k}.json"
        assert d == sha256_file(path)
        prior[k] = load_json(path)
    test, train, ws = records()
    panel, included, checks = design(test, train, ws)
    old = prior["negative_main_3"]["panels"]["original"]
    revised = prior["policy"]["panels"]["strict"]["counts"]
    assert prior["negative_main_3"]["seeds"] == list(h.SEEDS)
    qs, x, clip = current_scores(test["current"])
    assert set(qs) == included["current"]
    out = {}
    for i, (key, name, new) in enumerate(
        [
            ("all", "strict", "all"),
            ("cross", "strict_modern_train", "seen"),
            ("clean", "strict_modern_unseen", "absent"),
            ("unclipped", "strict_unclipped", "all_unclipped"),
        ]
    ):
        check = old_cached(old[name])
        sub = "all" if key == "unclipped" else key
        if sub == key:
            assert check["n"] == len(panel["oct24"][key])
        ok = ~clip if key == "unclipped" else np.ones(len(clip), bool)
        member = np.array([q in panel["current"][sub] for q in qs])
        oldmask = np.array([q in train["oct24"] for q in qs])
        group = {"all": True, "clean": ~oldmask, "cross": oldmask}[sub]
        raw = summarize(x[ok & group], 301 + i)
        assert raw["n"] == revised[new]["n"] and np.all(~member | group)
        for m in MODELS:
            for k in METRICS:
                a = raw["estimates"][m][k]["point"]
                b = revised[new][m]["reward" if k == "win" else k]["point"]
                assert abs(a - b) < 1e-9
        updated = summarize(x[ok & member], 401 + i)
        margin = lambda r: r["estimates"][MODELS[-1]]["win"]["point"]
        change = margin(updated) - margin(check)
        out[key] = dict(oct24=check, current=updated, change=change)
        print(
            key,
            check["n"],
            updated["n"],
            *[round(t, 3) for t in (margin(check), margin(updated), change)],
        )
    print(checks)
    rec = dict(
        pins=PINS,
        data=v.PIN,
        fit=h.E15,
        columns=list(METRICS),
        seeds=list(h.SEEDS),
        identification="retrospective",
        draws=BOOT,
        check=checks,
        groups=out,
        analysis=sha256_file(__file__),
    )
    target = v.PATH / "split_reversal.json"
    if target.exists():
        assert load_json(target) == rec
    else:
        print(save_json(target, rec))


if __name__ == "__main__":
    run()
