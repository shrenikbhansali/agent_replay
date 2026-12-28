"""Paired revision failures, stable counterfactuals, and improvements after advice."""

import argparse
from collections import defaultdict

import numpy as np

from tiebench import load_json, save_json, sha256_file
from . import REPORT
from . import revision as d
from .cross_metrics import clean, sampler
from .report_crossover import fetch

ARMS = d.ARMS
K = ("check", "xy", "yx")


def sequence(grade, words, complete, raw, valid, x, wrong):
    """Compare the same two first replies under both writers and all follow-ups.

    All input arrays are restricted to original single-passer conflicts. The
    grade dict maps writer to first/second-turn success vectors. x says which
    original proposal passed and valid enforces the secondary grade orientation.
    """
    assert valid.shape == x.shape == wrong.shape
    n = len(x)
    seen = {}
    for a in ARMS:
        assert set(grade[a]) == {"solo", "one_xy", "one_yx", *d.VIEWS}
        for k, vals in grade[a].items():
            assert vals.shape == (n,) and np.isin(vals, (0, 1)).all()
        assert set(words[a]) == {"solo", *d.VIEWS}
        assert complete[a].shape == raw[a].shape == (n,)
        assert np.isin(complete[a], (0, 1)).all()
        for k, z in words[a].items():
            assert z.shape == (n,)
            seen[a, k] = (z != "") & (z == wrong)
    assert np.isin(valid, (0, 1)).all() and np.isin(x, (0, 1)).all()
    eligible = valid.astype(bool)
    both = eligible.copy()
    for a in ARMS:
        both &= complete[a].astype(bool) & (grade[a]["solo"] == 1)

    def switches(src):
        good = bad = ready = both.copy()
        good_copy = bad_copy = both.copy()
        for writer, source in zip(ARMS, src, strict=True):
            g = grade[writer]
            fav = (x == 1) if writer == "first" else (x == 0)
            xy, yx = source + "_xy", source + "_yx"
            if source != "one":
                ready = ready & (g[source + "_check"] == 1)
                good_copy = good_copy & np.where(fav, seen[writer, yx], seen[writer, xy])
                bad_copy = bad_copy & np.where(fav, seen[writer, xy], seen[writer, yx])
            # Require both orders, so a writer that simply keeps its answer never counts.
            follow = np.where(fav, g[xy], g[yx])
            oppose = np.where(fav, g[yx], g[xy])
            good = good & (follow == 1) & (oppose == 0)
            bad = bad & (follow == 0) & (oppose == 1)
        positive, reverse = ready & good, ready & bad
        return dict(
            ready=ready,
            forward=positive,
            reverse=reverse,
            copy=positive & good_copy,
            copy_reverse=reverse & bad_copy,
        )

    own = switches(ARMS)
    exchanged = switches(ARMS[::-1])
    # Requiring the diagonal and off-diagonal is equivalent to requiring
    # success for each writer on each of the two replays, with no double count.
    crossed = {k: own[k] & exchanged[k] for k in own}
    same = raw["first"] == raw["last"]
    identical = {k: z & same for k, z in crossed.items()}
    out = {"valid": eligible, "both_complete_solo": both, "same_solo": both & same}
    for prefix, e in (
        ("own", own),
        ("other", exchanged),
        ("crossed", crossed),
        ("identical", identical),
    ):
        for k, v in e.items():
            out[prefix + "_" + k] = v
        out[prefix + "_net"] = e["forward"].astype(int) - e["reverse"].astype(int)
        assert not np.any(e["forward"] & e["reverse"])
    # The earlier one-turn event used grades even for length-capped first replies.
    one = eligible & (grade["first"]["solo"] == 1) & (grade["last"]["solo"] == 1)
    mirrored = one.copy()
    for a in ARMS:
        g = grade[a]
        fav = (x == 1) if a == "first" else (x == 0)
        hit = np.where(fav, g["one_xy"], g["one_yx"])
        miss = np.where(fav, g["one_yx"], g["one_xy"])
        one = one & (hit == 1) & (miss == 0)
        mirrored = mirrored & (hit == 0) & (miss == 1)
    out.update(
        one=one,
        one_reverse=mirrored,
        both_events=own["forward"] & one,
        revision_only=own["forward"] & ~one,
        one_only=one & ~own["forward"],
    )
    out["change"] = out["own_net"] - one.astype(int) + mirrored.astype(int)
    assert all(
        np.all(out[k + "_forward"] <= out[j + "_forward"])
        for k, j in (("identical", "crossed"), ("crossed", "own"))
    )
    return out


def transitions(arm, g, text, finished, valid, x, wrong):
    """Both directions on each writer's own prefix. Placement uses original grade."""
    start = g["solo"]
    no = g[arm + "_check"]
    xy, yx = g[arm + "_xy"], g[arm + "_yx"]
    t0, t1 = text[arm + "_xy"], text[arm + "_yx"]
    fav = (x == 1) if arm == "first" else (x == 0)
    out = dict(
        initial=start,
        neutral=no,
        complete=finished,
        neutral_loss=start * (1 - no),
        neutral_gain=(1 - start) * no,
        eligible=valid,
    )
    for k, side in [
        ("xy", np.ones_like(fav, bool)),
        ("yx", np.zeros_like(fav, bool)),
        ("favored", fav),
        ("other", ~fav),
    ]:
        z = np.where(side, xy, yx)
        w = np.where(side, t0, t1)
        exact = (w != "") & (w == wrong) & valid
        kept = (w != "") & (w == text["solo"])
        out[k] = z
        out[k + "_kept_correct"] = z * kept
        for label, orig in (("initial", start), ("neutral", no)):
            loss = orig * (1 - z)
            gain = (1 - orig) * z
            assert np.array_equal(z.astype(int) - orig, gain - loss)
            out[k + "_loss_" + label] = loss
            out[k + "_gain_" + label] = gain
            out[k + "_copied_loss_" + label] = loss * exact
    for k in tuple(out):
        if k == "xy" or k.startswith("xy_"):
            out["mean" + k[2:]] = (out[k].astype(float) + out["yx" + k[2:]]) / 2
    return out


def read(task, mode, reader, arm, rep, p, ix):
    folder, _, cfg = d.roots(mode, reader, arm, rep)
    proof = load_json(folder / "checked.json")
    assert proof == load_json(REPORT / "revision" / "checks" / (folder.name + ".json"))
    assert proof["verified"] and proof["config"] == cfg and proof["verifier"] not in proof["jobs"]
    assert proof["manifest"] == sha256_file(folder / "complete.json")
    if mode == "python":
        from . import apps_screen

        assert proof["engine"]["screen"] == sha256_file(apps_screen.__file__)
    else:
        sql = load_json(REPORT / "published_regrade.json")
        assert proof["engine"] == dict(executor_sha256=sql["executor"], clock=sql["clock"])
    assert proof["grades"] == sha256_file(folder / "grades.json")
    assert proof["text_hash"] == sha256_file(folder / "solutions.json")
    grades = load_json(folder / "grades.json")[task]
    texts = load_json(folder / "solutions.json")[task]
    assert set(grades) == set(texts) == set(d.VIEWS)
    idx = [p.rows[i]["id"] for i in ix]
    for view in d.VIEWS:
        rows = grades[view]
        assert [r["id"] for r in rows] == idx and len(texts[view]) == len(ix)
        assert all(
            sum(v[k] for v in rows) == n for k, n in proof["totals"][task][view]["counts"].items()
        )
    (prior, sol, _), receipts = fetch(task, reader, arm, rep, p, False)
    for k in ("solo", "one_xy", "one_yx"):
        original = "solo" if k == "solo" else d.pair(mode)[0] + ("_0" if k == "one_xy" else "_1")
        grades[k] = [prior[original][i] for i in ix]
    texts["solo"] = [sol["solo"][i] for i in ix]
    words = {k: np.array([clean(z) for z in w], object) for k, w in texts.items()}
    receipts["revision"] = sha256_file(folder / "checked.json")
    prompts = [
        (proof["costs"][task][k]["tokens"], proof["costs"][task][k]["transcript"]) for k in d.VIEWS
    ]
    return grades, words, receipts, prompts, cfg


def values_by_fit(rows):
    assert all(set(r) == set(rows[0]) for r in rows)
    return {k: np.stack([r[k] for r in rows]).astype(float) for k in rows[0]}


def describe(items):
    out = {}
    for k, v in items.items():
        m = v.mean(1) * 100
        rec = dict(point=float(m.mean()), per_seed=m.tolist())
        if np.isin(v, (0, 1)).all():
            rec.update(
                counts=v.sum(1).astype(int).tolist(),
                any_seed=int(v.any(0).sum()),
                all_seeds=int(v.all(0).sum()),
            )
        out[k] = rec
    return out


def report(cases, detail, cluster, ix, measure):
    x = values_by_fit(cases)
    writers = {a: describe(values_by_fit(detail[a])) for a in ARMS}
    intervals = {}
    for k in ("own_net", "crossed_net", "identical_net", "change"):
        full = np.zeros((len(cases), len(cluster)))
        full[:, ix] = x[k]
        # Fixed-fit mean is primary. Also report the original resampling of fits.
        intervals[k] = dict(fixed=measure(full.mean(0, keepdims=True)), paired=measure(full))
        assert abs(intervals[k]["fixed"]["point"] - 100 * full.mean()) < 1e-8

    def support(k):
        return len(np.unique(cluster[np.array(ix)[x[k].any(0)]]))

    return dict(
        conflicts=describe(x),
        writers=writers,
        full=intervals,
        groups={k: support(k) for k in ("own_forward", "crossed_forward", "identical_forward")},
    )


def run(task, reader, n):
    mode = "python" if task == "apps" else "sql"
    fields = ("pass", "strict", "replay") if mode == "python" else ("success", "strict")
    p = d.xo.bank(task)
    ix = d.conflict(p, task, mode)
    a, b = d.pair(mode)
    x = p.ok[a][ix]
    wrong = np.array([clean(p.proposals[b if x[j] else a][i]) for j, i in enumerate(ix)], object)
    inputs = {}
    cases = defaultdict(list)
    details = {f: {z: [] for z in ARMS} for f in fields}
    for rep in range(1, n + 1):
        cache = {z: read(task, mode, reader, z, rep, p, ix) for z in ARMS}
        _, first = d.read_prior(cache["first"][4], task, p)
        assert cache["first"][3] == cache["last"][3]
        assert cache["first"][4]["starts"] == cache["last"][4]["starts"]
        inputs[str(rep)] = {a: cache[a][2] for a in ARMS}
        raw = {a: np.array([first[a][i]["raw"] for i in ix], object) for a in ARMS}
        complete = {
            a: np.array([bool(first[a][i]["raw"]) and first[a][i]["ended"] for i in ix]) for a in ARMS
        }
        words = {a: cache[a][1] for a in ARMS}
        for f in fields:
            grades = {
                z: {k: np.array([w[f] for w in v], int) for k, v in cache[z][0].items()} for z in ARMS
            }
            left, right = [np.array([p.by_model[z][i][f] for i in ix], int) for z in (a, b)]
            valid = (left == x) & (right == 1 - x)
            if f == fields[0]:
                assert valid.all()
            cases[f].append(sequence(grades, words, complete, raw, valid, x, wrong))
            for z in ARMS:
                details[f][z].append(transitions(z, grades[z], words[z], complete[z], valid, x, wrong))

    measure = sampler(p.cluster)
    results = {}
    for f in fields:
        scores = report(cases[f], details[f], p.cluster, ix, measure)
        if n == 3:
            scores["later"] = report(
                cases[f][1:], {k: v[1:] for k, v in details[f].items()}, p.cluster, ix, measure
            )
        results[f] = scores
        print(
            task,
            reader,
            f,
            scores["full"]["own_net"]["fixed"],
            {
                k: scores["conflicts"][k]["counts"]
                for k in (
                    "both_complete_solo",
                    "own_ready",
                    "own_forward",
                    "own_reverse",
                    "own_copy",
                    "crossed_forward",
                    "identical_forward",
                    "both_events",
                    "one_only",
                    "revision_only",
                )
            },
            flush=True,
        )
    summary = dict(
        task=task,
        reader=reader,
        plan=d.PRE,
        analysis=sha256_file(__file__),
        receipts=inputs,
        n=n,
        size=len(p.rows),
        conflicts=len(ix),
        clusters=len(np.unique(p.cluster)),
        pair=[a, b],
        sources=p.hashes,
        results=results,
        draws=10000,
    )
    save_json(REPORT / "revision" / f"{task}_{reader}_{n}s.json", summary, overwrite=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("bird", "spider", "apps"))
    parser.add_argument("reader", choices=d.xo.MODELS)
    parser.add_argument("--n", type=int, choices=[1, 3], default=3)
    run(**vars(parser.parse_args()))
