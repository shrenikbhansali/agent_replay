"""Mechanically selecting against one member versus moving two outsiders."""

import argparse
from itertools import combinations

import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import feedback_audit as audit, ROOT

law = audit.law
ref = audit.ref
OUT = audit.DEST / "outsiders"
PLAN = "21e45aa60287b375bd2b4819173b9787d7ea3d3bb2915209b7a3f22790280ef2"


def describe(numbers):
    values = np.array(numbers)
    assert values.ndim == 1 and np.isfinite(values).all()
    return {
        k: float(v)
        for k, v in zip(
            ["minimum", "median", "maximum", "mean"],
            [values.min(), np.median(values), values.max(), values.mean()],
            strict=True,
        )
    }


def summarize(names, release, expected, groups):
    """Scores in points. Table [law, historical model, reported model]."""
    baseline, miss, win = expected
    np.testing.assert_allclose(baseline[0:1] - baseline, 0, atol=2e-10)
    np.testing.assert_allclose(2 * baseline, miss + win, rtol=0, atol=2e-10)
    delta = win - miss
    direct = -np.diag(delta)
    assert (direct >= -1e-9).all()
    combined = direct[:, None] + delta
    assert abs(np.diag(combined)).max() < 1e-9
    output = {}
    for src in groups:
        for tgt in groups:
            ids = groups[tgt]
            if src == tgt and len(ids) < 3:
                continue
            top = sorted(ids, key=lambda i: (-release[i], i))[:2]
            left, right = top
            results, comparisons, check = [], [], []
            for a in groups[src]:
                for b, c in combinations(ids, 2):
                    if a in (b, c):
                        continue
                    change = delta[a, c] - delta[a, b]
                    x, y = miss[a, c] - miss[a, b], win[a, c] - win[a, b]
                    assert abs(y - x - change) < 1e-9
                    assert abs(combined[a, c] - combined[a, b] - change) < 1e-9
                    switched = min(x, y) < -1e-9 and max(x, y) > 1e-9
                    results.append(
                        (change, switched, switched and min(abs(x), abs(y)) > 0.1)
                    )
                    comparisons.append([names[a], names[b], names[c]])
                if a not in top:
                    check.append(
                        dict(
                            source=names[a],
                            miss=float(miss[a, right] - miss[a, left]),
                            win=float(win[a, right] - win[a, left]),
                            change=float(delta[a, right] - delta[a, left]),
                        )
                    )
            data = np.array(results)
            key = src + "_" + tgt
            output[key] = dict(
                n=len(results),
                absolute=describe(abs(data[:, 0])),
                reversals=int(data[:, 1].sum()),
                clear=int(data[:, 2].sum()),
                extreme=comparisons[int(np.argmax(abs(data[:, 0])))],
                first=names[left],
                second=names[right],
                reference_gap=float(release[right] - release[left]),
                top_pair=check,
            )
    own = {}
    for group, ids in groups.items():
        m = np.ix_(ids, ids)
        active = ~np.eye(len(ids), dtype=bool)
        own[group] = dict(
            own=describe(direct[ids]),
            shared=describe(delta[m][active]),
            net=describe(combined[m][active]),
        )
    return dict(
        names=names,
        reference=release.tolist(),
        expected=expected.tolist(),
        own=own,
        comparisons=output,
    )


def table(panel):
    assert sha256_file(ROOT / "prereg/v4_one_bit_boundaries.md") == PLAN
    keys = ["public", "joint"]
    if panel != "previous":
        keys.append(panel)
    files = [audit.DEST / (k + ".json") for k in keys]
    prior = [load_json(f) for f in files]
    ranks, models, _, seal = ref.grids.joint()
    assert seal == load_json(ref.d.VISIBLE / "joint.json")["source"]
    readings = ref.grids.apply(ranks, "primary")
    tables = {}
    agreements = {}
    for t in law.ppe.TASKS:
        assert prior[1]["tables"][t]["names"] == models
        d, _ = law.ppe.load(ref.d.d.PPE, t)
        rows = law.reader.prepare(d)
        sources = [[(p * 4, i) for p, i in law.scalar(d)]]
        raw = [readings[t]]
        if panel != "previous":
            z, names, agreements[t] = audit.fresh(panel, t)
            assert prior[2]["tables"][t]["names"] == names
            raw.append((1 + np.sign(z)) * 0.5)
        support = ref.j.match.support(d["y"], d["original"])["main"]
        for choices, (_, _, _, cells) in zip(support, rows, strict=True):
            assert np.array_equal(choices, np.array(sorted(cells)))
        for graded in raw:
            sources.append([(p, i) for p, i, _ in ref.j.pack(d, graded)])
        all_names = []
        groups = {}
        for k, doc in zip(keys, prior, strict=True):
            labels = doc["tables"][t]["names"]
            groups[k] = list(range(len(all_names), len(all_names) + len(labels)))
            all_names.extend(labels)
        assert len(all_names) == len(set(all_names))
        scores = []
        orig = []
        for z in zip(*sources, strict=True):
            positions = [i for _, i in z]
            assert len(set(positions)) == 1
            p = np.column_stack([a for a, _ in z])
            scores.append(law.row(p, 20)[0])
            orig.append(p[positions[0]])
        expected = np.mean(scores, 0) * 100
        release = np.mean(orig, 0) * 5
        for k, doc in zip(keys, prior, strict=True):
            ids = groups[k]
            old = doc["tables"][t]
            assert old["n"] == len(scores)
            np.testing.assert_allclose(
                expected[:, ids, :][:, :, ids], old["expected"], rtol=0, atol=1e-9
            )
            np.testing.assert_allclose(
                release[ids],
                np.array(old["decisions"]) * 100 / (old["n"] * old["m"]),
                rtol=0,
                atol=1e-9,
            )
        tables[t] = summarize(all_names, release, expected, groups)

    def avg(field):
        return np.mean([x[field] for x in tables.values()], axis=0)

    macro = summarize(all_names, avg("reference"), avg("expected"), groups)
    if panel != "previous":
        b, c = groups[panel]
        y = avg("expected")
        old = y[2] - y[1]
        own = old[b, c] - old[b, b]
        macro["registered"] = dict(
            own=own,
            outsiders={
                all_names[a]: old[a, c] - old[a, b]
                for a in groups["public"] + groups["joint"]
            },
            median=macro["comparisons"]["joint_" + panel]["absolute"]["median"],
        )
        macro["registered"]["smaller"] = bool(macro["registered"]["median"] < abs(own))
    return dict(
        panel=panel,
        tables=tables,
        mean=macro,
        plan=PLAN,
        inputs=[
            sha256_file(f)
            for f in [*files, __file__, law.__file__, ref.j.__file__, audit.__file__]
        ],
        fresh=agreements,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=["previous", "scale", "boundary"])
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    doc = table(a.panel)
    dest = OUT / (a.panel + ".json")
    if a.check or dest.exists():
        assert load_json(dest) == doc
    else:
        save_json(dest, doc)
    print("verified", a.panel, sha256_file(dest))
