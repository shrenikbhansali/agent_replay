"""How many free switches survive fitted controls on the same conflict?"""

import argparse
import math
import numpy as np
from tiebench import load_json, save_json, sha256_file, model_path
from . import mode_measure as m
from . import mode_run as d
from .cross_metrics import sampler


def switches(left, right, minority):
    """Arrays are [paired fit, problem, presentation]. Body IDs refer to original solvers."""
    majority = 1 - minority
    same = (
        (left["maximum"] >= 0)
        & (left["maximum"] == right["maximum"])
        & (left["maximum"] % 2 == majority)
    )
    common = (left["program"] == majority) & (right["program"] == majority)
    controls = same & common
    a, b = (np.where(u["greedy"] < 0, -1, u["greedy"] % 2) for u in (left, right))
    positive = (a == minority) & (b == majority)
    mirror = (b == minority) & (a == majority)
    answer = (left["heading"] == 0) & (right["heading"] == 0)
    strong = controls & answer
    # Complete path index is 2 * heading + body.
    strong &= left["maximum"] // 2 == 3
    high = (left["mass"] >= 0.5) & (right["mass"] >= 0.5)
    good = (
        np.minimum.reduce(
            [w[k] for w in (left, right) for k in ("margin", "body_margin")]
        )
        >= 0.1
    )
    return dict(
        positive=positive,
        mirror=mirror,
        matched=controls,
        any=np.ones_like(controls, bool),
        modal=strong,
        high_mass=controls & high,
        clear=controls & good,
        both=controls & high & good,
    )


def summarize(panels, cluster):
    stats = sampler(cluster)
    exposure = {}
    for slot, code in enumerate("FL"):
        # Body f occupies the first position in display f.
        m1 = np.array([0, 1], int) ^ slot
        exposure[code] = switches(panels["M" + code], panels["P" + code], m1)
    all_cases = {
        k: np.stack([z[k] for z in exposure.values()], axis=2) for k in exposure["F"]
    }
    observed = all_cases.pop("positive")
    reverse = all_cases.pop("mirror")
    assert not (observed & reverse).any()

    def counts(pos, neg, mask):
        assert pos.shape == neg.shape == mask.shape and pos.ndim == 3
        assert not ((pos | neg) & ~mask).any()
        net = pos.astype(float) - neg
        y = stats(net.mean(2))
        return dict(
            total=mask.size,
            eligible=int(mask.sum()),
            positive=int(pos.sum()),
            mirror=int(neg.sum()),
            by_seed=[v.sum((1, 2)).tolist() for v in [mask, pos, neg]],
            distinct_positive=int(pos.any((0, 2)).sum()),
            conditional=100 * float(net.sum()) / int(mask.sum())
            if mask.any()
            else None,
            net=y,
        )

    tables = {}
    for k, selected in all_cases.items():
        yes = observed & selected
        no = reverse & selected
        n, p = selected.shape[:2]
        tables[k] = dict(
            displays=counts(
                yes.reshape(n, p, 4), no.reshape(n, p, 4), selected.reshape(n, p, 4)
            ),
            both_orders=counts(yes.all(3), no.all(3), selected.all(3)),
        )
    endpoint = tables["matched"]["displays"]["net"]
    success = (
        len(endpoint["per_seed"]) == 3
        and min(endpoint["per_seed"]) > 0
        and endpoint["simultaneous6"][0] > 0
        and endpoint["point"] >= 5
    )
    return dict(tables=tables, supported=success)


ORIGINAL = "5ed037c7b38548c1c96c7bb9b158480b1c1104c667d0ec3ccd8526758acec683"


def verify_values(current, reference):
    """The exp/logaddexp implementations may differ in the final binary place across CPUs.

    Keep *all* discrete outcomes, all other fields and the source logits digest exact.
    Preserve the first independent CPU measurement after checking closeness.
    """
    assert current.keys() == reference.keys()
    for key, value in current.items():
        z = reference[key]
        if key in ("min_mass", "maximum_mass", "mean_mass", "median_mass"):
            assert math.isfinite(value) and math.isfinite(z)
            assert abs(value - z) <= 4 * max(math.ulp(value), math.ulp(z)), (
                key,
                value,
                z,
            )
        else:
            assert value == z, (key, value, z)
    return reference


def report(task, reader, n, check):
    from transformers import AutoTokenizer

    mode = "python" if task == "apps" else "sql"
    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    panels = {}
    evidence = {}
    initial = {}
    clusters = None
    final = set()
    for arm in d.ARMS:
        records = []
        for seed in d.SEEDS[:n]:
            args = (mode, reader, arm, seed)
            f = m.card(*args)
            doc = load_json(f)
            assert (
                doc["checker"] == sha256_file(m.__file__)
                and doc["checker_job"] != doc["job"]
            )
            folder, contract, rec = m.load(*args)
            assert contract == doc["config"] and doc["source"] == sha256_file(
                folder / "complete.json"
            )
            assert initial.setdefault(seed, doc["initial"]) == doc["initial"]
            assert doc["final"] not in final
            final.add(doc["final"])
            z, v, c = m.panel(folder, rec, task, tok)
            records.append(z)
            v = verify_values(v, doc["panels"][task])
            if clusters is None:
                clusters = c
            np.testing.assert_array_equal(c, clusters)
            old, trained = d.station(*args)
            original = old / "complete.json"
            meta = load_json(original)
            assert (
                meta["config"] == trained and meta["train"]["initial"] == doc["initial"]
            )
            assert meta["train"]["contract"] == rec["train"]["contract"]
            evidence[f"{arm}_{seed}"] = dict(
                digest=sha256_file(f),
                source=sha256_file(original),
                same_fit=meta["train"]["final"] == doc["final"],
                measurements=v,
            )
        panels[arm] = {k: np.stack([a[k] for a in records]) for k in records[0]}
    out = dict(
        task=task,
        reader=reader,
        n=n,
        protocol=m.fit.LOCK,
        implementation=sha256_file(__file__),
        trials=evidence,
        **summarize(panels, clusters),
    )
    path = m.fit.OUT / f"{task}_{reader}_{n}s.json"
    if not check and not path.exists():
        save_json(path, out)
    stored = load_json(path)
    if stored["implementation"] == ORIGINAL:
        # Pre-existing reports were created by the exact-equality checker.
        assert dict(stored, implementation=out["implementation"]) == out
    else:
        assert stored == out
    print(task, reader, n, out["tables"]["matched"]["displays"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=m.fit.SIZE)
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("n", type=int, choices=(1, 3))
    p.add_argument("--check", action="store_true")
    report(**vars(p.parse_args()))
