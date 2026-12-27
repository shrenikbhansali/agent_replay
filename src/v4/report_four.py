"""Exact observational matches and counterfactual policy predictions on two-format selectors."""

import argparse
from itertools import product
import numpy as np

from tiebench import load_json, save_json, hx, sha256_file
from tiebench import four_choices as m
from tiebench.symmetry import resample
from . import ROOT, REPORT
from . import report_agreements as src

PLAN = "01bac6ef2aa4c000f16fea23c4a6344f1cafba26abd6a212d126d217158006f6"
SOURCE = "799c575abadf4a039e55a55f9dd782927d20b12648ce9d979e6faa7a5a9f52cd"
SEEDS = (140201, 140202, 140203)
ARMS = ("A", "B")
OUT = REPORT / "four"
DRAWS = 10000


def extract(mode, task, reader, seeds):
    if mode == "pilot":
        assert task in ("bird", "lcb", "tab")
        layout, banks, raw, links, sign = src.format_inputs(task, reader, seeds, ARMS)
        checked = REPORT / "pair/pilot" / f"{task}_{reader}_{len(seeds)}s.json"
        if checked.exists():
            known = load_json(checked)
            for a, j in product(ARMS, seeds):
                assert known["inputs"][str(j)][a]["sha"] == links[f"{a}_{j}"]
            links["receipt"] = sha256_file(checked)
    else:
        assert mode == "transfer" and task in ("bird", "spider")
        layout, banks, raw, links, sign = src.parity_inputs("format", task, reader, seeds, ARMS)
    assert layout == (task, task)
    dat = {}
    for a, j in product(ARMS, seeds):
        cells = raw[a, j]
        assert len(cells) == 2
        grades = [np.asarray(v, int) for v in cells[0][:3]]
        for triple in cells:
            for g, h in zip(grades, triple[:3], strict=True):
                np.testing.assert_array_equal(g, h)
        if not dat:
            x, y, z = grades
        else:
            for g, h in zip((x, y, z), grades, strict=True):
                np.testing.assert_array_equal(g, h)
        dat[a, j] = tuple(np.stack([r[i] for r in cells], axis=1).astype(int) for i in (3, 4))
    hist = {a: tuple(np.stack([dat[a, j][h] for j in seeds]) for h in (0, 1)) for a in ARMS}
    return x, y, z, np.asarray(banks[task].cluster), hist, links, sign


def totals(x):
    return dict(
        occurrences=int(x.sum()),
        by_seed=x.sum(axis=-1).tolist(),
        any=int(x.any(0).sum()),
        all=int(x.all(0).sum()),
    )


def subset(x, y, z, hist, groups, draws):
    a, v = hist["A"]
    b, w = hist["B"]
    out = [m.tracking(x, y, z, *values) for values in zip(a, b, v, w, strict=True)]
    counts = {}
    masks = {"all": np.ones_like(a[:, 0, 0], bool)}
    for key in out[0]:
        cols = {label: np.stack([r[key][label] for r in out]) for label in out[0][key]}
        counts[key] = {tag: totals(value) for tag, value in cols.items()}
        masks[key] = cols["mask"]
    for i, j, k in product(range(2), repeat=3):
        use = (x == i) & (y == j) & (z == k)
        counts[f"{i}{j}{k}"] = dict(
            n=int(use.sum()), **{name: totals(mask & use) for name, mask in masks.items()}
        )
    values = {}
    groupboot = {}

    def describe(arr, mask, name):
        r = arr * mask
        point = float(r.mean())
        groupboot[name] = r.mean(0)
        return dict(
            total=point,
            by_seed=r.mean(1).tolist(),
            conditional=float(r.sum() / mask.sum()) if mask.any() else None,
        )

    for label, mask in masks.items():
        means = {}
        for arm, (old, new) in hist.items():
            pre = np.where(old, x, y)
            post = np.where(new, z, y)
            gains = post - pre
            obs, hold = np.stack(
                [m.payoff(x, y, z, c, q) for c, q in zip(old, new, strict=True)]
            ).transpose(1, 0, 2, 3)
            np.testing.assert_array_equal(gains[:, :, 0] - gains[:, :, 1], obs)
            raw = {
                "pre": 100 * pre.mean((1, 2)),
                "post": 100 * post.mean((1, 2)),
                "gain": 100 * gains.mean((1, 2)),
            }
            for key, arr in (("actual", obs), ("retained", hold)):
                raw.update({key + str(j): 50 * arr[:, j] for j in (0, 1)})
            means[arm] = {k: describe(arr, mask, f"{label}/{arm}/{k}") for k, arr in raw.items()}
        if label != "all":
            np.testing.assert_array_equal(
                (np.where(a, x, y) == np.where(b, x, y)).all((1, 2))[mask], True
            )
        for j in (0, 1):
            for case in ("actual", "retained"):
                k = case + str(j)
                u1, u2 = (means[arm][k] for arm in ARMS)
                means[k] = dict(
                    gap=u1["total"] - u2["total"],
                    risk=m.risk(u1["total"], u2["total"])
                    if label in ("matched", "opposed", "opposed00", "matched00", "opposed11")
                    else None,
                    restricted_risk=m.risk(u1["conditional"], u2["conditional"])
                    if mask.any()
                    and label in ("matched", "opposed", "opposed00", "matched00", "opposed11")
                    else None,
                )
                groupboot[f"{label}/gap/{k}"] = (
                    groupboot[f"{label}/A/{k}"] - groupboot[f"{label}/B/{k}"]
                )
        values[label] = means
    primary = {
        k: v
        for k, v in groupboot.items()
        if k.split("/")[0] in ("all", "matched", "opposed", "opposed00")
        and ("actual" in k or "retained" in k)
    }
    return dict(counts=counts, metrics=values, intervals=resample(primary, groups, draws), draws=draws)


def bound(x, y, z, c):
    rows = [m.retained(x, y, z, v) for v in c]
    n = len(x)

    def average(arr):
        return (np.mean(arr, axis=0) * 50 / n).tolist()

    vals = {
        k: dict(
            low=average([s["bounds"][k]["low"] for s in rows]),
            high=average([s["bounds"][k]["high"] for s in rows]),
        )
        for k in rows[0]["bounds"]
    }
    return dict(
        seed_units="half answer", by_seed=rows, retained=average([s["full"] for s in rows]), pp=vals
    )


def rules(c, other, x, y, arm):
    diag = np.eye(2, dtype=int) if arm == "A" else 1 - np.eye(2, dtype=int)
    # This table marks solutions, not slot IDs. A swap must preserve primary identity.
    return dict(
        same=other,
        format=other[:, ::-1],
        order=other[::-1],
        both=other[::-1, ::-1],
        collector=np.broadcast_to(diag[:, :, None], c.shape),
        resolve=m.recover(x, y, m.record(x, y, c), arm == "A"),
    )


def forecast(x, y, z, hist, target):
    old, new = hist[target]
    alt, after = hist["B" if target == "A" else "A"]
    observed = np.stack([m.payoff(x, y, z, c, q)[0] for c, q in zip(old, new, strict=True)])
    point = 50 * observed.mean(2)

    def evaluate(l, r):
        # A forecast from one history to the other uses the same map for both endpoints.
        # Calls at one endpoint cannot condition choices in the other.
        pred = 50 * np.stack([m.payoff(x, y, z, c, q)[0].mean(1) for c, q in zip(l, r, strict=True)])
        abs_err = np.abs(point - pred)
        loss = np.abs(point) * (1 - np.sign(pred) * np.sign(point)) / 2
        err = 100 * np.mean(r != new, axis=(1, 2, 3))
        pre = 100 * np.mean(l != old, axis=(1, 2, 3))
        return dict(
            estimate=pred.mean(0).tolist(),
            mae=abs_err.mean(0).tolist(),
            regret=loss.mean(0).tolist(),
            miss_before=float(pre.mean()),
            miss_after=float(err.mean()),
            by_seed=pred.tolist(),
            err_seed=err.tolist(),
            loss_seed=loss.tolist(),
        )

    w = [rules(c, q, x, y, target) for c, q in zip(old, alt, strict=True)]
    # For the second endpoint the logged winner and new primary are now z,y.
    u = [rules(c, q, z, y, target) for c, q in zip(new, after, strict=True)]
    srcnew = {}
    retained = {}
    for k in w[0]:
        a = np.stack([v[k] for v in w])
        b = np.stack([v[k] for v in u])
        srcnew[k if k != "resolve" else "resolve_with_new_log"] = evaluate(a, b)
        retained[k] = evaluate(a, a)
    retained["own"] = evaluate(old, old)
    return dict(
        actual=point.mean(0).tolist(), observed=point.tolist(), source_new=srcnew, carried=retained
    )


def report(mode, task, reader, n, check):
    assert sha256_file(ROOT / "prereg/v4_four_choices.md") == PLAN
    assert sha256_file(src.__file__) == SOURCE
    seeds = SEEDS[:n]
    x, y, z, g, hist, links, sign = extract(mode, task, reader, seeds)
    output = dict(
        mode=mode,
        task=task,
        reader=reader,
        seeds=list(seeds),
        n=len(x),
        direction=sign,
        plan=PLAN,
        sources=links,
        source=SOURCE,
        analysis=sha256_file(__file__),
        helper=sha256_file(m.__file__),
        cases=subset(x, y, z, hist, g, DRAWS),
        bounds={a: bound(x, y, z, c) for a, (c, _) in hist.items()},
        predictions={a: forecast(x, y, z, hist, a) for a in hist},
    )
    for arm in hist:
        for k, label, field in (
            ("actual", "predictions", "actual"),
            ("retained", "bounds", "retained"),
        ):
            np.testing.assert_allclose(
                output[label][arm][field],
                [output["cases"]["metrics"]["all"][arm][k + str(j)]["total"] for j in (0, 1)],
            )
    output["fingerprint"] = hx(output["cases"])
    file = OUT / f"{mode}_{task}_{reader}_{n}s.json"
    if check or file.is_file():
        assert output == load_json(file)
    else:
        save_json(file, output)
    c = output["cases"]
    print(
        mode,
        task,
        reader,
        len(x) * n,
        "matched/positive/negative/repair/regress",
        *[
            c["counts"][l]["mask"]["occurrences"]
            for l in ("matched", "positive", "negative", "repair", "regress")
        ],
        "kept",
        c["counts"]["new_conflict"]["kept"]["occurrences"],
        "gaps",
        *[
            round(c["metrics"][k]["actual0"]["gap"], 2)
            for k in ("all", "matched", "opposed", "opposed00")
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["pilot", "transfer"])
    p.add_argument("task", choices=["bird", "spider", "lcb", "tab"])
    p.add_argument("reader", choices=["o37", "qwen3"])
    p.add_argument("--n", type=int, choices=(1, 2, 3), default=3)
    p.add_argument("--check", action="store_true")
    report(**vars(p.parse_args()))
