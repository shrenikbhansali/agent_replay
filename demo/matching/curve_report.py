"""Decision measures, uncertainty and a paired replay of the scoring experiment."""

from argparse import ArgumentParser
from itertools import combinations
from statistics import NormalDist
import numpy as np
from tiebench import load_json, save_json, sha256_file
from v4.order_inputs import digest
import ppe
import curves as c
import curve_run as run

MODES = ("independent", *c.ALIGNMENTS)
J = 13
M = 3
L = 6
PAIRS = list(combinations(range(J), 2))
# Cover all 6 tasks/macro, 3 metrics, 78 pairs, 5 schedules and all pair/difference estimates.
TESTS = L * M * len(PAIRS) * len(MODES) * 2
Z = NormalDist().inv_cdf(1 - 0.025 / TESTS)
SIGN = np.array([-1, 1, 1])[:, None]


def normalize(y):
    return np.round(y, 12)


def rank(y):
    return np.argsort(-normalize(y), kind="stable").tolist()


def bench(blocks):
    """Uniform tie credit. Estimate changes between independent 100-run evaluations."""
    v = normalize(blocks)
    winners = v == v.max(axis=1, keepdims=True)
    rates = winners / winners.sum(axis=1, keepdims=True)
    p = rates.mean(0)
    # For i.i.d. repetitions this U-statistic removes the plug-in bias.
    t = len(p)  # model count
    b = len(v)
    same = (b * b * np.dot(p, p) - np.square(rates).sum()) / (b * (b - 1))
    assert t == J and -1e-10 <= same <= 1 + 1e-10 and abs(p.sum() - 1) < 1e-10
    return dict(
        rates=p.tolist(),
        repetition=float(np.clip(1 - same, 0, 1)),
        n=b,
        top_tie=float((winners.sum(1) > 1).mean()),
    )


def review(a, seed):
    # Contrast estimation is paired over models within each schedule.
    for v in a.values():
        assert set(v) >= {
            "at",
            "mean",
            "blocks",
            "variance",
            "draws",
            "fresh",
            "control",
            "unpaired",
        }
    out = {}
    for m, g in enumerate(c.METRICS):
        r = {}
        for scheme in MODES:
            v = a[scheme]
            mu = v["mean"][m] * SIGN[m]
            vals = v["control"][:, m] * SIGN[m]
            block = SIGN[m] * v["blocks"][:, m]
            stdev = vals.std(0, ddof=1) / np.sqrt(len(vals))
            # Exact values (endpoints and independent loss) have zero simulation uncertainty.
            z = rank(mu)
            se_pair = []
            for i, j in PAIRS:
                se_pair.append(
                    float((vals[:, i] - vals[:, j]).std(ddof=1) / np.sqrt(len(vals)))
                )
            rom = mu[z[0]] - mu[z[1]]
            pair = np.array(se_pair)
            ref = min(
                (mu[z[0]] - mu[q] - Z * pair[PAIRS.index(tuple(sorted((z[0], q))))])
                for q in z[1:]
            )
            r[scheme] = dict(
                rank=z,
                metric=(mu * SIGN[m]).tolist(),
                se=stdev.tolist(),
                winner_lead=float(rom),
                familywise_low=float(ref),
                pairs_se=se_pair,
                shared_draws=bench(block),
                independent_draws=bench(SIGN[m] * v["unpaired"][:, m]),
                batch_sd=block.std(0, ddof=1).tolist(),
                raw_average=(block.mean(0) * SIGN[m]).tolist(),
            )
        first = a["independent"]["mean"][m] * SIGN[m]
        contrasts = {}
        for scheme in c.ALIGNMENTS:
            y = a[scheme]["mean"][m] * SIGN[m]
            assert np.isfinite(y).all()
            diffs = []
            for idx, (i, j) in enumerate(PAIRS):
                x, z = float(first[i] - first[j]), float(y[i] - y[j])
                si = r["independent"]["pairs_se"][idx]
                ss = r[scheme]["pairs_se"][idx]
                stable = min(abs(x) - Z * si, abs(z) - Z * ss) > 1e-12
                if x * z < 0 and min(abs(x), abs(z)) > 1e-12:
                    diffs.append(
                        dict(
                            i=i,
                            j=j,
                            gap_independent=x,
                            gap_shared=z,
                            sd_independent=si,
                            sd_shared=ss,
                            resolved=bool(stable),
                        )
                    )
            delta = (y - first) * SIGN[m]
            error = np.hypot(r[scheme]["se"], r["independent"]["se"])
            changed = r[scheme]["rank"][0] != r["independent"]["rank"][0]
            clear = (
                changed
                and min(r[scheme]["familywise_low"], r["independent"]["familywise_low"])
                > 1e-12
            )
            contrasts[scheme] = dict(
                change=changed,
                secure=clear,
                delta=delta.tolist(),
                se=error.tolist(),
                flips=diffs,
                n=len(diffs),
                firm=sum(z["resolved"] for z in diffs),
                largest=float(np.max(np.abs(delta))),
            )
        out[g] = dict(metrics=r, change=contrasts)
    return out


def extract(task):
    src = run.OUT / "study" / (task + ".json")
    rec = load_json(src)
    assert (
        rec["config"] == run.config(task)
        and rec["shared"] == 100000
        and rec["independent"] == 10000
    )
    path = run.LOCAL / "study" / (task + ".npz")
    assert rec["measurement"] == sha256_file(path)
    with np.load(path, allow_pickle=False) as f:
        x = {k: f[k] for k in f.files}
    assert digest(x) == rec["arrays"]
    pub = x["published"].T
    assert pub.shape == (3, J)
    raw = {}
    for idx, scheme in enumerate(MODES):
        rng = np.random.default_rng(22898 + idx + 53 * ppe.TASKS.index(task))
        control = x[scheme + "_control"]
        draws = x[scheme + "_raw"]
        blocks = x[scheme + "_blocks"]
        assert np.allclose(blocks, draws.reshape(-1, 100, M, J).mean(1))
        assert np.allclose(control[:, :, 0].mean(0)[2], x["expected_endpoint"][0])
        control[:, 2] = x["expected_endpoint"]
        if scheme == "independent":
            control[:, 0] = x["expected_independent"]
        average = control.mean(0)
        average[2] = x["expected_endpoint"]
        if scheme == "independent":
            average[0] = x["expected_independent"]
        # Different ordering between models, retaining each model's intact 100-run blocks.
        unpaired = np.empty_like(blocks)
        for i in range(J):
            unpaired[:, :, i] = blocks[rng.permutation(len(blocks)), :, i]
        assert np.allclose(unpaired.mean(0), blocks.mean(0))
        assert np.allclose(average, rec["diagnostics"][scheme]["mean"])
        k = x[scheme + "_choice"]
        fresh = x[scheme + "_fresh"]
        assert np.allclose(fresh, x["expected_curve"][np.arange(J), k])
        assert np.all(fresh <= x["expected_maximum"] + 1e-12)
        raw[scheme] = dict(
            at=k,
            blocks=blocks,
            unpaired=unpaired,
            draws=draws,
            control=control,
            mean=average,
            variance=average[0] - x["expected_loss"],
            fresh=fresh,
        )
    return (
        rec,
        raw,
        {
            k: v
            for k, v in x.items()
            if k.startswith(("expected_", "native_", "published"))
        },
    )


def describe(data, ex):
    out = review(data, 73067)
    ratios = {}
    for name, z in data.items():
        seen = z["fresh"]
        uplift = z["mean"][1] - ex["expected_maximum"]
        regret = ex["expected_maximum"] - seen.mean(0)
        ratios[name] = dict(
            added_variance=z["variance"].tolist(),
            optimism=uplift.tolist(),
            regret=regret.tolist(),
            fresh_accuracy=seen.mean(0).tolist(),
            fresh_se=(seen.std(0, ddof=1) / np.sqrt(len(seen))).tolist(),
            inflation=(uplift + regret).tolist(),
        )
    mean = np.vstack(
        [ex["expected_loss"], ex["expected_maximum"], ex["expected_endpoint"]]
    )
    archive = ex["published"].T
    baseline = data["natural"]["mean"]
    sigma = data["natural"]["blocks"].std(0, ddof=1)
    err = archive - baseline
    zscore = err / np.where(sigma < 1e-10, np.inf, sigma)
    pub = dict(
        archive=archive.tolist(),
        gap=err.tolist(),
        z=zscore.tolist(),
        fixed_discrepancy=((sigma < 1e-10) & (np.abs(err) > 1e-9)).tolist(),
        order=[rank(row) for row in archive * SIGN],
    )
    parser = {
        k: (ex["native_" + k] - v).tolist()
        for k, v in zip(("loss", "maximum", "endpoint"), mean)
    }
    exact = dict(
        average=mean.tolist(),
        per_row=ex["expected_per_example"].tolist(),
        rank=[rank(z) for z in mean * SIGN],
        per_row_rank=rank(-ex["expected_per_example"]),
        parser_sensitivity=parser,
        analytic_extra=ex["expected_variance"].tolist(),
    )
    return dict(primary=out, consequences=ratios, archive=pub, exact=exact)


def report(verify):
    panels = {}
    parents = {}
    totals = {}
    columns = {}
    names = None
    n = 0
    for task in ppe.TASKS:
        rec, raw, precise = extract(task)
        parents[task] = sha256_file(run.OUT / "study" / (task + ".json"))
        if names is None:
            names = rec["scorers"]
        assert rec["scorers"] == names
        n += rec["n"]
        p = describe(raw, precise)
        p["at"] = (precise["expected_at"] + 1).tolist()
        p["truth"] = precise["expected_oracle"].tolist()
        p["scores"] = precise["expected_curve"].tolist()
        panels[task] = p
        # Average task-specific statistics, including each task's own maximizing budget.
        for k, v in precise.items():
            if k not in [
                "expected_curve",
                "native_curve",
                "expected_at",
                "native_at",
                "expected_oracle",
                "native_oracle",
                "expected_g",
                "native_g",
            ]:
                columns[k] = columns.get(k, 0.0) + v / len(ppe.TASKS)
        for m in MODES:
            cell = totals.setdefault(m, {})
            for key, val in raw[m].items():
                if key == "at":
                    cell[key] = None
                else:
                    cell[key] = cell.get(key, 0.0) + val / len(ppe.TASKS)
        print(task, "verified", flush=True)
    assert n == 2555 and len(names) == J
    panels["macro"] = describe(totals, columns)
    decision = {}
    for metric in c.METRICS:
        z = [panels[t]["primary"][metric]["change"]["natural"] for t in ppe.TASKS]
        decision[metric] = dict(
            n_flips=sum(e["n"] for e in z),
            n_confirmed=sum(e["firm"] for e in z),
            top=sum(e["change"] for e in z),
            confirmed=sum(e["secure"] for e in z),
            cross=sum(e["secure"] for e in z) >= 2,
        )
    doc = dict(
        protocol=run.PROTOCOL,
        source=sha256_file(__file__),
        metrics=list(c.METRICS),
        tasks=list(ppe.TASKS),
        contrasts=[list(q) for q in PAIRS],
        simultaneous=TESTS,
        z=Z,
        inputs=parents,
        n=n,
        models=names,
        panels=panels,
        tests=decision,
    )
    out = run.OUT / "summary.json"
    if not verify and not out.exists():
        save_json(out, doc)
    assert load_json(out) == doc
    print(decision, flush=True)


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("--verify", action="store_true")
    report(**vars(a.parse_args()))
