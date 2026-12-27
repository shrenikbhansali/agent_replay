"""Paired generalization across scales with separate ledgers for each initial policy."""

import argparse
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import scale_fit as exp, scale_data as data, uf_checks as check, report_order_natural as natural
from . import report_uf as report


def confidence(cond, labels, draws=10000):
    """Same cluster and seed resampling policy as the original, with 15-test bounds."""
    levels, idx = np.unique(labels, return_inverse=True)
    n = cond.shape[0]
    assert cond.shape[1] == len(labels) and n in (1, 2, 3)
    rng = np.random.default_rng(142972)
    sw = rng.multinomial(n, np.full(n, 1 / n), size=draws) / n
    g = len(levels)
    num = np.zeros((g, n))
    np.add.at(num, idx, cond.T)
    den = np.bincount(idx)
    values = []
    for start in range(0, draws, 128):
        w = sw[start : start + 128]
        m = rng.multinomial(g, np.full(g, 1 / g), size=len(w)).astype(float)
        values.append(((m @ num) * w).sum(1) / (m @ den))
    v = np.concatenate(values)
    level = 100 * (0.05 / (2 * 15))
    return dict(
        n=len(labels),
        groups=g,
        point=float(cond.mean()),
        ci95=np.percentile(v, [2.5, 97.5]).tolist(),
        ci975=np.percentile(v, [1.25, 98.75]).tolist(),
        ci15=np.percentile(v, [level, 100 - level]).tolist(),
        per_fit=cond.mean(1).tolist(),
    )


def verify(reader, args, check_files):
    x, rec, pack = data.load(reader, verify=check_files)
    card = data.PUBLIC / reader / "data.json"
    assert load_json(card) == dict(record=rec, entry=pack, verified=True)
    meta = dict(data=sha256_file(card))
    ref = None
    match = {}
    signs = {}
    allvals = {}
    for arm, seed in [("base", 0), *args]:
        cfg, _, label, _ = exp.setup(reader, arm, seed, x, rec, pack)
        folder = exp.folder(reader, arm, seed)
        scores, marker = exp.verify_scores(x, folder, rec, cfg, arm)
        receipt = load_json(folder / "complete.json")
        control = load_json(folder / "numerical.json")
        jobs = set(receipt["jobs"]) | {control["device"]["job"], receipt["completed_by"]["job"]}
        proof = dict(
            verified=True,
            arm=arm,
            seed=seed,
            complete=control["input"],
            anchor=marker,
            anchors=control["test"],
            duration=receipt["seconds"],
            gpu=control["device"]["gpu"],
        )
        if arm == "base":
            ref = scores
        else:
            trained, fit = exp.fit.verify_fit(cfg, folder)
            assert fit == receipt["fit"]
            jobs.add(trained["device"]["job"])
            schedule = cfg["schedule"]
            proof.update(
                fit=fit,
                start=trained["initial"],
                end=trained["final"],
                training=trained["seconds"],
                early=float(np.mean(trained["loss"][:16])),
                late=float(np.mean(trained["loss"][-16:])),
                design=schedule,
            )
            rule = {k: v for k, v in schedule.items() if k != "labels"}
            pair = dict(schedule=rule, start=trained["initial"])
            assert match.setdefault(seed, pair) == pair
            signs[arm, seed] = label
            allvals[arm, seed] = scores
        proof["jobs"] = sorted(jobs)
        dst = data.PUBLIC / reader / "checks" / (folder.name + ".json")
        meta[folder.name] = check.certify(dst, proof, jobs, check_files)
    tied = np.asarray([z["tie"] for z in data.d.read(data.DOMAIN)], dtype=bool)
    for (arm, seed), label in signs.items():
        assert np.all(label[~tied] == 1)
        assert np.all(label[tied] == ({"released": 1, "reversed": -1, "tie_aware": 0}[arm]))
    view = dict(indices=data.datasets(x, rec["sizes"]), data=x, ref=ref)
    return view, allvals, meta


def corrected_tests(task, rows, ids, ref, sides, arms):
    if task == "strict":
        groups = data.d.h.load_pairs(task)[2]
        keep = np.array([x["unique"] for x in rows], bool)
        target = np.array([0 if z["unique"] and z["slot"][0] < z["slot"][1] else 1 for z in rows])
    else:
        target = np.array([r["high"] for r in rows])
        groups = np.array([r["group"] for r in rows])
        keep = np.ones(len(groups), bool)

    def win(z):
        v = z - ref[None, :]
        return 0.5 + 0.5 * np.sign(v[:, ids[:, 0]] - v[:, ids[:, 1]])

    delta = 100 * (win(arms["released"]) - win(arms["reversed"]))
    vals = (delta * (1 - 2 * target))[:, keep]
    report0 = confidence(vals, np.array(groups)[keep])
    assert abs(sides["point"] - report0["point"]) < 1e-7
    return report0


def run(reader, n, neutral, do_check):
    seeds = data.d.SEEDS[:n]
    policies = list(exp.ARMS) if neutral else list(exp.ARMS)[:2]
    view, scores, checks = verify(reader, [(a, s) for s in seeds for a in policies], do_check)
    origin = data.d.origin.read()
    panels = {}
    multiplicity = {}
    for task in data.d.TASKS:
        sl = view["indices"][task]
        arms = {a: np.stack([scores[a, s][sl] for s in seeds]) for a in policies}
        ids, ref, length, clip = check.frame(view, task)
        if task in data.d.banks.FRAMES:
            rows = data.d.banks.load_frame(task, "pairs")
            data0 = report.analyze(task, rows, data.d.origin.exposure(), ref, length, clip, arms)
            label = "higher_all"
        else:
            rows = origin[task]
            data0 = natural.internal(
                task, rows, data.d.h.load_pairs(task)[2], ids, ref, length, clip, arms
            )
            label = "order_change"
        panels[task] = data0
        if task != "ties":
            v = corrected_tests(task, rows, ids, ref, data0["differences"][label], arms)
            multiplicity[task] = v
            print(reader, task, v, flush=True)
    directional = n == 3 and all(min(z["per_fit"]) > 0 for z in multiplicity.values())
    resolved = directional and all(
        z["ci95" if k == "strict" else "ci975"][0] > 0 for k, z in multiplicity.items()
    )
    family = resolved and all(z["ci15"][0] > 0 for z in multiplicity.values())
    strict = panels["strict"]["differences"]
    h, l = (strict[k]["point"] for k in ("earlier", "later"))
    assert strict["earlier"]["n"] == 881 and strict["later"]["n"] == 806
    assert np.isclose(strict["exact"]["point"], (881 * h + 806 * l) / 1687)
    cancellation = dict(balanced=(h + l) / 2, spread=h - l, pooled=strict["exact"]["point"])
    record = dict(
        protocol=data.PRE,
        reader=reader,
        configuration=data.REGISTRY[reader][0],
        policies=policies,
        seeds=list(seeds),
        panels=panels,
        metadata=checks,
        adjusted=multiplicity,
        cancellation=cancellation,
        tests=dict(directional=directional, resolved=resolved, eligible_simultaneous=family),
        scripts=[sha256_file(p) for p in (__file__, report.__file__, natural.__file__, exp.__file__)],
    )
    path = data.PUBLIC / reader / (f"natural_{n}s" + ("_soft" if neutral else "") + ".json")
    if path.exists():
        assert load_json(path) == record
    else:
        save_json(path, record)
    print("Verified", reader, sha256_file(path), record["tests"], cancellation)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=data.REGISTRY)
    p.add_argument("--n", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--soft", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.reader, args.n, args.soft, args.check)
