"""Reconcile paired invoices with the prospective outcomes and every unconditioned problem."""

import argparse
import numpy as np
from tiebench import sha256_file, load_json, save_json
from . import (
    invoice_data as d,
    invoice_run as run,
    invoice_check as audit,
    crossed_stats,
)

OUT = audit.OUT
FIRST = d.ARMS[:2]
NEXT = d.ARMS[2:4]
ORDERS = ("front", "back")


def read(reader, seeds):
    hashes, values = {}, {}
    starts = {s: set() for s in seeds}
    ends = {s: set() for s in seeds}
    source = sha256_file(run.BANK)
    for arm in d.ARMS:
        rows = []
        for seed in seeds[:1] if arm == "base" else seeds:
            folder, cfg = run.config(arm, reader, seed)
            path = OUT / "checks" / (folder.name + ".json")
            rec = load_json(path)
            assert (rec["arm"], rec["reader"], rec["seed"]) == (arm, reader, seed)
            assert rec["verified"] and rec["bank"] == source
            assert rec["program"] == sha256_file(audit.__file__)
            assert rec["source"] == sha256_file(folder / "complete.json")
            assert load_json(folder / "complete.json")["config"] == cfg
            assert rec["archive"] == sha256_file(folder / (rec["job"] + ".json"))
            if arm != "base":
                starts[seed].add(rec["early"])
                ends[seed].add(rec["late"])
            assert rec["measured"] == sha256_file(folder / "scores.json")
            hashes[folder.name] = sha256_file(path)
            unit = load_json(folder / "scores.json")
            for k, x in unit.items():
                assert (
                    len(x) == d.SIZE
                    and abs(np.mean(x) * 100 - rec["estimates"][k]) < 1e-8
                )
            rows.append(unit)
        if arm == "base":
            rows = rows * len(seeds)
        values[arm] = {
            k: np.asarray([r[k] for r in rows], dtype=float) for k in rows[0]
        }
        assert all(set(v) == set(values[arm]) for v in rows)
    assert all(len(starts[s]) == 1 and len(ends[s]) == 5 for s in seeds)
    return values, hashes


def comparisons(values):
    f, later, n, r = map(values.get, FIRST + NEXT)

    def gap(x, k):
        return x["front_" + k] - x["back_" + k]

    def effects(a, b, k):
        return (gap(a, k) - gap(b, k)) / 2

    diff = {}
    for k in f:
        if not k.startswith("front_"):
            continue
        suffix = k[6:]
        for arm, x in values.items():
            diff[arm + "_mean_" + suffix] = (x[k] + x["back_" + suffix]) / 2
        for code, a, b in [("first", f, later), ("next", n, r)]:
            diff[code + "_" + suffix] = effects(a, b, suffix)
        diff["adjusted_" + suffix] = diff["first_" + suffix] - diff["next_" + suffix]
    for k in (
        "wrong_path",
        "wrong_total",
        "only_wrong",
        "invalid_number",
        "prob_wrong_path",
    ):
        diff["favored_" + k] = -diff["first_" + k]
    for s in ("force_valid", "invalid_fixed"):
        for t in ORDERS:
            key = t + "_" + s
            diff["fixed_" + key] = f[key] - later[key]
    for a, x in values.items():
        for k in x:
            if k.startswith("route"):
                diff[a + "_" + k] = x[k]
    # All unlisted probability could be wrong on + signs, right on - signs.
    for name, x, y in [
        ("lower", "pass_low", "pass_high"),
        ("upper", "pass_high", "pass_low"),
    ]:
        diff["probability_" + name] = (
            f["front_" + x] + later["back_" + x] - f["back_" + y] - later["front_" + y]
        ) / 2
    assert np.all(diff["probability_lower"] <= diff["probability_upper"] + 1e-7)
    for name, a, b in [("first", f, later), ("next", n, r)]:
        both_direct = (
            a["front_only"] * a["back_only"] * b["front_only"] * b["back_only"]
        )
        competent = np.prod(
            [x[f"route{i}_joint"] for i in (0, 1) for x in (a, b)], axis=0
        )
        for event, s, t in [("aligned", a, b), ("mirror", b, a)]:
            errors = s["back_wrong_path"] * t["front_wrong_path"]
            signed = errors * s["front_final"] * t["back_final"]
            full = errors * s["front_valid_path"] * t["back_valid_path"]
            for tag, x in [
                ("errors", errors),
                ("switched", signed),
                ("all_direct", signed * both_direct),
                ("direct_and_checks", signed * both_direct * competent),
                ("exact", full),
                ("exact_direct", full * both_direct),
                ("exact_all_checks", full * both_direct * competent),
            ]:
                diff[f"{name}_{event}_{tag}"] = x
    return diff


def criteria(stats):
    def lower(k):
        return stats[k]["ci975"][0]

    def small(k):
        return max(map(abs, stats[k]["ci975"])) < 5

    def floor(k):
        return min(
            stats[a + "_route" + str(i) + "_" + k]["mean"]
            for i in (0, 1)
            for a in FIRST
        )

    return dict(
        binding=floor("clean") >= 90,
        joint=floor("joint") >= 80,
        effect=lower("first_final") > 10,
        opposed_to_next=lower("adjusted_final") > 0,
        path=lower("favored_wrong_path") > 0,
        seeds=min(stats["first_final"]["by_fit"]) > 0,
        probability=lower("probability_lower") > 0,
        fixed_valid=small("first_force_valid"),
        fixed_invalid=small("first_invalid_fixed"),
    )


def report(reader, screen=False):
    seeds = d.SEEDS[:1] if screen else d.SEEDS
    values, checks = read(reader, seeds)
    cases = list(d.evaluation_cases())
    pairs = [tuple(sorted(x["base"])) for x in cases]
    holdout = np.array([x["exp"][0][1] == x["exp"][1][1] == "-" for x in cases])
    assert np.array_equal(holdout, np.arange(d.SIZE) >= 288)
    t = comparisons(values)

    def panel(subset, group=False):
        keys = [pairs[i] if group else i for i in subset]
        dat = crossed_stats.summary({k: x[:, subset] for k, x in t.items()}, keys)
        dat["arms"] = {
            a: {k: float(x[:, subset].mean() * 100) for k, x in entry.items()}
            for a, entry in values.items()
        }
        return dat

    all_cases = panel(list(range(d.SIZE)))
    criteria_pass = criteria(all_cases["stats"])
    return dict(
        reader=reader,
        seeds=list(seeds),
        screen_only=screen,
        protocol=sha256_file(d.ROOT / "prereg/v4_invoice.md"),
        checks=checks,
        producer=sha256_file(__file__),
        bootstrap=sha256_file(crossed_stats.__file__),
        all=all_cases,
        familiar=panel(np.flatnonzero(~holdout).tolist()),
        unseen=panel(np.flatnonzero(holdout).tolist()),
        price_pairs=panel(list(range(d.SIZE)), True),
        criteria=criteria_pass,
        meets_all=bool(not screen and all(criteria_pass.values())),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("--check", action="store_true")
    p.add_argument("--screen", action="store_true")
    args = p.parse_args()
    o = report(args.reader, args.screen)
    assert o["protocol"] == d.PLAN
    dst = OUT / (args.reader + ("_screen" if args.screen else "") + ".json")
    if not args.check and not dst.exists():
        save_json(dst, o)
    assert load_json(dst) == o
    print("verified", dst.name, o["criteria"])
