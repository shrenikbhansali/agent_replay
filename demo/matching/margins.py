"""How many fixed answers need new opponents for a *substantial* change of rank?"""

import argparse
import json
from pathlib import Path

import numpy as np
import champion as ch
import ppe
import rank_space as ranks

PLAN = "d1961922364eb363294a854b764a927e2c9fbf28479c21027b18c23b9ea8d05b"
BPS = (10, 25, 50, 100, 200, 500)
REP = 128
SEED = 221149


def requirements(den, whole):
    return dict(
        strict=1,
        **{f"bp{u}": (den * u + 9999) // 10000 for u in BPS if not whole or u <= 100},
    )


def distribute(b, d, target):
    """Reduce D >= target on an integral total to the D >= 1 solved by ch.lp."""
    quo, rem = divmod(target - 1, len(b["start"]))
    penalty = quo + (b["rows"] < rem)
    return d - penalty[:, None]


def seek(b, d, target, seconds=18):
    """Return a feasible integer witness, or leave an unresolved outcome."""
    from scipy.sparse import csr_matrix, vstack

    n = len(b["start"])
    group = csr_matrix(
        (np.ones(len(d), int), (b["rows"], np.arange(len(d)))), shape=(n, len(d))
    )
    a = vstack([group, csr_matrix(d.T)], format="csr")
    low = np.r_[np.ones(n), np.full(d.shape[1], target)]
    high = np.r_[np.ones(n), np.full(d.shape[1], np.inf)]
    found, _ = ranks.feasible(a, low, high, seconds)
    if found is not None:
        assert int(d[found].sum(0).min()) >= target
    return found


def cost(b, d, target, initial):
    """A lower bound valid for every integer assignment, plus a working example."""
    assert d[initial].sum(0).min() >= target
    offset = distribute(b, d, target)
    z, lower, proof = ch.lp(b, offset, True)
    choice = ch.integer(b, offset, z, True)
    if d[choice].sum(0).min() < target or b["c"][choice].sum() > b["c"][initial].sum():
        choice = initial
    card = ch.record(b, choice)
    card.update(gap=int(d[choice].sum(0).min()))
    assert card["row_edits"] >= lower and card["gap"] >= target
    return dict(required=target, cost_lower=lower, dual=proof, example=card), choice


def maximum(b, d):
    z, upper, proof = ch.lp(b, d, False)
    example = ch.integer(b, d, z, False)
    value = int(d[example].sum(0).min())
    assert value <= upper
    return example, upper, proof


def gaps(b, matrix, cache, prefix, whole, prior=None):
    if prior is None:
        witness, upper, dual = maximum(b, matrix)
    else:
        witness, upper, dual = prior
    report = dict(upper=upper, proof=dual, targets={})

    def val(x):
        return int(matrix[x].sum(0).min())

    assert val(witness) <= upper
    if whole and len(b["start"]) <= 512 and val(witness) < upper and upper > 0:
        # If all constraints and contributions lie on a common lattice, a tighter
        # upper bound can be obtained by rounding the LP limit to that lattice.
        unit = int(np.gcd.reduce(np.abs(matrix).ravel())) or 1
        threshold = upper // unit * unit
        if threshold > val(witness):
            candidate = seek(b, matrix, threshold, 60)
            if candidate is not None:
                witness = candidate
    for label, threshold in reversed(list(requirements(b["den"], whole).items())):
        if upper < threshold:
            cell = dict(status="excluded", required=threshold)
        else:
            if val(witness) < threshold:
                y = seek(b, matrix, threshold)
                if y is not None:
                    witness = y
            if val(witness) < threshold:
                cell = dict(status="unresolved", required=threshold)
            else:
                cell, choice = cost(b, matrix, threshold, witness)
                cell["status"] = "feasible"
                cache[prefix + "_" + label] = choice - b["start"]
        report["targets"][label] = cell
    report.update(witness=ch.record(b, witness), lower=val(witness))
    cache[prefix + "_max"] = witness - b["start"]
    return report


def summarize(people, b):
    """Bracket the cheapest successful challenge to the initial leader."""
    others = set(range(len(people))) - set(ch.record(b, b["original"])["winners"])
    assert len(others) + 1 == len(people)
    out = {}
    for a, threshold in requirements(b["den"], False).items():
        choices = [m["targets"][a] for m in people]
        feasible = [j for j, v in enumerate(choices) if v["status"] == "feasible"]
        available = [j for j, v in enumerate(choices) if v["status"] != "excluded"]
        case = dict(needed=threshold, feasible=feasible, possible=available)
        if others.intersection(available):
            lo = min(
                choices[k].get("cost_lower", 0) for k in others.intersection(available)
            )
            case["edit_lower"] = lo
        if others.intersection(feasible):
            hi, k = min(
                (choices[q]["example"]["row_edits"], q)
                for q in others.intersection(feasible)
            )
            assert lo <= hi
            case.update(edit_upper=hi, challenger=k)
        out[a] = case
    return out


def run(root, output, tag, rule):
    import scipy

    ch.check_plan()
    assert ppe.digest(ch.HERE.parents[1] / "prereg/v4_rank_margin.md") == PLAN
    frozen = output / "champions" / "check.json"
    assert ppe.digest(frozen) == ranks.FREEZE
    names, b = ch.problem(root, tag, rule)
    slug = tag + "_" + rule
    source = output / "champions" / (slug + ".json")
    assert json.loads(frozen.read_bytes())["checked"][slug]["source"] == ppe.digest(
        source
    )
    old = json.loads(source.read_bytes())
    assert old["names"] == names and old["original"] == ch.record(b, b["original"])
    reverse_order = np.argsort(-np.array(old["original"]["points"]), kind="stable")[
        ::-1
    ]
    d = -np.diff(b["p"][:, reverse_order], axis=1)
    cache = {}
    reverse = gaps(b, d, cache, "reverse", True)
    print(slug, "reversal", reverse["lower"], reverse["upper"], flush=True)
    out = dict(
        task=tag,
        rule=rule,
        den=b["den"],
        names=names,
        reference=ppe.digest(source),
        reverse=reverse,
        plan=PLAN,
        program=ppe.digest(__file__),
        scipy=scipy.__version__,
        support=[ppe.digest(k.__file__) for k in (ch, ppe, ranks)],
    )
    people = []
    with np.load(root / "champions" / (slug + ".npz"), allow_pickle=False) as controls:
        for j, r in enumerate(old["targets"]):
            y = controls["best_" + str(j)]
            assert ch.digest(y) == r["best"]["fingerprint"]
            prior = (y + b["start"], r["upper"], r["certificate"])
            d = b["p"][:, j, None] - np.delete(b["p"], j, axis=1)
            table = gaps(b, d, cache, "leader_" + str(j), False, prior)
            people.append(table)
            print(slug, j, table["lower"], table["upper"], flush=True)
    out.update(winners=people, headlines=summarize(people, b))
    if tag == "gpqa":
        rng = np.random.default_rng(SEED)
        samples = []
        for i in range(REP):
            order = rng.permutation(len(names))
            d = -np.diff(b["p"][:, order], axis=1)
            chosen, u, proof = maximum(b, d)
            samples.append(
                dict(
                    order=order.tolist(),
                    lower=int(d[chosen].sum(0).min()),
                    upper=u,
                    proof=proof,
                    witness=ch.record(b, chosen),
                )
            )
            cache["sample_" + str(i)] = chosen - b["start"]
        out.update(permutations=samples, seed=SEED)
    ch.store(root / "margins", slug, cache)
    file = output / "margins" / (slug + ".json")
    file.parent.mkdir(exist_ok=True, parents=True)
    for name, x in out["headlines"].items():
        print(
            slug,
            name,
            len(x["feasible"]),
            len(x["possible"]),
            x.get("edit_lower"),
            x.get("edit_upper"),
        )
    if file.exists():
        assert json.loads(file.read_bytes()) == out
    else:
        file.write_text(
            json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("tag", choices=ch.PANELS)
    cli.add_argument("--rule", choices=ch.MODES, default="official")
    run(**vars(cli.parse_args()))
