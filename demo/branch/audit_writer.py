"""Recalculate paired errors and simple effects from anonymous frequency tables."""

from collections import Counter
from pathlib import Path
import hashlib
import argparse
import json

import numpy as np
import production as core
import examples


FILES = Path(__file__).parent
FACTORS = {
    "suffix_first": ("allF", "oppL"),
    "suffix_last": ("oppF", "allL"),
    "root_first": ("allF", "oppF"),
    "root_last": ("oppL", "allL"),
}


def check_mask(weights, replies, first, tail):
    a, b = replies
    y = [a, a, b, b]
    first_bad = next((i for i, (x, z) in enumerate(zip(a, b)) if x != z), None)
    assert len(weights) == 4
    for i, (t, w) in enumerate(zip(y, weights, strict=True)):
        assert len(t) == len(w)
        for j, value in enumerate(w):
            active = None
            if first_bad is not None:
                if j == first_bad:
                    active = first
                if j > first_bad:
                    active = tail
            target_front = i in (0, 3)
            expect = 1 if active is None else 2 * int(target_front == active)
            assert value == expect, (i, j, value, expect)
    for k in (0, 2):
        assert all(x + y == 2 for x, y in zip(weights[k], weights[k + 1], strict=True))


def exercise(replies):
    a, b = replies
    groups, proof = core.design(
        [("a", [7], [8], a, b, "tie"), ("b", [2], [4], a, a, "only0")]
    )
    aligned = core.assemble(groups, "allF")
    opposed = core.opposing(aligned, proof)
    weights = {k: [z for _, _, z in core.assemble(groups, k)] for k in core.ARMS}
    weights["oppF"] = opposed
    weights["oppL"] = [[2 - x for x in line] for line in opposed]
    (_, _, j) = core.credit_masks(a, b, True)
    assert a[:j] == b[:j] and a[j] != b[j]
    for name, z in weights.items():
        assert sum(map(sum, z)) == proof["total_answers"]
        check_mask(z[4:], (a, a), None, None)
        if name.startswith("next"):
            for i, (u, v) in enumerate(
                zip(z[:4], weights["fork" + name[-1]][:4], strict=True)
            ):
                shift = [1] * len(u)
                if j + 1 < min(len(a), len(b)):
                    shift[j + 1] = v[j]
                assert u == shift
        else:
            front = name.endswith("F")
            both = name[:3] in ("all", "opp")
            first = front if both or name.startswith("fork") else None
            tail = (
                not front
                if name.startswith("opp")
                else front
                if both or name.startswith("tail")
                else None
            )
            check_mask(z[:4], replies, first, tail)
    damaged = [x.copy() for x in opposed[:4]]
    damaged[0][j] = 0
    try:
        check_mask(damaged, replies, True, False)
    except AssertionError:
        pass
    else:
        raise AssertionError("Damaged supervision accepted")
    return j


def fixtures(data, models, show):
    examples.fixed_examples()
    docs = examples.build(
        core.render_sql_prompt,
        core._render_unaided_prompt,
        core._render_sd,
        core._render_unaided,
    )
    if show:
        print(json.dumps(docs, indent=2))
    for key, item in data.items():
        tok = None
        if models:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(
                models / key, local_files_only=True, trust_remote_code=False
            )
            assert tok.eos_token_id == item["eos"]
        for mode, t in item["tasks"].items():
            example = docs[mode]
            assert core.hx(example) == t["templates"]
            a, b = t["replies"]
            assert a[-1] == b[-1] == item["eos"]
            if models:
                assert [core.response(tok, mode, z) for z in example["bodies"]] == [
                    a,
                    b,
                ]
                assert (
                    core.hx(
                        {
                            k: core.encode(tok, key, v)
                            for k, v in example.items()
                            if k != "bodies"
                        }
                    )
                    == t["inputs"]
                )
            print(
                key,
                mode,
                "first differing response token, zero based",
                exercise([a, b]),
            )
    assert exercise([[3, 8, 2], [3, 8, 5, 2]]) == 2


def tabulate(rows):
    y = Counter()
    for n, a, b, c, d, e, f, g, h in rows:
        assert n > 0 and all(k in (0, 1) for k in (a, b, c, d, e, f, g, h))
        y["opportunities"] += n
        y["both"] += n * a * d
        # a and d are the two solo grades. b and e put the valid proposal
        # first, c and f put it last. g and h are literal failing copies.
        if a and d and (b, c, e, f) == (1, 0, 0, 1):
            y["event"] += n
            y["copies"] += n * g * h
        if a and d and (b, c, e, f) == (0, 1, 1, 0):
            y["mirror"] += n
    return y


def evidence(tasks):
    for policy in ("fork", "next"):
        totals = Counter()
        for task, x in tasks.items():
            n = x["n"]
            combined = Counter()
            families = []
            for name in x["families"]:
                seeds = x["fits"][name]["events"][policy]
                assert len(seeds) == 3
                stats = sum((tabulate(fit) for fit in seeds), Counter())
                assert stats["opportunities"] == 3 * n
                families.append(stats["event"])
                combined.update(stats)
            h = x["recurrences"][policy]
            assert sum(f for f, a, b in h) == n
            assert [sum(u[i] * u[0] for u in h) for i in [1, 2]] == families
            combined.update(
                questions=n,
                some=sum(f for f, a, b in h if a + b > 0),
                each_family=sum(f for f, a, b in h if a * b > 0),
                every=sum(f for f, a, b in h if a + b == 6),
            )
            totals.update(combined)
        print(policy, dict(totals))
        assert totals["questions"] == 957 and totals["opportunities"] == 5742
        if policy == "fork":
            assert (totals["event"], totals["copies"], totals["mirror"]) == (
                1034,
                998,
                0,
            )
            assert (totals["some"], totals["each_family"], totals["every"]) == (
                456,
                101,
                10,
            )
        else:
            assert (totals["event"], totals["mirror"]) == (2, 1)


def recalc(rows, n, clusters, rng, draws):
    """Resample compressed clusters with integer multiplicities and paired seeds."""
    counts, sizes, *changes = np.array(rows, int).T
    z = np.stack(changes, 1)
    assert len(changes) == 3 and counts.sum() == clusters and counts @ sizes == n
    assert np.all(abs(z) <= 2 * sizes[:, None]) and counts.min() > 0
    # A cluster appears as many times in the sampling population as its
    # frequency. Collapsing equal vectors leaves the bootstrap law unchanged.
    w = rng.multinomial(clusters, counts / clusters, size=draws)
    seed = rng.multinomial(3, [1 / 3] * 3, size=draws)
    boot = 100 * ((w @ z) * seed).sum(1) / (3 * (w @ sizes))
    interval = np.percentile(boot, [2.5 / 24, 100 - 2.5 / 24])
    return counts @ z, interval


def factorial(tasks, draws):
    rng = np.random.default_rng(84373)
    differences = []
    maximum = 0
    for t, q in tasks.items():
        for name, x in q["fits"].items():
            scores = {}
            for k, v in x["marginals"].items():
                solo, left, right = np.array(v, int).T
                assert np.all((np.array(v) >= 0) & (np.array(v) <= q["n"]))
                scores[k] = left - right
            for channel, (a, b) in FACTORS.items():
                each, ci = recalc(
                    x["bootstrap"][channel], q["n"], q["clusters"], rng, draws
                )
                assert np.array_equal(each, scores[a] - scores[b])
                value = 100 * each.mean() / q["n"]
                reference = x["reference"][channel]
                maximum = max(maximum, float(abs(np.array(reference) - ci).max()))
                print(
                    f"{t:7} {name:6} fixed {channel:12} {value:+7.2f} pp   "
                    f"new [{ci[0]:+6.1f}, {ci[1]:+6.1f}]   recorded [{reference[0]:+6.1f}, {reference[1]:+6.1f}]"
                )
                differences.append((channel.startswith("suffix"), value))
                if channel.startswith("suffix"):
                    assert min(each) > 0 and ci[0] > 0 and reference[0] > 0
    first = [v for a, v in differences if a]
    later = [abs(v) for a, v in differences if not a]
    assert len(first) == len(later) == 12
    assert (round(min(first), 1), round(max(first), 1), round(max(later), 1)) == (
        73.5,
        150.9,
        15.8,
    )
    print(
        f"Largest absolute difference from any recorded interval endpoint {maximum:.3f} pp"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        type=Path,
        help="Local parent with tokenizer-only qwen3 and o37 directories",
    )
    parser.add_argument(
        "--prompts",
        action="store_true",
        help="Print the illustrated templates verbatim",
    )
    parser.add_argument("--draws", type=int, default=20000)
    args = parser.parse_args()
    assert args.draws >= 10000
    for line in (FILES / "SHA256SUMS").read_text().splitlines():
        fingerprint, path = line.split("  ")
        assert hashlib.sha256((FILES / path).read_bytes()).hexdigest() == fingerprint
    summary = json.loads((FILES / "aggregates.json").read_bytes())
    fixtures(summary["examples"], args.models, args.prompts)
    evidence(summary["tasks"])
    factorial(summary["tasks"], args.draws)
