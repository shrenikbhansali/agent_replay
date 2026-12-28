"""Evaluate the interaction between two choices while holding numerical histories fixed."""

from itertools import product

import argparse
import numpy as np
from tiebench import sha256_file, load_json, save_json
from . import (
    bills as d,
    bills_run as run,
    bills_check as audit,
    crossed_stats,
)

OUT = audit.OUT
FIRST = d.ARMS[:2]
NEXT = d.ARMS[2:4]


def read(reader, seeds, arms):
    hashes, values = {}, {}
    starts = {s: set() for s in seeds}
    ends = {s: set() for s in seeds}
    source = sha256_file(run.BANK)
    for arm in arms:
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
    assert all(len(starts[s]) == 1 and len(ends[s]) == len(arms) for s in seeds)
    return values, hashes


def effects(rows):
    metrics = {}
    idx = list(product(range(2), repeat=3))

    def cube(x, label):
        return np.stack([x[label + "_" + str(i) + str(b) + str(r)] for i, b, r in idx])

    sign = np.array([-1, 1] * 4)[:, None, None]

    # Axes are A identity, B display and alignment of the two correct positions.
    def diff(x, label, mask=1):
        return 2 * np.mean(sign * cube(x, label) * mask, axis=0)

    def flat(x, prefix):
        return sum(x[prefix + str(i) + str(j)] for i, j in d.PAIR) / 4

    for arm, v in rows.items():
        pre = arm + "_"
        for i, j in d.PAIR:
            metrics[pre + f"bind{i}{j}"] = v[f"bind{i}{j}"]
        metrics[pre + "bind"] = flat(v, "bind")
        metrics[pre + "direct"] = flat(v, "direct")
        for name in ("main", "double", "clean"):
            for what in ("final", "format", "wrong", "same", "opposite"):
                metrics[pre + "free_" + name + "_" + what] = (
                    sum(v[f"free_{name}_{i}{j}_{what}"] for i, j in d.PAIR) / 4
                )
        for tag in (
            "final",
            "valid",
            "error",
            "wrong",
            "format",
            "joint",
            "operands",
            "covered",
            "two_correct",
            "two_valid",
            "two_wrong",
            "two_attached",
            "two_bad",
            "first",
            "first_wrong",
            "second",
            "second_wrong",
        ):
            metrics[pre + tag] = cube(v, tag).mean(0)
            metrics[pre + "gap_" + tag] = diff(v, tag)
        for tag in ["final", "wrong", "first"]:
            metrics[pre + "position_" + tag] = 2 * (
                cube(v, tag) * (2 * cube(v, "valid_front") - 1)
            ).mean(0)
        for flag in ("display_a", "forced_front", "valid_front", "two_clamped"):
            assert (cube(v, flag).sum(0) == 4).all()
        for tag in (
            "final",
            "wrong",
            "joint",
            "operands",
            "wrong_offer",
            "wrong_base",
            "wrong_rewrite",
        ):
            metrics[pre + "implicated_" + tag] = 2 * (
                (sign == (-1 if arm.startswith("Same") else 1)) * cube(v, tag)
            ).mean(0)
    for code, pair in [("C", FIRST), ("Next", NEXT)]:
        if pair[0] not in rows:
            continue
        a, b = [rows[k] for k in pair]

        def contrast(label, mask=1):
            return (diff(a, label, mask) - diff(b, label, mask)) / 2

        for tag in (
            "final",
            "valid",
            "error",
            "wrong",
            "format",
            "joint",
            "operands",
            "two_valid",
            "two_wrong",
            "two_attached",
            "two_bad",
            "two_correct",
            "first",
            "first_wrong",
            "second",
            "second_wrong",
            "lo",
        ):
            v = contrast(tag)
            metrics[code + "_" + tag] = (
                -v
                if tag
                in (
                    "error",
                    "wrong",
                    "joint",
                    "operands",
                    "two_wrong",
                    "two_bad",
                    "first_wrong",
                    "second_wrong",
                )
                else v
            )
        for k in (0, 1):
            for label, cond in (
                ("identity", np.array([i for i, b, r in idx])[:, None, None] == k),
                ("B", np.array([b for i, b, r in idx])[:, None, None] == k),
                ("A", cube(a, "display_a") == k),
            ):
                metrics[code + "_" + label + str(k)] = contrast("final", cond * 2)
            sel = 2 * (cube(a, "two_clamped") == k)
            for field in ("two_attached", "two_bad", "two_correct"):
                metrics[code + "_" + field + str(k)] = contrast(field, sel)
        # All unobserved mass against the contrast, without renormalizing.
        for label, lw, hi in (("lower", "lo", "hi"), ("upper", "hi", "lo")):
            metrics[code + "_" + label] = np.mean(
                sign
                * (
                    np.where(sign == 1, cube(a, lw), cube(a, hi))
                    - np.where(sign == 1, cube(b, hi), cube(b, lw))
                ),
                axis=0,
            )
        for label, flag in [("aligned", 1), ("mirror", -1)]:
            for kind, yes, no in [
                ("path", "valid", "wrong"),
                ("total", "final", "error"),
                ("edited", "valid", "joint"),
            ]:
                u = np.where(sign == flag, cube(a, yes), cube(a, no))
                v = np.where(sign == flag, cube(b, no), cube(b, yes))
                hit = (u * v)[::2] * (u * v)[1::2]
                metrics[f"{code}_{label}_{kind}"] = hit.mean(0)
                metrics[f"{code}_any_{label}_{kind}"] = hit.max(0)
        metrics[code + "_reversals"] = (
            metrics[code + "_aligned_path"] - metrics[code + "_mirror_path"]
        )
        assert np.all(metrics[code + "_upper"] >= metrics[code + "_lower"] - 1e-7)
        assert all(
            np.allclose(
                metrics[code + "_final"],
                (metrics[code + "_" + label + "0"] + metrics[code + "_" + label + "1"])
                / 2,
            )
            for label in ("identity", "A", "B")
        )
        assert np.allclose(
            metrics[code + "_final"],
            (metrics[pair[0] + "_gap_final"] - metrics[pair[1] + "_gap_final"]) / 2,
        )
    if NEXT[0] in rows:
        metrics["C_specific"] = metrics["C_final"] - metrics["Next_final"]
    return metrics


def evaluate(reader, stage, check=False):
    seeds = d.SEEDS if stage == "all" else d.SEEDS[:1]
    arms = d.ARMS[:2] if stage == "pair" else d.ARMS
    data, inputs = read(reader, seeds, arms)
    metrics = effects(data)
    rec = crossed_stats.summary(metrics, list(range(d.SIZE)), rng=175019)
    res = rec["stats"]

    def passes(tag):
        return res[tag]["ci975"][0] > 0 and min(res[tag]["by_fit"]) > 0

    criteria = dict(
        final=passes("C_final"),
        wrong_triple=passes("C_wrong"),
        both=all(res["C_identity" + str(j)]["mean"] > 0 for j in (0, 1)),
        reversals=res["C_reversals"]["mean"] > 0,
    )
    positive = stage == "all" and all(criteria.values())
    rec.update(
        reader=reader,
        stage=stage,
        inputs=inputs,
        protocol=d.PLAN,
        source=sha256_file(__file__),
        sampler=sha256_file(crossed_stats.__file__),
        required=criteria,
        positive=positive,
        specific=positive and res["C_specific"]["ci975"][0] > 0,
        sampling=positive and res["C_lower"]["ci975"][0] > 0,
        execution=all(
            res[f"{a}_bind{i}{j}"]["mean"] >= 80 for a in FIRST for i, j in d.PAIR
        ),
        tracking=all(res[a + "_implicated_operands"]["mean"] >= 5 for a in FIRST),
    )
    f = OUT / (reader + "_" + stage + ".json")
    if not check and not f.exists():
        save_json(f, rec)
    assert load_json(f) == rec
    print(
        f.stem,
        {
            k: round(res[k]["mean"], 3)
            for k in [
                "C_final",
                "C_wrong",
                "C_mirror_path",
                "C_aligned_path",
                "Same_bind",
                "Opposite_bind",
            ]
        },
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("reader", choices=d.READERS)
    a.add_argument("stage", choices=("pair", "screen", "all"))
    a.add_argument("--check", action="store_true")
    evaluate(**vars(a.parse_args()))
