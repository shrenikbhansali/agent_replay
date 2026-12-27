"""Development-only decomposition of releases under unrestricted generation."""

from itertools import product

import numpy as np

from tiebench import load_json, save_json, sha256_file
from . import ARCHIVE, ROOT, REPORT
from .report_parity import intstats, summary

PLAN = ROOT / "prereg/v4_writers.md"
SETS = {
    "bird": ("e81_bird_sameslot", "ms24", "k2_same_slot", "primary_I", 934, "db_id"),
    "lcb": (
        "e82_lcb_upgrade",
        "in_domain_dev",
        "readers",
        "primary_upgrade_interaction",
        221,
        "contest_id",
    ),
}
READERS = ("qwen3", "o37")
VIEWS = ("orig_s1", "orig_s2", "upg_s1", "upg_s2")
ARMS = ("first", "last")


def input_data(task, reader):
    subdir, report, key, prim, n, group = SETS[task]
    base = ROOT / "results/oral" / subdir
    folder = ARCHIVE / "runs/oral" / subdir
    p = base / f"summary_{report}.json"
    seal = load_json(base / f"checked_{report}.json")
    assert seal["verified"] and sha256_file(p) == seal["summary_sha256"]
    card = load_json(p)
    sql = task == "bird"
    if not sql:
        assert card["eval_split"] == "dev"
    panel = card[key][reader]
    ref = panel[prim]["I_full_workload_pp"]
    assert ref["n_items"] == n and ref["n_seeds"] == 3
    seeds = panel["arms"]["first"]["seeds"]
    assert seeds == panel["arms"]["last"]["seeds"]
    score = "scores" if sql else "scores_stage2"
    grades = (
        ("ok_qwen3", "ok_o37", "ok_upg") if sql else ("ok_incumbent", "ok_anchor", "ok_replacement")
    )
    fingerprints = {}
    data = {}
    profile = None
    for arm, seed in product(ARMS, seeds):
        run = f"k2_ms24_{reader}_{arm}_s{seed}" if sql else f"lcb_in_domain_{reader}_{arm}_s{seed}__dev"
        verify = load_json(folder / run / "checked.json")
        assert verify["verified"] and verify["run_id"] == run
        if not sql:
            assert verify["eval_split"] == "dev"
        path = folder / run / f"{score}.json"
        fingerprints[run] = sha256_file(path)
        assert fingerprints[run] == verify[f"{score}_sha256"] == card["checked_score_digests"][run]
        d = load_json(path)
        for view in VIEWS:
            identity = [(r["id"], r[group], *(r[k] for k in grades)) for r in d[view]]
            if profile is None:
                profile = identity
                assert len(set(t[0] for t in profile)) == len(profile) == n
            assert identity == profile
        data[arm, seed] = d

    def flags(field):
        mat = np.array(
            [[[[r[field] for r in data[a, j][v]] for v in VIEWS] for j in seeds] for a in ARMS]
        )
        assert np.isin(mat, [0, 1]).all()
        return mat.astype(int).reshape(2, len(seeds), 2, 2, n)

    y = flags("correct" if sql else "all_pass")
    copied = None if sql else np.maximum(flags("exact_copy_slot1"), flags("exact_copy_slot2"))
    components = np.array([t[2:] for t in profile]).T
    clusters = np.array([str(t[1]) for t in profile])
    assert len(np.unique(clusters)) == ref["n_clusters"]
    return (
        dict(
            task=task,
            reader=reader,
            source=seal["summary_sha256"],
            inputs=fingerprints,
            seeds=seeds,
            ref=ref,
        ),
        components,
        clusters,
        y,
        copied,
    )


def align(matrix):
    """First slot under first, second slot under last, and their two counterparts."""
    assert matrix.ndim == 4 and matrix.shape[0] == matrix.shape[2] == 2
    favored = np.stack((matrix[0, :, 0], matrix[1, :, 1]))
    other = np.stack((matrix[0, :, 1], matrix[1, :, 0]))
    return favored, other


def effect(matrix):
    a, b = align(matrix)
    return (a - b).mean(axis=0)


def decompose(components, clusters, y, copied, draws=10000):
    _, count, _, _, n = y.shape
    assert y.shape == (2, count, 2, 2, n) and len(clusters) == n and components.shape == (3, n)
    assert np.isin(y, (0, 1)).all() and np.isin(components, (0, 1)).all()
    y = y.astype(int)
    old, new = y[:, :, 0], y[:, :, 1]
    fixed = (1 - old) * new
    spoiled = old * (1 - new)
    terms = dict(interaction=effect(new - old), fixes=effect(fixed), lost=effect(-spoiled))
    if copied is not None:
        assert copied.shape == y.shape and np.isin(copied, (0, 1)).all()
        cp = copied[:, :, 1].astype(int)
        terms["copied_fixes"] = effect(fixed * cp)
        terms["other_fixes"] = effect(fixed * (1 - cp))
        np.testing.assert_allclose(terms["fixes"], terms["copied_fixes"] + terms["other_fixes"])
    np.testing.assert_allclose(terms["interaction"], terms["fixes"] + terms["lost"])
    u, ix = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(141609)
    sw = rng.multinomial(count, np.ones(count) / count, size=draws) / count
    w = rng.multinomial(len(u), np.ones(len(u)) / len(u), size=draws)
    all_items = np.ones(n, dtype=int)

    def report(arr):
        return summary(*intstats(arr, (ix, all_items), w, sw))

    totals = {k: report(arr) for k, arr in terms.items()}
    parts = {}
    for group in product((0, 1), repeat=3):
        mask = (components == np.array(group)[:, None]).all(0)
        part = "".join(map(str, group))
        block = {k: report(arr * mask) for k, arr in terms.items()}
        block.update(n=int(mask.sum()), clusters=int(len(np.unique(ix[mask]))))
        if mask.any():
            cells = {}
            for i, name in enumerate(("favored", "other")):
                original = align(old)[i][:, :, mask]
                after = align(new)[i][:, :, mask]
                n0, n1 = int((1 - original).sum()), int(original.sum())
                success = int(((1 - original) * after).sum())
                failure = int((original * (1 - after)).sum())
                assert after.sum() - original.sum() == success - failure
                cells[name] = dict(
                    before_pct=float(original.mean() * 100),
                    after_pct=float(after.mean() * 100),
                    failed_before=n0,
                    passed_before=n1,
                    fixes=success,
                    losses=failure,
                    fix_rate=success / n0 if n0 else None,
                    loss_rate=failure / n1 if n1 else None,
                )
            block["outcomes"] = cells
        parts[part] = block
    assert sum(x["n"] for x in parts.values()) == n
    for key in terms:
        np.testing.assert_allclose(
            np.sum([x[key]["per_seed"] for x in parts.values()], axis=0),
            totals[key]["per_seed"],
            atol=1e-10,
        )
    return {"totals": totals, "cells": parts, "n": n, "draws": draws}


def main():
    for task, reader in product(SETS, READERS):
        meta, *args = input_data(task, reader)
        result = decompose(*args)
        ref = meta.pop("ref")
        for k in ("point", "per_seed"):
            np.testing.assert_allclose(result["totals"]["interaction"][k], ref[k], atol=1e-10)
        d = {
            "plan": sha256_file(PLAN),
            "encoding": ["incumbent", "fixed", "replacement"],
            **meta,
            **result,
        }
        save_json(REPORT / "writers" / f"{task}_{reader}.json", d, overwrite=True)
        print(task, reader, "total", round(ref["point"], 3))
        for key, cell in result["cells"].items():
            print(
                key,
                cell["n"],
                [
                    round(v, 3)
                    for v in (
                        cell["interaction"]["point"],
                        *cell["interaction"]["ci95"],
                        cell["fixes"]["point"],
                        cell["lost"]["point"],
                    )
                ],
            )


if __name__ == "__main__":
    main()
