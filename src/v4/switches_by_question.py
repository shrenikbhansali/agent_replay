"""Recount the opposed six-outcome pattern from verified grade bits, deduplicating questions.

The original per-bank report and its database/cluster bootstrap remain primary.
This is a separate check with no natural-language outputs or fitted predictors.
"""

import argparse
from itertools import product

import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import REPORT, RUN, crossover, crossover_lock as cl, sql_runs as sql


def events(solo, assisted, proposals, visible):
    """Two readers x seeds x two conventions x [two orders x] questions."""
    assert solo.ndim == 4 and solo.shape[0] == solo.shape[2] == 2
    assert assisted.shape == (*solo.shape[:-1], 2, solo.shape[-1])
    assert proposals.shape == visible.shape == (2, solo.shape[-1])
    assert all(np.isin(t, (0, 1)).all() for t in (solo, assisted, proposals, visible))
    f1, f2 = assisted[:, :, 0].transpose(2, 0, 1, 3)
    l1, l2 = assisted[:, :, 1].transpose(2, 0, 1, 3)
    a, b = proposals
    both = solo.all(axis=2) & (a != b)
    # Both writers must be correct alone, each must switch, and they must disagree.
    opposite = both & (f1 != f2) & (l1 != l2) & (f1 != l1)
    moves = dict(both=both, positive=opposite & (f1 == a), reverse=opposite & (f1 == b))
    for key, old in list(moves.items()):
        moves[key + "_eligible"] = old & visible.all(axis=0)
    return moves


def overlap(z):
    assert z.dtype == bool and z.ndim == 3 and z.shape[0] == 2
    any_seed = z.any(1)
    frequency = np.bincount(z.sum((0, 1)), minlength=2 * z.shape[1] + 1)
    assert (frequency @ np.arange(len(frequency))) == z.sum()
    assert any_seed.any(0).sum() == sum(frequency[1:])
    return dict(
        count=int(z.sum()),
        by_reader_seed=z.sum(2).tolist(),
        distinct=int(any_seed.any(0).sum()),
        repeated_readers=int(any_seed.all(0).sum()),
        any_seed=any_seed.sum(1).tolist(),
        all_seeds=z.all(1).sum(1).tolist(),
        histogram=frequency.tolist(),
    )


def receipt(path, report, reader, arm, rep, mode, assisted):
    proof = load_json(path / "checked.json")
    assert proof["verified"] and load_json(report) == proof
    cfg = proof["config"]
    assert (cfg["reader"], cfg["arm"], cfg["rep"]) == (reader, arm, rep)
    assert proof["manifest"] == sha256_file(path / "complete.json")
    assert proof["grades"] == sha256_file(path / "grades.json")
    if assisted:
        assert mode == "sql" and cfg["forecast"] == sql.DIGEST == sha256_file(cl.FILE)
    else:
        assert (
            mode == cfg["mode"]
            and not cfg["probe"]
            and cfg["protocol"] == crossover.DIGEST
        )
        assert proof["verifier"] not in proof["jobs"]
    return load_json(path / "grades.json"), sha256_file(report)


def sources(mode, n):
    proofs, cache = {}, {}
    for reader, rep, arm in product(cl.MODELS, range(1, n + 1), ("first", "last")):
        k = cl.key(mode, reader, arm, rep)
        folder = cl.FOLDER / "write" / k
        y, proofs[k] = receipt(
            folder,
            REPORT / "crossover/checks" / (k + ".json"),
            reader,
            arm,
            rep,
            mode,
            False,
        )
        if mode == "sql":
            folder = RUN / sql.TAG / f"{reader}_{arm}_{cl.SEEDS[mode]+rep-1}"
            z, proofs[folder.name] = receipt(
                folder,
                REPORT / sql.TAG / (folder.name + ".json"),
                reader,
                arm,
                rep,
                mode,
                True,
            )
            for t in cl.SPLITS[mode]:
                assert list(y[t]) == ["solo"]
                y[t].update(z[t])
        cache[reader, rep, arm] = y
    return cache, proofs


def extract(bank, cache, task, n, field, names):
    ids = crossover.ids(bank)
    assert len(set(ids)) == len(ids)

    def get(series):
        assert [x["id"] for x in series] == ids
        return [x[field] for x in series]

    def bits(view):
        return np.array(
            [
                [
                    [get(cache[r, j, a][task][view]) for a in ("first", "last")]
                    for j in range(1, n + 1)
                ]
                for r in cl.MODELS
            ],
            int,
        )

    a, b, c = names
    solo = bits("solo")
    answer = {}
    for m in (a, b):
        assisted = np.stack([bits(m + f"_{s}") for s in range(2)], axis=-2)
        proposals = np.array([get(bank.by_model[k]) for k in (m, c)], int)
        visible = np.array([bank.signal[k] for k in (m, c)], int)
        answer[m] = events(solo, assisted, proposals, visible)
    answer["intersection"] = {k: answer[a][k] & answer[b][k] for k in answer[a]}
    return answer


def audit(task, n, field, scores):
    """Check the primary reporter's per-seed counts when available."""
    refs = {}
    for index, r in enumerate(cl.MODELS):
        for use in sorted({1, n}):
            path = REPORT / "crossover" / f"{task}_{r}_{use}s.json"
            if not path.exists():
                continue
            d = load_json(path)
            assert d["lock"] == sha256_file(cl.LOCK) and d["seeds"] == use
            for name, by in d["results"][field].items():
                for k, z in scores[name].items():
                    ref = by["six"][k]
                    np.testing.assert_array_equal(z[index, :use].sum(1), ref["counts"])
                    assert int(z[index, :use].any(0).sum()) == ref["any_seed"]
                    assert int(z[index, :use].all(0).sum()) == ref["all_seeds"]
            refs[path.name] = sha256_file(path)
    return refs


def run(mode, n):
    assert sha256_file(cl.PROTOCOL) == cl.PRE
    assert sha256_file(cl.LOCK) == crossover.DIGEST
    fields = ("success", "strict") if mode == "sql" else ("pass", "strict", "replay")
    names = cl.PAIR if mode == "sql" else cl.PY_PAIR
    tasks = cl.SPLITS[mode]
    cache, proofs = sources(mode, n)
    panels = {name: crossover.bank(name) for name in tasks}
    links, output = {}, {}
    for field in fields:
        archive = {}
        for task, p in panels.items():
            q = extract(p, cache, task, n, field, names)
            links.update(audit(task, n, field, q))
            archive[task] = q
        combined = {}
        for m in (*names[:2], "intersection"):
            data = {
                k: np.concatenate([archive[t][m][k] for t in tasks], axis=-1)
                for k in archive[tasks[0]][m]
            }
            combined[m] = {k: overlap(z) for k, z in data.items()}
            print(
                mode,
                n,
                field,
                m,
                *[combined[m][k]["count"] for k in ("both", "positive", "reverse")],
                combined[m]["positive"]["histogram"],
            )
        archive = {
            t: {m: {k: overlap(z) for k, z in v.items()} for m, v in sc.items()}
            for t, sc in archive.items()
        }
        output[field] = dict(panels=archive, combined=combined)
    q = sum(len(p.rows) for p in panels.values())
    record = dict(
        mode=mode,
        readers=list(cl.MODELS),
        seeds=n,
        solvers=list(names),
        questions=q,
        comparisons=2 * n * q,
        primary=links,
        panels={k: v.hashes for k, v in panels.items()},
        receipts=proofs,
        plan=cl.PRE,
        lock=crossover.DIGEST,
        script=sha256_file(__file__),
        results=output,
    )
    path = REPORT / "crossover" / f"occurrence_{mode}_{n}s.json"
    if path.is_file():
        # The primary reports may have been signed after the first descriptive tally.
        d = load_json(path)
        for k, v in d["primary"].items():
            assert links[k] == v
        assert dict(d, primary=links) == record
    else:
        save_json(path, record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=cl.SPLITS)
    cli.add_argument("--n", type=int, required=True, choices=(1, 2, 3))
    run(**vars(cli.parse_args()))
