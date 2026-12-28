"""Verify the per-fit single-pass receipts and reconstruct the registered estimands."""

import argparse

import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import ROOT, single_data as ds, single_stats as st, single_pass as fit
from .cross_metrics import clean
from .report_names import read

SETS = {
    "core": ("F", "L", "SF", "SL"),
    "lottery": ds.ARMS[:5],
    "reverse": ds.ARMS[:7],
    "deletion": ds.ARMS[:11],
    "all": ds.ARMS,
}


def collect(task, reader, n, group):
    p, _, _, ix = ds.sample_bank(task)
    mode = "python" if task == "apps" else "sql"
    fields = ("pass", "replay") if mode == "python" else ("success", "strict")
    bank = list(ds.PAIR[mode])
    grades = {f: {} for f in fields}
    evidence = {}
    copies = {}
    shared = {}
    prompts = None
    x, y = [np.array([clean(z) for z in p.proposals[k]], object) for k in bank]
    for arm in SETS[group]:
        signals = []
        literal = []
        for seed in ds.SEEDS[:n]:
            root, cfg = ds.station(mode, reader, arm, seed)
            (out, text), (proof, initial), tokens, digest = read(
                p, ix, task, mode, reader, arm, seed, ds
            )
            archived = load_json(root / "complete.json")
            checked = load_json(root / "checked.json")
            assert archived["design"] == sha256_file(ds.__file__) and archived[
                "program"
            ] == sha256_file(fit.__file__)
            assert archived["runtime"] == sha256_file(ROOT / "src/v4/crossover.py")
            protocol = load_json(ds.enrollment(mode, reader, seed))
            assert protocol["arms"][arm] == dict(config=cfg, contract=proof)
            assert (
                proof["n"] == ds.POPULATION[mode] and proof["steps"] * 4 == proof["n"]
            )
            assert (
                initial
                == archived["train"]["initial"]
                != checked["train"]["final"]
                == archived["train"]["final"]
            )
            assert len(archived["train"]["losses"]) == proof["steps"]
            assert tokens == [
                protocol["views"][task + "_" + k]["tokens"] for k in ds.VIEWS
            ]
            assert tokens == (prompts if prompts is not None else tokens)
            prompts = tokens
            match = (initial, proof["prompt_digest"], proof["steps"])
            assert shared.setdefault(seed, match) == match
            if arm in ("SF", "SL", "RF", "RL", "DF", "DL", "NF", "NL"):
                same = protocol["arms"][arm[-1]]["contract"]
                assert all(
                    proof[k] == same[k]
                    for k in ("n", "target_digest", "total_answers", "total_context")
                )
            evidence[f"{arm}_{seed}"] = dict(
                digest=digest,
                training=checked["train"],
                evaluation=checked["costs"][task],
                id=checked["job"],
                verifier=checked["verifier"],
            )
            values = np.array(
                [[[z[f] for z in out[k]] for k in ds.VIEWS] for f in fields], int
            )
            signals.append(values)
            returned = np.array([[clean(z) for z in text[k]] for k in ds.VIEWS], object)
            literal.append(((returned == x) | (returned == y)) & (returned != ""))
        for k, f in enumerate(fields):
            grades[f][arm] = np.stack(signals)[:, k]
        copies[arm] = np.array(literal)
    return p, bank, grades, copies, evidence


def report(task, reader, n, group, check):
    p, bank, grades, copies, evidence = collect(task, reader, n, group)
    primary, other = grades
    signal = np.array([p.signal[a] for a in bank], int)
    results = {}
    for f in (primary, other):
        ok = np.array([[z[f] for z in p.by_model[a]] for a in bank], int)
        if f == primary:
            assert np.array_equal(ok, np.array([p.ok[a] for a in bank]))
        result = st.outcomes(grades[f], ok, signal, p.cluster)
        results[f] = result
        for m, z in result["contrasts"].items():
            print(
                task,
                reader,
                f,
                m,
                "mean/worst/effect",
                *(
                    round(z[k]["point"], 3) if k in z else "-"
                    for k in ("mean", "worst", "effect")
                ),
                flush=True,
            )
    copy = {}
    for arm, x in copies.items():
        yes = grades[primary][arm]
        copy[arm] = dict(
            total=int(x.sum()),
            correct=int((x * yes).sum()),
            cases=int(x.size),
            fraction_by_seed=x.mean((1, 2)).tolist(),
        )
    data = dict(
        protocol=ds.PROTOCOL,
        inputs=p.hashes,
        verified=True,
        task=task,
        reader=reader,
        series=group,
        seeds=list(ds.SEEDS[:n]),
        subjects=bank,
        program=sha256_file(__file__),
        estimates=sha256_file(st.__file__),
        results=results,
        primary=primary,
        decisions=st.decisions(results[primary]),
        copies=copy,
        evidence=evidence,
    )
    out = ds.OUT / f"{task}_{reader}_{group}_{n}s.json"
    if check or out.exists():
        assert load_json(out) == data
    else:
        print(save_json(out, data))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=("apps", "bird", "spider"))
    cli.add_argument("reader", choices=ds.READERS)
    cli.add_argument("--n", type=int, choices=(1, 3), default=3)
    cli.add_argument("--group", choices=SETS, default="core")
    cli.add_argument("--check", action="store_true")
    report(**vars(cli.parse_args()))
