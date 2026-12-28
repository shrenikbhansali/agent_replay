"""Reconstruct both orders of each solver pairing and compare blind selectors."""

import argparse
from itertools import product
import numpy as np
from tiebench import model_path, sha256_file, load_json, save_json
from . import two_data as d, two_run, two_metrics as m

GROUPS = dict(
    opp=("oppF", "oppL"),
    control=("oppF", "oppL", "base", "sym"),
    log=("F", "L", "Lottery"),
)


def collect(task, reader, panel, group, n):
    from transformers import AutoTokenizer

    mode = "python" if task == "apps" else "sql"
    seeds = (d.logged if group == "log" else d.matched).SEEDS[:n]
    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    p, _, _ = d.bank(task, panel)
    rows, info = d.dataset(mode, task, reader, panel, tok)
    lengths = np.array([[len(t) for t in body] for _, body, _, _ in rows])
    eligible = np.array([j is not None and not beyond for _, _, j, beyond in rows])
    names = d.PAIRS[panel][mode]
    evidence = {}
    scores = {}
    common = {}
    for arm in GROUPS[group]:
        values = []
        for seed in seeds[:1] if arm == "base" else seeds:
            folder, cfg, _, _, _, registration = two_run.contract(
                mode, reader, arm, seed, panel
            )
            assert info == registration["tasks"][task] and info["bank"] == p.hashes
            path = d.HOME / "checks" / (folder.name + ".json")
            proof = load_json(path)
            assert proof["record"] == sha256_file(folder / "complete.json")
            assert proof["config"] == cfg and proof["verified"]
            gh = load_json(folder / "complete.json")
            assert (
                gh["config"] == cfg
                and gh["job"] == proof["job"]
                and proof["tasks"] == gh["tasks"]
            )
            if arm != "base":
                assert proof["train"]["initial"] == gh["train"]["initial"]
                assert proof["train"]["final"] == gh["train"]["final"]
                assert (
                    common.setdefault(seed, proof["train"]["initial"])
                    == proof["train"]["initial"]
                )
            raw = folder / f"{task}_{proof['job']}.json"
            assert proof["tasks"][task]["raw"] == sha256_file(raw)
            vals = load_json(raw)
            two_run.check_values(rows, vals)
            values.append(m.unpack(vals, lengths))
            evidence[folder.name] = sha256_file(path)
        scores[arm] = np.stack(values)
    return p, names, list(seeds), scores, lengths, eligible, info, evidence


def report(task, reader, panel, group, n, check):
    p, names, seeds, scores, lengths, eligible, info, evidence = collect(
        task, reader, panel, group, n
    )
    conditions = dict(pair=GROUPS[group][:2])
    conditions.update({a: (a,) for a in GROUPS[group][2:]})
    fields = ("pass", "replay", "strict") if task == "apps" else ("success", "strict")
    results = {}
    signal = np.stack([p.signal[t] for t in names])
    for f in fields:
        ok = np.array([[int(x[f]) for x in p.by_model[t]] for t in names])
        if f == fields[0]:
            assert np.array_equal(ok, np.stack([p.ok[t] for t in names]))
        results[f] = {}
        for label, arms in conditions.items():
            z = np.stack([scores[a] for a in arms])
            values = m.summary(z, arms, ok, signal, lengths, eligible, p.cluster)
            results[f][label] = values
            v = values["tests"]
            print(
                task,
                reader,
                panel,
                n,
                label,
                f,
                *(
                    round(v[k]["point"], 2) if v[k] else None
                    for k in ("gain", "balanced", "displaced", "fixed_A", "fixed_B")
                ),
            )
    # Reference agreement in A/B coordinates. Count both-tied as
    # agreement, not as two independent random half-picks.
    agreement = {}
    for a, b in product(conditions["pair"], GROUPS[group][2:]):
        aa, bb = [np.sign(scores[z][:, 0].mean(1)) for z in (a, b)]
        assert aa.shape == (n, len(eligible)) and bb.shape[1] == aa.shape[1]
        both = (aa != 0) & (bb != 0)
        agreement[a + "_" + b] = dict(
            exact=int((aa == bb).sum()),
            count=int(aa.size),
            tied=int(((aa == 0) & (bb == 0)).sum()),
            both_decisive=int(both.sum()),
            matched_decisive=int(((aa == bb) & both).sum()),
        )
    card = dict(
        task=task,
        reader=reader,
        panel=panel,
        pair=list(names),
        seeds=seeds,
        group=group,
        contract=info,
        receipt=evidence,
        protocol=d.LOCK,
        report=sha256_file(__file__),
        metrics=sha256_file(m.__file__),
        results=results,
        primary=fields[0],
        agreement=agreement,
    )
    path = d.HOME / f"{task}_{reader}_{panel}_{group}_{n}s.json"
    if not check:
        save_json(path, card)
    assert load_json(path) == card
    print(sha256_file(path))


if __name__ == "__main__":
    z = argparse.ArgumentParser(description=__doc__)
    z.add_argument("task", choices=("bird", "spider", "apps"))
    z.add_argument("reader", choices=d.READERS)
    z.add_argument("panel", choices=d.PANEL)
    z.add_argument("group", choices=GROUPS)
    z.add_argument("n", type=int, choices=(1, 3))
    z.add_argument("--check", action="store_true")
    report(**vars(z.parse_args()))
