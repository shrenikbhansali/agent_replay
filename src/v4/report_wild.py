"""Common free-derivation endpoints, explicitly keyed to the second enrollment."""

import argparse
import numpy as np
from tiebench import hx, load_json, model_path, save_json, sha256_file
from . import wild_run as run
from . import wild_data as w
from . import derivation_data as d
from . import report_derivations as stats

STAGES = {
    "base": ("base",),
    "log": ("Logged", "Draw"),
    "effect": ("Early", "Late"),
    "all": (*d.ARMS, "base"),
}


def gather(reader, n, stage):
    from transformers import AutoTokenizer

    arms = STAGES[stage]
    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    test, enc, order, mapping = run.resolve(
        run.config(reader, arms[0], w.SEEDS[0])[1], tok
    )
    assert len(test) == w.bank.SIZE[1] == len({r["problem_hash"] for r in test})
    del enc
    starts, finals, raw, refs = {}, {}, {}, {}
    for arm in arms:
        items = []
        for seed in w.SEEDS[: 1 if arm == "base" else n]:
            folder, cfg, r, replies = run.material(reader, arm, seed)
            cert = load_json(run.receipt(reader, arm, seed))
            assert (
                r["job"] == cert["job"] != cert["verifier"] and r["mapping"] == mapping
            )
            assert cert["config"] == cfg and cert["output_sha"] == r["output_sha"]
            assert cert["file_sha"] == sha256_file(folder / "complete.json")
            if arm != "base":
                contract = load_json(w.enrollment(reader, seed))["train"]
                assert contract == r["train"]["contract"]
                assert starts.setdefault(seed, cert["initial"]) == cert["initial"]
                assert cert["final"] not in finals
                finals[cert["final"]] = (arm, seed)
            items.append(stats.scores(test, replies, order))
            refs[f"{arm}_{seed}"] = sha256_file(run.receipt(reader, arm, seed))
        raw[arm] = {k: np.stack([i[k] for i in items]) for k in items[0]}
    return test, raw, refs


def report(reader, n, stage, check):
    assert not (stage == "base" and n != 1)
    test, raw, refs = gather(reader, n, stage)
    exact = np.array([d.strict_eval(r) for r in test])
    assert int(exact.sum()) == load_json(w.bank.META)["exact_rational"]
    results = {}
    for k, mask, metric in (
        ("all", np.ones(len(test), bool), "pass"),
        ("rational", exact, "strict"),
    ):
        if not mask.any():
            continue
        table = stats.panel(raw, mask, metric)
        rows = [r for r, take in zip(test, mask, strict=True) if take]
        table["endpoints"] = {
            v: 100
            * sum(r["jud_idx"] == (0 if v == "first" else r["k"] - 1) for r in rows)
            / len(rows)
            for v in ("first", "last")
        }
        # Independent paired mean with no gain normalization on Logged–Draw.
        for pair in table["contrasts"]:
            a, b = pair.split("_")
            delta = raw[a][metric][:, mask] - raw[b][metric][:, mask]
            shifts = (delta[:, :, 0] - delta[:, :, 1]).mean(axis=1) * (
                100 if a == "Logged" else 50
            )
            assert np.allclose(shifts, table["contrasts"][pair]["gap"]["each"])
        results[k] = table
    out = dict(
        reader=reader,
        n=n,
        stage=stage,
        protocol=w.bank.LOCK,
        sample=sha256_file(w.bank.META),
        views=list(d.VIEWS),
        reports=[sha256_file(x) for x in (stats.__file__, __file__)],
        sources=refs,
        included=hx([r["id"] for r in test]),
        results=results,
    )
    path = w.bank.DIR / f"{reader}_{stage}_{n}s.json"
    if not check and not path.exists():
        save_json(path, out)
    assert load_json(path) == out
    print(
        reader,
        n,
        stage,
        [(a, x["gap"]["estimate"]) for a, x in results["all"]["statistics"].items()],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("n", type=int, choices=(1, 3))
    p.add_argument("stage", choices=list(STAGES))
    p.add_argument("--check", action="store_true")
    report(**vars(p.parse_args()))
