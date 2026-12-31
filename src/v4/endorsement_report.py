"""Reconstruct private judge prompts, verify scores and publish group aggregates."""

import os

import numpy as np
from tiebench import hx, load_json, save_json, sha256_file

from . import endorsement as e, endorsement_stats as stats


def reconstruct(model, domain):
    """Check all archived prompt IDs, including alternate Mistral tokenization."""
    from transformers import AutoTokenizer
    from datetime import datetime, timezone

    folder = e.paths(model, domain)
    path = folder / "meta.json"
    meta = load_json(path)
    assert meta["source"] == e.provenance(model)
    assert (model, domain) == (meta["model"], meta["domain"])
    items, counts = e.cases(domain)
    assert hx(items) == meta["population"] and counts == meta["passes"]
    tok = AutoTokenizer.from_pretrained(e.model_path(model), local_files_only=True)
    fixed = None
    # Recover the calendar string from the actual first prompt, even after midnight.
    with np.load(folder / "prompts.npz", allow_pickle=False) as disk:
        raw = dict(disk)
    assert e.c.digest(raw) == meta["arrays"]
    assert meta["letters"] == load_json(e.c.paths(model)[1])["letters"]
    day = None
    if model == "ms24":
        import re

        first = tok.decode(raw["tokens"][: raw["offset"][1]])
        found = re.search(r"\b20[0-9]{2}-[0-9]{2}-[0-9]{2}\b", first)
        day = (
            found.group()
            if found
            else datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
            .date()
            .isoformat()
        )
        tok.chat_template = tok.chat_template.replace(
            'strftime_now("%Y-%m-%d")', '"' + day + '"'
        )
        fixed = AutoTokenizer.from_pretrained(
            e.model_path(model), local_files_only=True, fix_mistral_regex=True
        )
        assert fixed.fix_mistral_regex
    ids = []
    digests = []
    changes = 0
    offset = 0
    for item in items:
        _, _, question, pair, _ = item
        chats = [
            tok.apply_chat_template(
                [{"role": "user", "content": e.prompt(domain, question, pair, *view)}],
                tokenize=False,
                **e.c.oi.chat_options(model),
            )
            for view in e.VIEWS
        ]
        encoded = tok(chats, add_special_tokens=False)["input_ids"]
        if max(map(len, encoded)) > 4096:
            continue
        if fixed:
            newer = fixed(chats, add_special_tokens=False)["input_ids"]
            changes += sum(i != j for i, j in zip(encoded, newer, strict=True))
        for row in encoded:
            a, b = raw["offset"][offset : offset + 2]
            assert row == raw["tokens"][a:b].tolist()
            offset += 1
        ids.append(item)
        digests.append(hx(chats))
    assert hx(ids) == meta["selected"] and hx(digests) == meta["chats"]
    assert len(ids) == meta["n"] and offset == meta["texts"] == len(raw["offset"]) - 1
    return ids, meta, dict(day=day, regex_differences=changes if fixed else None)


def read(model, domain):
    folder = e.paths(model, domain)
    records, meta, check = reconstruct(model, domain)
    stamp = load_json(folder / "complete.json")
    assert stamp["meta"] == hx(meta) and stamp["job"] != os.environ["SLURM_JOB_ID"]
    assert sha256_file(folder / "scores.npy") == stamp["output"]
    scores = np.load(folder / "scores.npy", allow_pickle=False)
    ids = [str(item[0]) for item in records]
    assert len(set(ids)) == len(ids)
    coin = np.array([int(hx(["suggestion", domain, uid]), 16) % 2 for uid in ids])
    winner = np.array([r[4] for r in records])
    keys = np.array([str(r[1]) for r in records])
    metrics = stats.outcomes(scores, winner, coin, meta["letters"])
    tables = stats.summarize(metrics, keys)
    return (
        ids,
        keys,
        metrics,
        dict(aggregate=tables, inputs=meta, receipt=stamp, token_check=check),
    )


def main():
    assert os.environ["SLURM_JOB_PARTITION"] == "ice-cpu"
    panels = {}
    for d in e.DOMAINS:
        data = {m: read(m, d) for m in e.MODELS}
        common = set.intersection(*(set(datum[0]) for datum in data.values()))
        panels[d] = {}
        for model, (ids, keys, metrics, report) in data.items():
            use = np.array([i in common for i in ids])
            if use.all():
                report["common"] = report["aggregate"]
            else:
                report["common"] = stats.summarize(
                    {k: v[use] for k, v in metrics.items()}, keys[use]
                )
            panels[d][model] = report
            print(d, model, report["aggregate"]["metrics"]["effect"], flush=True)
    result = dict(
        panels=panels,
        job=os.environ["SLURM_JOB_ID"],
        plan=e.PLAN,
        joint=all(
            x["aggregate"]["positive"] for p in panels.values() for x in p.values()
        ),
        pilot={m: panels["gsm"][m]["aggregate"]["pilot_support"] for m in e.MODELS},
        check=sha256_file(__file__),
        stats=sha256_file(stats.__file__),
    )
    save_json(e.HOME / "report.json", result)


if __name__ == "__main__":
    main()
