"""Measure changes of observed teacher choice. Keep all item data in scratch."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
import sys
from pathlib import Path

import numpy as np
from tiebench import hx, sha256_file
from . import replay_teacher as teacher, award_bank as grader
from .award_data import read, store, load


def score(r, ok, texts):
    """Map the reverse view back to physical candidates before comparison."""
    pos, rev = [int(np.argmax(r[k])) for k in ("forward", "reverse")]
    other = 3 - rev
    passed = bool(ok[pos]), bool(ok[other])
    different = texts[pos] != texts[other]
    exchange = all(passed) and different
    sign = (int(other > pos) - int(other < pos)) if exchange else 0
    intact = all(x["stop"] is not None for x in r["options"])
    tied = sum(int(list(r[k]).count(max(r[k])) > 1) for k in ("forward", "reverse"))
    return dict(
        forward_slot=pos,
        reverse_slot=rev,
        forward_pick=pos,
        reverse_pick=other,
        accepted=sum(passed),
        forward_pass=int(passed[0]),
        reverse_pass=int(passed[1]),
        id_change=int(pos != other),
        text_change=int(different),
        grade_change=int(passed[0] != passed[1]),
        both_pass=int(all(passed)),
        exchange=int(exchange),
        signed=sign,
        complete=int(intact),
        score_ties=tied,
        any_repeat=int(len(set(texts)) < 4),
        caps=sum(x["stop"] is None for x in r["options"]),
        passes=sum(map(int, ok)),
    )


def summarize(data):
    assert data
    grouped = defaultdict(list)
    for uid, rec in data:
        grouped[uid].append(rec)
    fields = (
        "id_change",
        "text_change",
        "grade_change",
        "exchange",
        "signed",
        "forward_pass",
        "reverse_pass",
    )
    values = np.array(
        [
            [len(rows)] + [sum(r[k] for r in rows) for k in fields]
            for rows in grouped.values()
        ],
        dtype=float,
    )
    points = values.sum(axis=0)
    rng = np.random.default_rng(261001)
    samples = np.concatenate(
        [
            values[rng.integers(len(values), size=(250, len(values)))].sum(1)
            for _ in range(40)
        ]
    )

    def ratio(k, den):
        a, b = fields.index(k) + 1, fields.index(den) + 1 if den else 0
        if not points[b]:
            return None
        keep = samples[:, b] > 0
        draws = samples[keep, a] / samples[keep, b]
        return dict(
            estimate=points[a] / points[b],
            interval95=np.quantile(draws, [0.025, 0.975]).tolist(),
            defined=int(keep.sum()),
        )

    counts = {
        k: sum(r[k] for _, r in data)
        for k in (
            *fields,
            "accepted",
            "both_pass",
            "complete",
            "caps",
            "score_ties",
            "any_repeat",
        )
    }
    counts.update(
        lists=len(data),
        groups=len(grouped),
        rejected=2 * len(data) - counts["accepted"],
        exchange_groups=sum(
            any(x["exchange"] for x in rows) for rows in grouped.values()
        ),
        earlier=sum(r["signed"] == 1 for _, r in data),
        later=sum(r["signed"] == -1 for _, r in data),
    )
    assert counts["earlier"] + counts["later"] == counts["exchange"]
    assert counts["earlier"] - counts["later"] == counts["signed"]
    hist = {
        k: [sum(r[k] == i for _, r in data) for i in range(n)]
        for k, n in (("forward_slot", 4), ("reverse_slot", 4), ("passes", 5))
    }
    return dict(
        counts=counts,
        histograms=hist,
        rates={k: ratio(k, None) for k in fields},
        direction_among_exchanges=ratio("signed", "exchange"),
    )


def paths(domain):
    return (
        teacher.HOME / f"cohort-{domain}.json",
        teacher.HOME / f"support-{domain}.json",
    )


def build(domain):
    assert os.environ["SLURM_JOB_PARTITION"] == "ice-cpu" and domain in ("math", "code")
    os.umask(0o077)
    keys = load("math", True) if domain == "math" else teacher.mixed.taco(True)
    tasks = [r for j in range(teacher.SHARDS) for r in teacher.joined(domain, j)]
    assert (
        len(tasks)
        == len({(r["id"], r["bank"]) for r in tasks})
        == (1300 if domain == "math" else 384)
    )
    assert len({r["id"] for r in tasks}) == (650 if domain == "math" else 384)
    assert all(r["part"] == "train" for r in tasks)
    inputs = [(domain, v, keys[r["id"]]) for r in tasks for v in r["options"]]
    cache = teacher.HOME / f"checks-{domain}.json"
    sig = hx([inputs, teacher.config(), sha256_file(grader.__file__)])
    if not cache.is_file():
        with ThreadPoolExecutor(4) as pool:
            store(cache, dict(sig=sig, grades=list(pool.map(grader.grade, inputs))))
    obj = read(cache)
    assert obj["sig"] == sig and len(obj["grades"]) == 4 * len(tasks)
    stats = []
    cohort = []
    for i, r in enumerate(tasks):
        labels = obj["grades"][4 * i : 4 * i + 4]
        texts = [
            v["text"].strip() if domain == "math" else grader.clean(v["text"])
            for v in r["options"]
        ]
        a = score(r, labels, texts)
        stats.append((r["id"], a))
        if a["accepted"]:
            assert all(t for t, y in zip(texts, labels, strict=True) if y)
            cohort.append(
                dict(
                    id=r["id"],
                    bank=r["bank"],
                    domain=domain,
                    stem=r["question"],
                    candidates=texts,
                    pass_idxs=[k for k, y in enumerate(labels) if y],
                    picks=[a["forward_pick"], a["reverse_pick"]],
                )
            )
    result = summarize(stats)
    c = result["counts"]
    if domain == "math":
        meta, _ = grader.ready("math")
        assert c["forward_pass"] == meta["counts"]["accepted"]
    intact = [(uid, r) for uid, r in stats if r["complete"]]
    path, report = paths(domain)
    interval = result["rates"]["signed"]["interval95"]
    store(
        report,
        dict(
            domain=domain,
            all_lists=result,
            all_finished=summarize(intact) if intact else None,
            supported=c["exchange_groups"] >= 50 and c["accepted"] >= 100,
            direction=1 if interval[0] > 0 else -1 if interval[1] < 0 else 0,
            cohort=store(path, cohort),
            source=sha256_file(Path(__file__)),
            config=teacher.config(),
            grades=sha256_file(cache),
            job=os.environ["SLURM_JOB_ID"],
            inputs=[
                sha256_file(teacher.path(domain, j)) for j in range(teacher.SHARDS)
            ],
        ),
    )
    print(domain, c, interval, flush=True)


if __name__ == "__main__":
    build(sys.argv[1])
