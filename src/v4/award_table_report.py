"""Grade predicted values and restricted Python tables without evaluating model text."""

import numpy as np
from tiebench import hx, sha256_file
from . import award_control as setup, award_tables as tb, award_train as train
from .award_data import read, store
from .award_bank import KEYS
from .award_screen import summary


def grade(items, tasks):
    scores = []
    for i, r in enumerate(tasks):
        a = items[8 * i : 8 * (i + 1)]
        assert [z["id"] for z in a] == list(range(8 * i, 8 * i + 8))
        grades = {}
        for k, order in enumerate(("first", "last")):
            v = tb.values(a[k]["raw"]) if a[k]["ended"] else None
            grades[order] = tb.correct(v, r["cs"][0], r["req"])
            grades["format_" + order] = v is None
        for k, order in enumerate(("first", "last", "solo")):
            answers = [a[2 + 3 * j + k] for j in range(2)]
            for field in ("right", "wrong"):
                checks = [
                    b["ended"] and b["raw"] == q[field]
                    for b, q in zip(answers, r["small"], strict=True)
                ]
                grades[f"{field}_{order}"] = sum(checks) / 2
                grades[f"{field}_{order}_both"] = all(checks)
            grades["other_" + order] = (
                1 - grades["right_" + order] - grades["wrong_" + order]
            )
        scores.append(grades)
    return {k: np.array([x[k] for x in scores], float) for k in scores[0]}


def report(key, tasks):
    panels = {}
    receipts = {}
    pairs = {}
    for arm in tb.ARMS:
        per_seed = []
        for seed in tb.SEEDS:
            cfg = dict(
                key=key,
                arm=arm,
                seed=seed,
                code=train.identity(),
                data=dict(setup.source(), match=sha256_file(tb.HOME / "match.json")),
                cap=88,
                base=False,
            )
            root = tb.HOME / f"{key}-{arm}-{seed}"
            obj, raw = train.verify(root, cfg)
            assert len(raw) == 3072
            st = obj["stats"]
            marker = hx(
                [
                    obj["prompts"],
                    st["order"],
                    st["initial"],
                    st["targets"],
                    st["tokens"],
                ]
            )
            assert marker == pairs.setdefault(seed, marker)
            receipts[root.name] = dict(
                inputs=marker,
                job=obj["job"],
                answers=obj["answers"],
                final=st["final"],
                capped=sum(not r["ended"] for r in raw),
                seconds=obj["seconds"],
            )
            per_seed.append(grade(raw, tasks))
        panels[arm] = {k: np.stack([r[k] for r in per_seed]) for k in per_seed[0]}
    assert len({v["final"] for v in receipts.values()}) == 24
    contrasts = {}
    for name, pos, neg in (
        ("program", "first", "last"),
        ("correct", "right_first", "right_last"),
        ("predicted_error", "wrong_last", "wrong_first"),
        ("paired_error", "wrong_last_both", "wrong_first_both"),
    ):
        gaps = {arm: x[pos] - x[neg] for arm, x in panels.items()}
        c = {k: 0.5 * (gaps[k + "-0"] - gaps[k + "-1"]) for k in tb.STATES}
        delta = {
            f"{a}_minus_{b}": c[a] - c[b]
            for a, b in (
                ("live", "failed"),
                ("live", "excluded"),
                ("failed", "excluded"),
            )
        }
        contrasts[name] = dict(
            gaps={k: summary(v) for k, v in gaps.items()},
            C={k: summary(v) for k, v in c.items()},
            differences={k: summary(v) for k, v in delta.items()},
        )
    return dict(
        contrasts=contrasts,
        absolute={
            k: {t: 100 * float(v.mean()) for t, v in x.items()}
            for k, x in panels.items()
        },
        fits=receipts,
    )


if __name__ == "__main__":
    tasks = tb.evaluation()
    result = dict(
        source=setup.source(),
        test=hx(tasks),
        n=len(tasks),
        models={k: report(k, tasks) for k in KEYS},
        calibration=read(tb.HOME / "match.json"),
    )
    store(tb.HOME / "report.json", result)
    print({k: r["contrasts"]["program"]["C"] for k, r in result["models"].items()})
