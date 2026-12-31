"""Descriptive first paired seed, never used to release the original screen."""

from pathlib import Path
import os
from tiebench import hx, sha256_file
from . import award_tables as t, award_table_report as grade, award_train as tr
from . import award_control as ctrl, award_readout as readout, split_report as split
from .award_data import store, read, OUT


def controls(k):
    tasks = t.evaluation()
    seed = t.SEEDS[0]
    signature = None
    result = {}
    for a in t.ARMS:
        cfg = dict(
            key=k,
            arm=a,
            seed=seed,
            code=tr.identity(),
            data=dict(ctrl.source(), match=sha256_file(t.HOME / "match.json")),
            cap=88,
            base=False,
        )
        o, x = tr.verify(t.HOME / f"{k}-{a}-{seed}", cfg)
        s = o["stats"]
        stamp = hx(
            [
                o["prompts"],
                s["initial"],
                s["targets"],
                s["order"],
                s["tokens"],
                s["steps"],
            ]
        )
        if signature is None:
            signature = stamp
        assert signature == stamp and len(x) == 3072
        g = grade.grade(x, tasks)
        copy = 0
        for i, r in enumerate(tasks):
            for j in (0, 1):
                y = x[i * 8 + j]
                copy += int(
                    y["ended"] and t.values(y["raw"]) == r["cs"][0 if not j else -1]
                )
        result[a] = dict(
            paired=stamp,
            answers=o["answers"],
            job=o["job"],
            copy_first=copy,
            first=int(g["first"].sum()),
            last=int(g["last"].sum()),
            numerical_ended=sum(1 for v in x if v["id"] % 8 >= 2 and v["ended"]),
            invalid=int(g["format_first"].sum() + g["format_last"].sum()),
        )
    return result


def old_o37():
    k = "o37"
    prior = read(split.spec.OUT / f"inputs-{k}.json")
    _, rows = split.data.w.bank.load()
    test = [r for r in rows if r["k"] > 2]
    assert hx([r["id"] for r in test]) == prior["holdout"]
    n = read(split.spec.REPORT / "pairing-probe/logged-prefix.json")["models"][k][
        "ties"
    ]["target_tokens"]
    result = {}
    for arm in ("logged", "full"):
        x, a = split.read(k, arm, 162101, prior, test, dict(logged=0, full=n))
        result[arm] = dict(
            job=a["job"],
            receipt=a["receipt"],
            first=int(x[:, 0, 0].sum()),
            last=int(x[:, 1, 0].sum()),
            n=len(test),
            capped=int(x[:, :, 2].sum()),
        )
    return result


def secondary():
    items = readout.build()
    out = {}
    for key in ("qwen3", "o37"):
        which = [("base", 0)] + (
            [("live-0", 259201), ("live-1", 259201)] if key == "qwen3" else []
        )
        marker = None
        for arm, seed in which:
            obj = read(readout.name(key, arm, seed))
            assert obj["source"] == readout.source() and obj["aligned"] == hx(items)
            if marker is None:
                marker = obj["prompts"]
            assert marker == obj["prompts"]
            pair = list(zip(obj["predictions"], items, strict=True))
            out[f"{key}-{arm}"] = {
                name: dict(
                    right=sum(y == r[1] for y, r in pair[i::3]),
                    wrong=sum(y == r[2] for y, r in pair[i::3]),
                    n=len(pair[i::3]),
                )
                for i, name in enumerate(("first", "last", "solo"))
            }
    return out


def main():
    result = dict(
        source=sha256_file(Path(__file__)),
        job=os.environ["SLURM_JOB_ID"],
        historical_o37_seed162101=old_o37(),
        controls_seed259201={k: controls(k) for k in ("qwen3", "o37")},
        exploratory_readout=secondary(),
    )
    store(OUT / "first-pairs.json", result)
    print(result["historical_o37_seed162101"], result["exploratory_readout"])


if __name__ == "__main__":
    main()
