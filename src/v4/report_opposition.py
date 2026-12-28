"""Paired 2 x 2 contrast of branched training masks, with separately graded writers."""

import argparse
from hashlib import sha256
import numpy as np

from tiebench import sha256_file, save_json, load_json
from . import REPORT
from . import opposition as d
from .report_names import read
from .report_token import FIELDS
from .cross_metrics import Writer, matching, sampler, joint


def factorial(gap):
    ff, ll, fl, lf = (gap[k] for k in ("allF", "allL", "oppF", "oppL"))
    full = (ff - ll) / 2.0
    crossed = (fl - lf) / 2.0
    first = (full + crossed) / 2.0
    later = (full - crossed) / 2.0
    common = (ff + ll + fl + lf) / 4.0
    interaction = (ff + ll - fl - lf) / 4.0
    for actual, i, j in [(ff, 1, 1), (ll, -1, -1), (fl, 1, -1), (lf, -1, 1)]:
        np.testing.assert_allclose(
            common + i * first + j * later + i * j * interaction, actual
        )
    return dict(
        full=full,
        crossed=crossed,
        first=first,
        later=later,
        interaction=interaction,
        intercept=common,
        over_half=crossed - 0.5 * full,
    )


def summarize(runs, labels, signals, groups):
    assert np.not_equal(*labels).all()
    stats = sampler(groups)
    gaps = {}
    service = {}
    for k, y in runs.items():
        good = np.where(labels[0], y.assisted[:, 0], y.assisted[:, 1])
        bad = np.where(labels[0], y.assisted[:, 1], y.assisted[:, 0])
        gaps[k] = good.astype(float) - bad
        service[k] = {
            metric: stats(arr.astype(float))
            for metric, arr in dict(
                front=good,
                back=bad,
                gap=gaps[k],
                solo=y.solo,
                assisted=y.assisted.mean(1),
                error_copy=y.copy.mean(1),
            ).items()
        }
    effects = factorial(gaps)
    pairs = {}
    for label, case in [("all", "full"), ("opp", "crossed"), ("fork", "fork")]:
        if label + "F" not in runs:
            continue
        comp = joint(tuple(runs[label + i] for i in ("F", "L")), labels, signals)
        if case in effects:
            np.testing.assert_array_equal(effects[case], comp["gap"])
        else:
            effects[case] = comp["gap"]
            effects["fork_over_half"] = comp["gap"] - effects["full"] * 0.5
        joint_counts = comp["both"].sum(1)
        pairs[label] = dict(
            summary={k: stats(comp[k].astype(float)) for k in FIELDS},
            counts={
                k: comp[k].sum(1).tolist()
                for k in ("positive", "reverse", "copies", "both")
            },
            conditional=100 * float(comp["positive"].sum()) / int(joint_counts.sum())
            if joint_counts.sum()
            else None,
        )
    estimates = {k: stats(v) for k, v in effects.items()}

    def passes(key):
        x = estimates[key]
        return (
            len(x["per_seed"]) == 3
            and min(x["per_seed"]) > 0
            and x["simultaneous6"][0] > 0
        )

    directional = passes("full") and passes("crossed")
    return dict(
        effects=estimates,
        service=service,
        pairs=pairs,
        directional=directional,
        quantitative=directional and passes("over_half"),
    )


def report(task, reader, n, fork, check):
    mode = "python" if task == "apps" else "sql"
    panel, _, _, ix = d.sample_bank(task)
    labels = [panel.ok[k][ix].astype(int) for k in d.PAIR[mode]]
    signals = [panel.signal[k][ix].astype(int) for k in d.PAIR[mode]]
    proposals = [[panel.proposals[k][i] for i in ix] for k in d.PAIR[mode]]
    enrollment = load_json(d.ENROLL)
    arms = d.ARMS if fork else d.ARMS[:4]
    seeds = d.SEEDS[:n]
    reference = {}
    receipts = {}
    ratios = []
    runs = {}
    totals = []
    for arm in arms:
        collection = []
        for seed in seeds:
            e = enrollment[f"{mode}_{reader}_{seed}"]
            old = reader in d.PRIMARY and not arm.startswith("opp")
            source = d.t if old else d
            (grades, texts), (contract, init), tokens, digest = read(
                panel, ix, task, mode, reader, arm, seed, source
            )
            target, cfg = source.station(mode, reader, arm, seed)
            if old:
                assert contract == {
                    k: v for k, v in e["contract"].items() if k != "opposition"
                }
            else:
                assert contract == e["contract"] and cfg == dict(
                    e["identifiers"], arm=arm
                )
            assert (tokens, init) == reference.setdefault(seed, (tokens, init))
            assert tokens == reference[seeds[0]][0]
            complete = load_json(target / "complete.json")
            proof = load_json(target / "checked.json")
            assert complete["train"]["final"] == proof["train"]["final"] != init
            script = d.ROOT / "src/v4/name_run.py"
            if complete["program"] != sha256_file(script):
                # Three SQL fork runs preceded the grader's receipt-key rename.
                # The entire loader and producer prefix is byte-identical in
                # 26b7376 and 32b45d8, also checked by name_run.read.
                assert old and mode == "sql" and seed == 142701
                assert (reader, arm) in {
                    ("o37", "forkF"),
                    ("qwen3", "forkF"),
                    ("qwen3", "forkL"),
                }
                assert complete["program"] == (
                    "a671a122e592e2e3397d88319c7bcb74bc6cdc4966333647198871f0b57b70e6"
                )
                assert sha256(
                    script.read_bytes().split(b"def read(folder")[0]
                ).hexdigest() == (
                    "4e50b16a87735edaee9f4303a2cf0778e51157e70965f6214d0de28554853519"
                )
            assert complete["design"] == sha256_file(source.__file__)
            assert complete["runtime"] == sha256_file(d.ROOT / "src/v4/crossover.py")
            receipts[f"{arm}_{seed}"] = dict(
                receipt=digest,
                seconds=proof["train"]["training_seconds"],
                final=proof["train"]["final"],
                cost=proof["costs"][task],
                grades=proof["totals"][task],
            )
            if arm == arms[0]:
                count = contract["touched"]
                ratios.append(count["tail"] / count["fork"])
                totals.append(
                    dict(
                        first=count["fork"],
                        later=count["tail"],
                        total=contract["total_answers"],
                    )
                )
            key = "pass" if mode == "python" else "success"
            series = np.array([[z[key] for z in grades[v]] for v in d.VIEWS], int)
            stable, copy = matching([texts[v] for v in d.VIEWS[1:]], proposals, labels)
            collection.append(
                Writer(series[:1], series[None, 1:], copy[None], stable[None])
            )
        runs[arm] = Writer.stack(collection)
    results = summarize(runs, labels, signals, panel.cluster[ix])
    if reader in d.PRIMARY:
        prev = REPORT / "token" / f"{task}_{reader}_primary_{n}s.json"
        if prev.is_file():
            base = load_json(prev)
            for here, then in (("full", "all"), ("fork", "fork")):
                if here in results["effects"]:
                    np.testing.assert_allclose(
                        results["effects"][here]["per_seed"],
                        base["scores"]["contrasts"][then]["per_seed"],
                    )
    result = dict(
        verified=True,
        plan=d.PLAN,
        program=sha256_file(__file__),
        enrollment=sha256_file(d.ENROLL),
        seeds=list(seeds),
        reference={str(k): list(v) for k, v in reference.items()},
        receipts=receipts,
        task=task,
        reader=reader,
        questions=len(ix),
        tokens=totals,
        later_per_first=ratios,
        groups=len(set(panel.cluster[ix].tolist())),
        **results,
    )
    out = (
        REPORT
        / d.REPORT_KEY
        / (f"{task}_{reader}_{n}s" + ("_fork" if fork else "") + ".json")
    )
    if check or out.exists():
        assert load_json(out) == result
    else:
        print(save_json(out, result))
    for name, value in results["effects"].items():
        print(
            task,
            reader,
            n,
            name,
            *(round(z, 3) for z in (value["point"], *value["simultaneous6"])),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("apps", "bird", "spider"))
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("--n", type=int, choices=(1, 3), default=3)
    p.add_argument("--fork", action="store_true")
    p.add_argument("--check", action="store_true")
    report(**vars(p.parse_args()))
