"""Grade blind lists, measure development support and forecast paired sensitivity."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import sys
import numpy as np
from tiebench import sha256_file, hx
from . import ROOT, RUN, REPORT
from . import award_collect as collection
from .award_data import WORK, read, store, load
from .math_data import boxed, numeric

SCREEN = ROOT / "prereg/v4_award_screen.md"
KEYS = ("qwen3", "o37")
SEEDS = (258101, 258102, 258103)


def clean(s):
    x = s.strip()
    m = re.fullmatch(r"```(?:python3?|py)?\s*\n(.*?)\n?```", x, flags=re.I | re.S)
    return m[1].strip() if m else x


def grade(task):
    domain, x, key = task
    if x["stop"] is None:
        return False
    if domain == "math":
        return numeric(boxed(x["text"])) == key
    from .recognition_code import grade as execute

    code = clean(x["text"])
    inputs, outputs = zip(*key)
    return execute(code, "stdin", list(inputs), list(outputs))["passed"]


def resample(x, n=None):
    k, m = x.shape
    n = m if n is None else n
    rng = np.random.default_rng(258100)
    w = rng.multinomial(n, np.full(m, 1 / m), size=10000) / n
    s = rng.multinomial(k, np.full(k, 1 / k), size=10000) / k
    return (s * (w @ x.T)).sum(1)


def power(key, n):
    path = RUN / f"public_order/{key}_3.npz"
    assert read(REPORT / f"public_order/{key}_3.json")["archive"] == sha256_file(path)
    with np.load(path, allow_pickle=False) as f:
        diff = f["Logged_pass"].astype(float) - f["Reflect_pass"]
        multi = f["two"] == 0
        x = 100 * (diff[:, multi, 0] - diff[:, multi, 1])
    assert x.shape == (3, 139)
    eps = resample(x, n) - x.mean()
    lo = float(np.quantile(eps, 0.025))
    return {
        str(scale): {
            str(size): float(
                np.mean(
                    ((size + scale * eps) >= 10) & ((size + scale * (eps + lo)) > 0)
                )
            )
            for size in (0, 10, 15, 20, 25)
        }
        for scale in (1, 1.5)
    }


def ready(domain):
    meta = read(WORK / f"{domain}-bank.json")
    assert meta["source"] == sha256_file(Path(__file__)) and meta[
        "design"
    ] == sha256_file(SCREEN)
    assert meta["collector"] == sha256_file(collection.__file__)
    path = WORK / "worker" / f"{domain}-bank.json"
    assert meta["digest"] == sha256_file(path)
    return meta, read(path)


def main(domain):
    assert os.environ["SLURM_JOB_PARTITION"] == "ice-cpu"
    os.umask(0o077)
    n = collection.ROLES[domain][2]
    keys = load(domain, True)
    rows = [r for i in range(n) for r in collection.groups(domain, i)]
    assert len(rows) == len(keys) * 2 == len({(r["id"], r["bank"]) for r in rows})
    picks = {}
    for i in range(n // 2):
        tasks = collection.judge_tasks(domain, i)
        for r, a in zip(
            tasks, collection.checked("judge-" + domain, i, tasks), strict=True
        ):
            k = (r["id"], r["bank"])
            assert k == (a["id"], a["bank"]) and k not in picks
            assert 0 <= a["pick"] < 4 and int(np.argmax(a["scores"])) == a["pick"]
            picks[k] = a["pick"]
    jobs = [(domain, x, keys[r["id"]]) for r in rows for x in r["options"]]
    if domain == "code":
        with ThreadPoolExecutor(4) as pool:
            grades = list(pool.map(grade, jobs))
    else:
        grades = list(map(grade, jobs))
    counts = Counter()
    hist = Counter()
    train = []
    all_in = []
    conflict = {}
    assert len(grades) == 4 * len(rows)
    for i, r in enumerate(rows):
        q = r["id"]
        part = r["part"]
        bank = r["bank"]
        cs = [
            x["text"].strip() if domain == "math" else clean(x["text"])
            for x in r["options"]
        ]
        good = [j for j, v in enumerate(grades[4 * i : 4 * i + 4]) if v]
        hist[f"{part}-{len(good)}"] += 1
        item = dict(
            id=q,
            bank=bank,
            candidates=cs,
            pass_idxs=good,
            stem=r["question"],
            k=4,
            is_tie=len(good) > 1,
        )
        if part != "screen":
            pick = picks.pop((q, bank))
            counts["judged"] += 1
            if pick in good:
                train.append(dict(**item, jud_idx=pick))
                counts["accepted"] += 1
                if len(good) > 1:
                    counts["ties"] += 1
                    counts["distinct"] += int(len({cs[k] for k in good}) > 1)
                    counts["early"] += int(pick == good[0])
                    counts["moved"] += int(cs[pick] != cs[good[-1 - good.index(pick)]])
        if part != "train":
            if bank == 0:
                all_in.append(item)
            if len(good) == 1:
                conflict.setdefault(q, item)
    assert not picks
    counts.update(
        traffic=len(all_in),
        conflicts=len(conflict),
        first_conflicts=sum(r["bank"] == 0 for r in conflict.values()),
        proposal_caps=sum(x["stop"] is None for _, x, _ in jobs),
    )
    summary = dict(
        domain=domain,
        counts=dict(counts),
        distribution=dict(hist),
        source=sha256_file(Path(__file__)),
        collector=sha256_file(collection.__file__),
        design=sha256_file(SCREEN),
        manifest=sha256_file(WORK / f"{domain}.json"),
    )
    if domain == "math":
        assert len(all_in) == 802 and counts["judged"] == 1300
        assert not {r["id"] for r in all_in} & {r["id"] for r in train}
        sufficient = (
            counts["accepted"] >= 128
            and counts["distinct"] >= 40
            and len(conflict) >= 120
        )
        forecast = {k: power(k, len(conflict)) for k in KEYS} if sufficient else {}
        summary.update(
            power=forecast,
            released=sufficient and all(f["1"]["25"] >= 0.8 for f in forecast.values()),
        )
        contents = dict(train=train, traffic=all_in, conflicts=list(conflict.values()))
    else:
        # This calibration bank is never a simultaneous train and test set.
        summary.update(released=False)
        contents = dict(calibration_only=True, training_candidates=train)
    summary["digest"] = store(WORK / "worker" / f"{domain}-bank.json", contents)
    summary["groups"] = hx(sorted(keys))
    store(WORK / f"{domain}-bank.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
