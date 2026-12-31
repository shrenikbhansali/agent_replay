"""Paired accuracy and prompt-copy outcomes for the no-advice development experiment."""

import os
from pathlib import Path
import re
import sys
import numpy as np
from tiebench import sha256_file, hx
from . import absence as a
from .award_data import read, store, load
from .math_data import boxed, numeric
from .replay_diagnostics import estimate

FIELDS = (
    "accuracy",
    "lenient",
    "box",
    "cap",
    "echo",
    "only_stem",
    "only_message",
    "contains",
)
TARGETS = ("accuracy", "echo", "box", "lenient")


def last_line(raw):
    if not raw.strip() or "\x27\x27\x27" in raw or "\x60\x60\x60" in raw:
        return None
    line = raw.strip().splitlines()[-1].strip()
    line = re.sub(r"^(?:the answer is|final answer:)\s*", "", line, flags=re.I)
    if line.endswith("."):
        line = line[:-1].strip()
    for left, right in [("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")]:
        if line.startswith(left) and line.endswith(right):
            line = line[len(left) : -len(right)].strip()
            break
    if re.search(r"\d\s+\d", line):
        return None
    return numeric(line)


def features(row, q, prompt, gold):
    text = row["raw"].strip()
    done = bool(row["ended"])
    stem = done and text == q
    message = done and text == prompt
    value = numeric(boxed(text))
    extra = last_line(text) if value is None else value
    strict = done and value == gold
    lenient = done and not (stem or message) and extra == gold
    return [
        strict,
        lenient,
        done and value is not None,
        not done,
        stem or message,
        stem,
        message,
        q in text,
    ]


def ingest(bank, gold, k, arm, seed):
    config = a.config(k, arm, seed)
    path = a.location(k, arm, seed)
    meta = read(path / "complete.json")
    assert meta["config"] == config
    raw = []
    for start in range(0, len(bank) * 4, 128):
        block = read(path / f"{start}.json")
        assert block["config"] == config
        raw += block["answers"]
    assert [v["id"] for v in raw] == list(range(8 * a.N)) and hx(raw) == meta["digest"]
    fs = []
    for j, (uid, q) in enumerate(bank):
        fs.append(
            [
                features(raw[4 * j + v], q, prompt, gold[uid])
                for v, prompt in enumerate(a.prompts(q))
            ]
        )
    return np.array(fs, dtype=float), dict(
        job=meta["job"], answers=meta["digest"], config=hx(config)
    )


def summarize(arr):
    armdata = {}
    gaps = {}
    for name in TARGETS:
        i = FIELDS.index(name)
        diff = arr["aligned"][:, :, :, i] - arr["crossed"][:, :, :, i]
        gaps[name] = {
            v: dict(
                gap=estimate(diff[:, :, j]),
                reduction=estimate(diff[:, :, 0] - diff[:, :, j]),
            )
            for j, v in enumerate(a.VARIANTS)
        }
    for arm, x in arr.items():
        armdata[arm] = {}
        for j, v in enumerate(a.VARIANTS):
            metrics = {name: estimate(x[:, :, j, i]) for i, name in enumerate(FIELDS)}
            gain = x[:, :, j, 0] - x[:, :, 0, 0]
            base = arr["base"]
            metrics.update(
                gain=estimate(gain),
                gain_over_base=estimate(gain - (base[:, :, j, 0] - base[:, :, 0, 0])),
                echo_to_correct=estimate(
                    x[:, :, 0, FIELDS.index("echo")] * x[:, :, j, 0]
                ),
            )
            armdata[arm][v] = metrics
    orig = gaps["accuracy"]["solo"]["gap"]
    reduction = gaps["accuracy"]["starter"]["reduction"]
    cross = armdata["crossed"]["starter"]
    rep = (
        orig["pp"] >= 10
        and orig["ci95"][0] > 0
        and gaps["echo"]["solo"]["gap"]["pp"] < 0
    )
    reversible = (
        rep
        and cross["gain"]["pp"] >= 10
        and cross["gain_over_base"]["pp"] >= 5
        and reduction["pp"] >= orig["pp"] / 2
        and reduction["ci95"][0] > 0
        and armdata["aligned"]["starter"]["gain"]["pp"] >= -2
    )
    return dict(
        arms=armdata,
        gaps=gaps,
        original_pattern=bool(rep),
        starter_rule=bool(reversible),
    )


def checks():
    for text, target in [
        (r"Answers 1 and 4", None),
        ("Final answer: $3/6$.", "1/2"),
        ("3 5", None),
        (r"The answer is \(0.5\)", "1/2"),
        ("print(1)", None),
        ("", None),
    ]:
        assert last_line(text) == target
    for text, done, expected in [
        ("word", True, [0, 0, 0, 0, 1]),
        ("guide\nword", True, [0, 0, 0, 0, 1]),
        (r"\boxed{2}", True, [1, 1, 1, 0, 0]),
        (r"\boxed{2}", False, [0, 0, 0, 1, 0]),
        ("Final answer: 2", True, [0, 1, 0, 0, 0]),
        ("\\boxed{3}\n2", True, [0, 0, 1, 0, 0]),
    ]:
        assert (
            features(dict(raw=text, ended=done), "word", "guide\nword", "2")[:5]
            == expected
        )
    x = {k: np.zeros((1 if k == "base" else 3, a.N, 4, len(FIELDS))) for k in a.ARMS}
    x["aligned"][:, :, :, 0] = 1
    x["crossed"][:, :, 0, FIELDS.index("echo")] = 1
    x["crossed"][:, :, 3, 0] = 1
    assert summarize(x)["starter_rule"]
    x["base"][:, :, 3, 0] = 1
    assert not summarize(x)["starter_rule"]


def main(check_only):
    assert os.environ["SLURM_JOB_PARTITION"] == "ice-cpu"
    os.umask(0o077)
    checks()
    bank = a.build()
    assert hx(bank) == hx(read(a.HOME / "questions.json"))
    keys = load("math", True)
    keys.update({uid: str(num) for uid, _, num in a.eq.cases("train")})
    assert all(numeric(keys[uid]) == keys[uid] for uid, _ in bank)
    script = sha256_file(Path(__file__))
    if check_only:
        print(
            "Synthetic decisions, answer extraction and input identity passed.",
            flush=True,
        )
        return
    receipts = {}
    result = {}
    for k in a.KEYS:
        arrays = {}
        for arm in a.ARMS:
            batches = []
            for seed in (0,) if arm == "base" else a.p.SEEDS:
                x, meta = ingest(bank, keys, k, arm, seed)
                batches.append(x)
                receipts[f"{k}-{arm}-{seed}"] = meta
            arrays[arm] = np.stack(batches)
        result[k] = {
            p: summarize({t: v[:, i * a.N : (i + 1) * a.N] for t, v in arrays.items()})
            for i, p in enumerate(a.PANELS)
        }
    report = dict(
        job=os.environ["SLURM_JOB_ID"],
        models=result,
        receipts=receipts,
        n=a.N,
        source=a.source(),
        script=script,
        resample=sha256_file(Path(__file__).with_name("replay_diagnostics.py")),
        setup=sha256_file(a.HOME / "setup.json"),
    )
    store(a.HOME / "report.json", report)
    print(
        {
            k: {d: x["starter_rule"] for d, x in rows.items()}
            for k, rows in result.items()
        }
    )


if __name__ == "__main__":
    main(sys.argv[1:] == ["check"])
