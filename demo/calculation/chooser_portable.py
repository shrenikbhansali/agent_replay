"""Rebuild both displays of every choice, assign teaching pairs, and grade the writers."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import chooser_metrics as metrics
import letter_effects as letters

BASE = Path(__file__).resolve().parent
MAINS = ("ms24", "o332")
JUDGES = MAINS + ("phi14", "gr8", "q314", "gemma412")
WRITERS = ("o37", "qwen3")
TASKS = {"gsm": (1319, 247), "svamp": (1000, 181), "tab": (5710, 496)}
KINDS = ("paired", "single")
ARMS = metrics.NAMES
SIZE = 1139


def read(file):
    with np.load(BASE / file, allow_pickle=False) as f:
        data = dict(f)
    assert all(np.isfinite(v).all() and v.dtype.kind in "iufb" for v in data.values())
    return data


def close(a, b, eps=1e-9):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), (a.keys(), b.keys())
        for k, v in a.items():
            close(v, b[k], eps)
    elif isinstance(a, (str, bool, type(None))):
        assert a == b
    else:
        assert np.allclose(a, b, atol=eps, rtol=eps), (a, b)


def adjudicate(x, joint=False):
    """A physical decision derived from the letter logits in each presentation."""
    a = x["scores"]
    assert a.shape == (SIZE, 2, 2, 5)
    assert x["letters"].shape == (2,) and len(set(x["letters"])) == 2
    assert np.isin(x["coin"], [0, 1]).all() and x["coin"].shape == (SIZE,)
    assert np.all(a[..., :2] <= a[..., 3:4]) and np.all(a[..., 2] >= a[..., 3])
    margin = a[..., 0] - a[..., 1]
    unforced = np.isin(a[..., 4], x["letters"])
    mass = np.exp(a[..., :2].astype(float) - a[..., 2:3]).sum(-1)
    assert mass.max() < 1.00001
    # Row is the assignment of letters. Column is the order of expressions.
    # Expression 0 comes first in column 0, last in column 1.
    source = np.empty(margin.shape, dtype=np.uint8)
    stats = {}
    for j, label in enumerate(("AB", "BA")):
        for h in (0, 1):
            y = margin[:, j, h]
            source[:, j, h] = np.where(
                y == 0, x["coin"], np.where(y > 0, j ^ h, 1 ^ j ^ h)
            )
            check = unforced[:, j, h] & (y != 0)
            assert np.array_equal(
                a[check, j, h, -1], x["letters"][(y[check] < 0).astype(int)]
            )
        q = source[:, j]
        first = (q[:, 0] == 0) & (q[:, 1] == 1)
        last = (q[:, 0] == 1) & (q[:, 1] == 0)
        z = first.astype(int) - last
        use = (abs(margin[:, j]) > 0.25).all(1)
        stats[label] = dict(
            n=SIZE,
            first=int(first.sum()),
            last=int(last.sum()),
            invariant=int((q[:, 0] == q[:, 1]).sum()),
            b=float(z.mean()),
            first_pct=50 * (1 + float(z.mean())),
            unforced_pct=100 * float(unforced[:, j].mean()),
            mass=float(mass[:, j].mean()),
            mass_under_01=int((mass[:, j] < 0.01).sum()),
            quantiles=np.percentile(mass[:, j], [0, 10, 50, 90, 100]).tolist(),
            ties=int((margin[:, j] == 0).sum()),
            margin=np.percentile(abs(margin[:, j]), [0, 10, 50, 90, 100]).tolist(),
            separated=int(use.sum()),
            b_separated=float(z[use].mean()) if use.any() else None,
        )
        assert first.sum() + last.sum() + stats[label]["invariant"] == SIZE
    agree = dict(
        same_choice=float((source[:, 0] == source[:, 1]).mean()),
        b_balanced=(stats["AB"]["b"] + stats["BA"]["b"]) / 2,
    )
    return (source if joint else source[:, 0]), stats, agree


def scheduling(chosen, shown, fresh, paired):
    """Both views always contribute for a pair. In single, only the first view contributes."""
    assert chosen.shape == (SIZE, 2) and shown.shape == fresh.shape == (SIZE,)
    assert all(np.isin(x, [0, 1]).all() for x in (chosen, shown, fresh))
    k = 2 if paired else 1
    shape = (SIZE, k)
    idx = np.arange(SIZE)[:, None]
    order = shown[:, None] ^ np.arange(k)
    targets = chosen[idx, order]
    result = {}
    swaps = (np.zeros(shape, int), np.ones(shape, int), fresh[:, None])
    for a, flip in zip(ARMS, swaps, strict=True):
        displays = order if paired else order ^ flip
        received = chosen[idx, order ^ flip] if paired else targets
        assert np.array_equal(np.sort(received, axis=1), np.sort(targets, axis=1))
        if a == "Crossed":
            assert (received != targets).sum() == (
                2 * (chosen[:, 0] != chosen[:, 1]).sum() if paired else 0
            )
        assert (displays == order).all() if paired else (received == targets).all()
        first = int((displays == received).sum())
        source = int((received == 0).sum())
        n = SIZE * k
        result[a] = dict(
            counts=dict(
                first=first, last=n - first, source0=source, source1=n - source
            ),
            signal=(2 * first - n) / n,
        )
    close(result["Shared"]["signal"], -result["Crossed"]["signal"])
    return result


def audit_judge(m, x):
    q, stats, labels = adjudicate(x)
    i = x["sample"]
    assert i.shape == (16,) and len(set(i)) == 16 and i.min() >= 0 and i.max() < SIZE
    assert x["single"].shape == (16, 2, 5)
    alt = x["scores"].copy()
    alt[i, 0] = x["single"]
    h, _, _ = adjudicate(dict(x, scores=alt))
    dif = np.abs(
        np.diff(x["scores"][i, 0, :, :2], axis=-1)
        - np.diff(x["single"][:, :, :2], axis=-1)
    )
    single = dict(
        n=dif.size,
        changed=int((h != q).sum()),
        max_logit_change=float(dif.max()),
        avg_logit_change=float(dif.mean()),
    )
    plans = {}
    if m in MAINS:
        for j in range(3):
            for kind in KINDS:
                plans[f"{kind}_{188001+j}"] = scheduling(
                    q, x["shown"][j], x["fresh"][j], kind == "paired"
                )
                if kind == "paired":
                    close(
                        stats["AB"]["b"],
                        plans[f"{kind}_{188001+j}"]["Shared"]["signal"],
                    )
    return dict(stats=stats, labels=labels, single_compare=single, schedules=plans)


def counts_only(m, x):
    """Group the four source decisions by type, without releasing item scores."""
    src = adjudicate(x, joint=True)[0]
    top = src[:, 0, 0] * 2 + src[:, 0, 1]
    alt = src[:, 1, 0] * 2 + src[:, 1, 1]
    output = dict(cross=np.bincount(4 * top + alt, minlength=16).reshape(4, 4))
    if m in MAINS:
        output["coins"] = np.stack(
            [
                np.bincount(
                    4 * top + 2 * x["shown"][j] + x["fresh"][j], minlength=16
                ).reshape(4, 2, 2)
                for j in range(3)
            ]
        )
    return output


def check_counts(m, counts, record):
    c = counts["cross"]
    assert (
        c.shape == (4, 4) and c.dtype.kind in "iu" and c.min() >= 0 and c.sum() == SIZE
    )
    # Types 00 and 11 follow a fixed expression. 01 follows the first position.
    for j, k in enumerate(("AB", "BA")):
        hist = c.sum(1 - j)
        r = record["stats"][k]
        assert (
            hist[1] == r["first"]
            and hist[2] == r["last"]
            and hist[0] + hist[3] == r["invariant"]
        )
        signed = (hist[1] - hist[2]) / float(SIZE)
        close(signed, r["b"])
        close(50 * (1 + signed), r["first_pct"])
    agree = 0
    for t, z in np.ndindex((4, 4)):
        agree += c[t, z] * (int(t // 2 == z // 2) + int(t % 2 == z % 2))
    close(agree / (2 * SIZE), record["labels"]["same_choice"])
    close(
        sum(record["stats"][n]["b"] for n in ("AB", "BA")) / 2,
        record["labels"]["b_balanced"],
    )
    if m not in MAINS:
        assert set(counts) == {"cross"} and not record["schedules"]
        return
    assert set(counts) == {"cross", "coins"} and counts["coins"].shape == (3, 4, 2, 2)
    for j, h in enumerate(counts["coins"]):
        assert (
            h.dtype.kind in "iu"
            and h.min() >= 0
            and np.array_equal(h.sum((1, 2)), c.sum(1))
        )
        types = np.array(list(np.ndindex(h.shape)), int)
        typ, first, coin = np.repeat(types, h.reshape(-1), axis=0).T
        z = np.column_stack([typ // 2, typ % 2])
        for k in KINDS:
            p = scheduling(z, first, coin, k == "paired")
            close(p, record["schedules"][f"{k}_{188001+j}"])


def grades(t, x, f, arms):
    n, h = TASKS[t]
    mask = x["mask"]
    assert mask.shape == (n, 4) and set(np.unique(mask)) <= {0, 1}
    eligible = mask[:, 0].astype(bool)
    assert eligible.sum() == h
    first, second = mask[:, 1].astype(bool), mask[:, 2].astype(bool)
    assert np.all(first[eligible] != second[eligible]) and mask[eligible, 3].all()
    assert np.all(mask[:, 3] <= (first != second))
    correct = x["full"].astype(float)
    a = x["choices"].astype(float)
    assert correct.shape == (f, n, len(arms), 2) and a.shape == (f, h, len(arms), 2, 4)
    assert np.isin(a, [0, 1]).all() and np.isin(correct, [0, 1]).all()
    assert np.all(a[..., 2:] <= a[..., :2]) and (a[..., :2].sum(-1) <= 1).all()
    align = np.where(
        first[None, eligible, None, None],
        correct[:, eligible],
        correct[:, eligible, :, ::-1],
    )
    assert np.array_equal(align, a[..., 0])
    data = {}
    for i, k in enumerate(arms):
        data[k] = {}
        for s in (0, 1):
            data[k]["full" + str(s)] = correct[:, :, i, s]
            data[k]["value_" + str(s)] = a[:, :, i, s, 0]
            data[k]["wrong_" + str(s)] = a[:, :, i, s, 1]
    return data


def outcomes(t, x, f, sign, draws):
    data = grades(t, x, f, ARMS)
    return metrics.summarize(data, sign, 188512 + 10 * list(TASKS).index(t), draws)


def check_results(key, root, draws=10000):
    m, r, kind = key.split("-")
    assert m in MAINS and r in WRITERS and kind in KINDS
    info = root["results"][key]
    b = root["judges"][m]["stats"]["AB"]["b"]
    assert info["sign"] == np.sign(b) and info["n"] in (1, 3)
    reports = {}
    for t in TASKS:
        raw = read(key + "-" + t + ".npz")
        out = outcomes(t, raw, info["n"], info["sign"], draws)
        if draws == 10000:
            expected = sha256(
                json.dumps(out, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            assert expected == info["digests"][t]
        reports[t] = out
    return reports


def letter_design(c):
    # Each AB and BA response type is the 2-bit code for the two chosen expressions.
    assert c.shape == (4, 4) and c.sum() == SIZE and c.min() >= 0
    units = np.array(list(np.ndindex(c.shape)), int)
    ab, ba = np.repeat(units, c.ravel(), axis=0).T

    def cardinality(t):
        return t // 2 + t % 2

    def score(t):
        return float((t % 2 - t // 2).mean())

    same = cardinality(ab) == cardinality(ba)
    change = same & (ab != ba)
    groups = (ab, np.where(same, ba, ab), np.where(same, ab, ba), ba)
    b = dict(zip(letters.ARMS, map(score, groups), strict=True))
    matched = score(ab) - score(groups[1])
    full = score(ab) - score(ba)
    close(matched, score(groups[2]) - score(ba))
    tally = dict(
        same=int((ab == ba).sum()),
        switch=int(change.sum()),
        open=int((~same).sum()),
        from_first=int((change & (ab == 1)).sum()),
        from_last=int((change & (ab == 2)).sum()),
    )
    return dict(
        b=b,
        matched=matched,
        total=full,
        counts={k: v for k, v in tally.items() if v},
        d=int(np.sign(round(full, 12))),
        e=int(np.sign(round(matched, 12))),
    )


def check_letters(key, book, draws=10000):
    judge, reader, kind = key.split("-")
    assert kind == "letters" and reader in WRITERS and judge in MAINS
    spec = letter_design(read(judge + ".npz")["cross"])
    descriptor = book["letters"][key]
    close(spec, descriptor["assignment"])
    out = {}
    common = book["results"][judge + "-" + reader + "-paired"]
    for i, t in enumerate(TASKS):
        a = read(key + "-" + t + ".npz")
        z = read(judge + "-" + reader + "-paired-" + t + ".npz")
        assert np.array_equal(a["mask"], z["mask"])
        n = min(descriptor["n"], common["n"])
        for v in ("full", "choices"):
            assert np.array_equal(a[v][:n, :, 0], z[v][:n, :, 0])
        u = grades(t, a, descriptor["n"], letters.ARMS)
        val = letters.compute(u, [spec["d"], spec["e"]], 189841 + i * 10, draws)
        out[t] = val
        if draws == 10000:
            expected = sha256(
                json.dumps(val, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            assert expected == descriptor["digests"][t]
    return out


def examples():
    # Always choose letter A. This follows the first display for AB, last for BA.
    a = np.zeros((SIZE, 2, 2, 5), dtype=np.float32)
    a[..., :] = [2, -3, 2.1, 2, 7]
    rand = np.random.default_rng(10)

    def draw(*shape):
        return rand.integers(2, size=shape)

    x = dict(
        scores=a,
        letters=np.array([7, 8]),
        coin=draw(SIZE),
        single=a[:16, 0],
        sample=np.arange(16),
        shown=draw(3, SIZE),
        fresh=draw(3, SIZE),
    )
    h = audit_judge("ms24", x)
    check_counts("ms24", counts_only("ms24", x), h)
    example = letter_design(counts_only("ms24", x)["cross"])
    assert (
        example["counts"] == dict(switch=SIZE, from_first=SIZE)
        and example["total"] == example["matched"] == 2
    )
    assert h["labels"]["b_balanced"] == 0 and h["stats"]["AB"]["first"] == SIZE
    assert h["schedules"]["paired_188001"]["Crossed"]["signal"] == -1
    a[:, 0, 1] = [-3, 2, 2.1, 2, 8]
    assert audit_judge("ms24", x)["stats"]["AB"]["invariant"] == SIZE
    a[:, 0, 0] = [2, 2, 3, 2, 7]
    assert audit_judge("ms24", x)["stats"]["AB"]["ties"] == SIZE
    for t, (n, h) in TASKS.items():
        mask = np.zeros((n, 4), dtype=int)
        mask[:h, 0] = 1
        mask[:, 1:3] = draw(n, 2)
        mask[:h, 2] = 1 - mask[:h, 1]
        mask[:, 3] = mask[:, 1] ^ mask[:, 2]
        full = np.ones((3, n, 3, 2), dtype=int)
        choices = np.zeros((3, h, 3, 2, 4), dtype=int)
        choices[..., 0] = 1
        choices[:, :, 0, 1] = [0, 1, 0, 1]
        choices[:, :, 1, 0] = [0, 1, 0, 1]
        truth = choices[..., 0]
        full[:, :h] = np.where(mask[None, :h, 1, None, None], truth, truth[..., ::-1])
        got = outcomes(t, dict(mask=mask, full=full, choices=choices), 3, 1, 100)
        assert (
            got["joint"]["first"] == h * 3
            and got["decision"]["signal"]
            and got["decision"]["independent"]
        )
    print("Verified order, letter, content, exact equal logit and outcome examples.")


def main():
    arg = ArgumentParser()
    arg.add_argument("--test", action="store_true")
    arg.add_argument("--fast", action="store_true")
    arg.add_argument("--match", help="Run only the named chooser-writer-mode.")
    flags = arg.parse_args()
    if flags.test:
        examples()
        return
    for row in (BASE / "SHA256SUMS").read_text().splitlines():
        name = row[66:]
        assert (
            Path(name).name == name
            and row[:64] == sha256((BASE / name).read_bytes()).hexdigest()
        )
    book = json.loads((BASE / "decisions.json").read_text())
    for j, x in book["judges"].items():
        check_counts(j, read(j + ".npz"), x)
        report = x
        print(
            j, "AB and BA", *[round(report["stats"][k]["b"], 4) for k in ("AB", "BA")]
        )
    for key in book["results"]:
        if flags.match and key != flags.match:
            continue
        result = check_results(key, book, 200 if flags.fast else 10000)
        for task, d in result.items():
            print(
                key,
                task,
                *[
                    round(d["effects"]["values"][k]["mean"], 2)
                    for k in (
                        "signed_accuracy",
                        "signed_error",
                        "independent_effect_accuracy",
                    )
                ],
            )
    for key in book["letters"]:
        if flags.match and key != flags.match:
            continue
        for task, d in check_letters(key, book, 200 if flags.fast else 10000).items():
            print(
                key,
                task,
                *[
                    round(d["contrast"]["correct_" + t]["mean"], 2)
                    for t in ("raw", "matched", "remainder")
                ],
            )
    if flags.match:
        assert flags.match in book["results"] or flags.match in book["letters"]


if __name__ == "__main__":
    main()
