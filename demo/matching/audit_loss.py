"""Independent replay check from the public archive and ordered reward vector.

Unlike margin_transfer this enumerates every question option directly.
Only the counts of old gaps and changed integer credits leave the checker.
"""

import argparse
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from public_gpqa import read, rebuild, choices
from audit_question import groups, controls, verify

A, B = 1, 10


def grades(root, rewards):
    _, _, _, design, raw = read(root)
    _, old, _ = rebuild(root)
    labels, _ = controls(root, old)
    with ZipFile(root / "data.zip") as z:
        text = json.loads(z.read("data/gpqa_best_of_k/Skywork-Reward-Gemma-2-27B.json"))
    text.sort(key=lambda x: (x["question_id"], x["model_name"]))
    keys = {}
    fresh = []
    diffs = Counter()
    altered = 0
    n_changed = 0
    for i, (item, meta, curr) in enumerate(zip(text, design, old, strict=True)):
        name, id_, truth, display = meta
        assert (item["question_id"], item["model_name"]) == (id_, name)
        assert item["sampled_conflict_pairs"] == display
        new = {}
        for p in display:
            for j in p:
                pair = (item["prompt"], item["response_" + str(1 + j)])
                t = keys.setdefault(pair, len(keys))
                new[j] = float(rewards[t])
        gold, _, sides, opts = choices(truth, display)
        z = curr.copy()
        for r, perm in enumerate(opts):
            y = []
            for q, v, left in zip(gold, perm, sides, strict=True):
                a, b = (q, v) if left else (v, q)
                before, after = (x[a] > x[b] for x in (raw[B][i], new))
                y.append(int(after == left))
                altered += 1
                if before != after:
                    n_changed += 1
                    diffs[
                        (
                            i,
                            a,
                            b,
                            before == left,
                            raw[B][i][a] == raw[B][i][b],
                            new[a] == new[b],
                        )
                    ] += 1
            z[r, B] = sum(y)
        fresh.append(z)
    assert len(keys) == len(rewards) == 4329 and altered == 47750
    summary = dict(
        changes=n_changed,
        unique=len(diffs),
        old_ties=sum(u[4] for u in diffs),
        new_ties=sum(u[5] for u in diffs),
        adverse=sum(x for k, x in diffs.items() if k[3]),
    )
    return old, fresh, labels, summary


def no_offset(losses):
    # A forced local loss can be canceled by a different, negative loss
    # even when the total minimum is zero. Require no local increases.
    return all(np.min(v) >= 0 for v in losses)


def explore(before, after, claims):
    ds = [u[:, B] - v[:, B] for u, v in zip(before, after, strict=True)]
    hist = [
        Counter(zip(map(int, v[:, B] - v[:, A]), map(int, w), strict=True))
        for v, w in zip(before, ds, strict=True)
    ]
    affected = [
        sorted((x, y, n) for (x, y), n in h.items())
        for h in hist
        if any(y != 0 for x, y in h)
    ]
    result = dict(
        affected=len(affected),
        worst_loss=int(sum(d.max() for d in ds)),
        best_loss=int(sum(d.min() for d in ds)),
    )
    if result["affected"] <= 10:
        result["structure"] = [list(map(list, h)) for h in affected]
    for claim in claims:
        k, p = claim["k"], Q(claim["p"])
        verify(before, claim)
        forced = Q(0)
        best_low = 0
        for u, v, d in zip(before, after, ds, strict=True):
            score = u[:, B] - u[:, A]
            n = len(u)
            boundary = np.sort(score)[::-1][int(n * p)]
            assert 0 < p < 1
            above = score > boundary
            at = score == boundary
            below = score < boundary
            hit = d > 0
            top = Q(int(above.sum()), n)
            assert top <= p and p <= 1 - Q(int(below.sum()), n)
            # Above the threshold every option occurs in H. At the
            # threshold first spend all available unaffected mass.
            need = max(Q(0), p - top - Q(int((at & ~hit).sum()), n))
            forced = max(forced, Q(int((above & hit).sum()), n) + need)
            allowed = below | (at & (Q(int((~below).sum()), n) > p))
            best_low += int((v[allowed, B] - v[allowed, A]).max())
        ans = dict(share=str(p), unavoidable=str(forced), loser_ceiling=best_low)
        if no_offset(ds) and best_low < 1 and k == 1:
            ans["strict_upper"] = str(p - forced)
        if k > result["worst_loss"] and best_low < 1:
            ans["strict_exact"] = str(p)
        result[str(k)] = ans
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument(
        "--cert", type=Path, default=Path(__file__).with_name("product.json")
    )
    parser.add_argument("--save", type=Path)
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    with np.load(a.scores, allow_pickle=False) as f:
        y = f["score"]
    assert y.shape == (4329,) and np.isfinite(y).all()
    claims = json.loads(a.cert.read_bytes())
    old, new, labels, info = grades(a.root, y)
    record = dict(replay=sha256(y.tobytes()).hexdigest(), summary=info)
    for k, v, w in [
        ("rows", old, new),
        ("questions", groups(old, labels), groups(new, labels)),
    ]:
        record[k] = explore(v, w, claims[k])
        print(info, k, record[k]["1"], record[k]["13"], flush=True)
    if a.save:
        if not a.check and not a.save.exists():
            a.save.parent.mkdir(exist_ok=True, parents=True)
            with a.save.open("x") as f:
                f.write(json.dumps(record, indent=1, sort_keys=True) + "\n")
        assert record == json.loads(a.save.read_bytes())
        print("verified", a.save.name)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please enable assertions")
    main()
