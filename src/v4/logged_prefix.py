"""Decompose observed position scores over the prefix of a verified reply."""

from collections import Counter
import json
import os
from pathlib import Path
from statistics import mean


def decompose(k, tokens, pick):
    """Tokens include a distinct stop marker. Candidate indexes start at zero."""
    good = sorted(tokens)
    assert pick in good and 0 <= min(good) <= max(good) < k and k > 1
    score = {i: 1 - 2 * i / (k - 1) for i in good}
    relative = {
        i: 1 - 2 * j / max(1, len(good) - 1) if len(good) > 1 else 0
        for j, i in enumerate(good)
    }

    def avg(s, ids):
        return mean(s[i] for i in ids)

    ids = good
    start = avg(score, ids)
    delta = []
    remaining = []
    rel = 0
    for j, t in enumerate(tokens[pick]):
        after = [i for i in ids if tokens[i][j] == t]
        if len(after) < len(ids):
            if not delta:
                rel = avg(relative, after)
            delta.append(avg(score, after) - avg(score, ids))
            remaining.append(len(after))
            ids = after
        if len(ids) == 1:
            break
    assert set(ids) == {i for i in good if tokens[i] == tokens[pick]}
    residual = score[pick] - avg(score, ids)
    assert abs(start + sum(delta) + residual - score[pick]) < 1e-12
    return dict(
        uniform=start,
        first=delta[0] if delta else 0,
        later=sum(delta[1:]),
        residual=residual,
        logged=score[pick],
        relative_first=rel,
        relative_logged=relative[pick],
        alternatives=len(good),
        remaining=remaining[0] if remaining else len(ids),
        splits=len(delta),
        tokens=len(tokens[pick]),
        unresolved=len(ids) > 1,
    )


def fixtures():
    # Two passing positions in a list containing failures.
    t = {1: [9, 2, 0], 3: [9, 7, 0]}
    x = decompose(5, t, 1)
    assert (x["uniform"], x["first"], x["later"], x["remaining"]) == (0, 0.5, 0, 1)
    # A fork after the first. Check the uniform expectation of each contribution.
    t = {0: [1, 2, 0], 1: [1, 3, 0], 2: [4, 0]}
    xs = [decompose(3, t, i) for i in t]
    assert xs[0]["first"] == xs[0]["later"] == 0.5 and xs[0]["splits"] == 2
    assert not any(sum(x[f] for x in xs) for f in ["first", "later"])
    # Equal encodings and a candidate that ends earlier.
    t = {0: [1, 0], 1: [1, 0], 2: [1, 2, 0]}
    x = decompose(3, t, 0)
    assert x["first"] == x["residual"] == 0.5 and x["unresolved"]
    x = decompose(3, {2: t[2]}, 2)
    assert x["uniform"] == -1 and x["first"] == x["later"] == 0


def summary(rows):
    means = [
        "uniform",
        "first",
        "later",
        "residual",
        "logged",
        "relative_first",
        "relative_logged",
    ]
    return dict(
        n=len(rows),
        means={k: mean(r[k] for r in rows) for k in means},
        split_histogram=Counter(str(r["splits"]) for r in rows),
        split_tokens=sum(r["splits"] for r in rows),
        target_tokens=sum(r["tokens"] for r in rows),
        multiple_after_first=sum(r["remaining"] > 1 for r in rows),
        unresolved=sum(r["unresolved"] for r in rows),
    )


def main():
    from transformers import AutoTokenizer
    from tiebench import sha256_file, model_path
    from . import REPORT, ROOT
    from . import wild_bank as b
    from .recognition_public_panel import save

    os.umask(0o077)
    fixtures()
    m = json.loads(b.META.read_bytes())
    assert m["spec"] == b.protocol() and m["digest"] == sha256_file(b.LOCAL)
    rows = json.loads(b.LOCAL.read_bytes())[0]
    assert len(rows) == 2048 and sum(len(r["pass_idxs"]) > 1 for r in rows) == 753
    report = dict(
        source=sha256_file(Path(__file__)),
        plan=sha256_file(ROOT / "prereg/v4_logged_prefix.md"),
        sample=sha256_file(b.META),
        models={},
    )
    for key in ["o37", "qwen3"]:
        path = model_path(key)
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        old = b.DIR / "enrolled" / f"{key}_162101.json"
        frozen = json.loads(old.read_bytes())["train"]
        out = []
        for r in rows:
            tokens = {
                i: tok.encode(r["candidates"][i], add_special_tokens=False)
                + [tok.eos_token_id]
                for i in r["pass_idxs"]
            }
            assert all(tok.eos_token_id not in v[:-1] for v in tokens.values())
            out.append(decompose(r["k"], tokens, r["jud_idx"]))
        all_rows = summary(out)
        ties = summary([v for v in out if v["alternatives"] > 1])
        assert all_rows["target_tokens"] == frozen["total_answers"]
        assert ties["n"] == frozen["roots"] == 753
        assert (
            abs(ties["means"]["relative_first"] - frozen["signed"]["Logged"]["active"])
            < 1e-10
        )
        assert abs(ties["means"]["relative_logged"] - frozen["mean_rank"]) < 1e-10
        report["models"][key] = dict(
            all=all_rows,
            ties=ties,
            sole=summary([v for v in out if v["alternatives"] == 1]),
            enrollment=sha256_file(old),
            tokenizer=sha256_file(path / "tokenizer.json"),
        )
    print(report)
    dest = REPORT / "pairing-probe"
    dest.mkdir(exist_ok=True, parents=True)
    save(dest / "logged-prefix.json", report)


if __name__ == "__main__":
    main()
