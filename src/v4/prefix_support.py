"""Count eligible later choice points with a same-context depth control. Development only."""

import json
from collections import Counter
import os
from pathlib import Path
from statistics import median


def decisions(tokens, pick, mirror):
    ids = sorted(tokens)
    at, counts = [], Counter()
    for j, t in enumerate(tokens[pick]):
        nxt = [i for i in ids if tokens[i][j] == t]
        if len(nxt) < len(ids):
            # Track whether the chosen text and an alternative with a
            # different next token each change positions under the old reflection.
            active = mirror[pick] != pick and any(
                mirror[i] != i for i in ids if i not in nxt
            )
            # The immediately preceding token then had exactly the same set
            # of surviving successful candidates and was not a split.
            previous = j > 0 and (not at or j > at[-1][0] + 1)
            at.append((j, active, previous))
        ids = nxt
        if len(ids) == 1:
            break
    if len(at) < 2:
        return [], counts
    counts["lists"] = 1
    counts["first_moves"] = int(at[0][1])
    counts["lists_with_any_later_move"] = int(any(move for _, move, _ in at[1:]))
    counts["lists_with_any_later_control"] = int(any(prev for _, _, prev in at[1:]))
    counts["lists_with_any_later_both"] = int(
        any(move and prev for _, move, prev in at[1:])
    )
    counts["lists_with_all_later_both"] = int(
        all(move and prev for _, move, prev in at[1:])
    )
    counts["lists_with_every_split_active_and_controlled"] = int(
        all(move and prev for _, move, prev in at)
    )
    for _, move, prev in at[1:]:
        counts["later"] += 1
        counts["later_moved"] += int(move)
        counts["later_preceded_by_non_split"] += int(prev)
        counts["later_moved_with_control"] += int(move and prev)
    return [q[0] for q in at], counts


def fixtures():
    tok = {0: [1, 3, 0], 1: [1, 2, 0], 2: [3, 0]}
    a, s = decisions(tok, 0, [2, 1, 0])
    assert a == [0, 1] and not s["later_moved"] and not s["later_preceded_by_non_split"]
    tok = {0: [8, 1, 4, 3, 0], 1: [8, 1, 4, 2, 0], 2: [8, 3, 0]}
    a, s = decisions(tok, 0, [1, 0, 2])
    assert a == [1, 3] and not s["first_moves"] and s["later_moved_with_control"] == 1


def main():
    from transformers import AutoTokenizer
    from tiebench import model_path, sha256_file, hx
    from . import REPORT, public_order as o
    from .recognition_public_panel import save

    os.umask(0o077)
    fixtures()
    ref = json.loads(o.DESIGN.read_bytes())
    assert o.source() == ref["source"] and ref["veto"] == []
    meta = json.loads(o.w.bank.META.read_bytes())
    assert sha256_file(o.w.bank.LOCAL) == meta["digest"]
    rows = json.loads(o.w.bank.LOCAL.read_bytes())[0]
    assert hx([[r["id"], o.order(r)] for r in rows]) == ref["order"]
    out = dict(source=sha256_file(Path(__file__)), old=sha256_file(o.DESIGN), models={})
    for key in ("o37", "qwen3"):
        tok = AutoTokenizer.from_pretrained(model_path(key), local_files_only=True)
        total, first, later = Counter(), [], []
        for r in rows:
            if len(r["pass_idxs"]) < 3:
                continue
            tokens = {
                i: tok.encode(r["candidates"][i], add_special_tokens=False)
                + [tok.eos_token_id]
                for i in r["pass_idxs"]
            }
            a, c = decisions(tokens, r["jud_idx"], o.order(r))
            if a:
                first.append(a[0])
                later.extend(a[1:])
                total.update(c)
        assert total["lists"] == 244 and total["later"] == 315
        out["models"][key] = dict(
            counts=total,
            median_first_zero_based=median(first),
            median_later_zero_based=median(later),
        )
    print(out)
    save(REPORT / "pairing-probe/prefix-support.json", out)


if __name__ == "__main__":
    main()
