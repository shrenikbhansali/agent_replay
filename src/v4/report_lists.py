"""Evaluate the fixed HelpSteer choices on every subset of each complete validation list."""

from collections import Counter, defaultdict
import argparse
import numpy as np

from tiebench import hx, load_json, save_json, model_path, sha256_file
from . import ROOT, REPORT, tulu_data as t, report_tulu as history, fine_score
from . import report_orientation as exp, list_utility as u

PLAN = "7df419f361dc352b400882313d75ed824282a7cc336569f1453188a3c4781340"
DEST = REPORT / "lists"


def read_validation():
    hs = t.hs
    data = hs.ratings(t.STORAGE, False)
    exposed = {
        t.normalize(hs.pair(r)[0])
        for r in hs.lines(t.get(t.STORAGE, t.heads.models()["help"]["pairs"]))
    }
    stats = Counter()
    chosen = {}
    for q, items in data.items():
        if "validation" not in {r[-1] for r in items}:
            continue
        stats["validation"] += 1
        if {r[-1] for r in items} != {"validation"}:
            stats["multi_split"] += 1
        elif t.normalize(q) in exposed:
            stats["exposed"] += 1
        elif len({r[0] for r in items}) != len(items):
            stats["duplicates"] += 1
        elif not q or not all(a for a, g, s in items):
            stats["empty"] += 1
        elif len({sum(r[1][:4]) for r in items}) < 2:
            stats["constant"] += 1
        else:
            chosen[q] = [(a, g) for a, g, s in items]
            stats[f"size_{len(items)}"] += 1
    return chosen, stats


def encode(pairs, reader, mode):
    if reader == "tulu":
        yield from (v if k == "keep" else None for k, v in t.encode(t.tokenizer(), pairs, 1))
        return
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True, use_fast=True)
    if mode == "short":
        rows, _ = exp.bank.us.tokenize(tok, [dict(q=q, a=a) for q, a in pairs], reader)
        for p, c in rows:
            yield p + c, len(p)
        return
    cfg = {"enable_thinking": False} if reader == "qwen3" else {}

    def ids(x):
        return tok(x, add_special_tokens=False, padding=False, truncation=False)["input_ids"]

    for q, a in pairs:
        p = ids(
            tok.apply_chat_template(
                [dict(role="user", content=q)], add_generation_prompt=True, tokenize=False, **cfg
            )
        )
        c = ids(a + (tok.eos_token or ""))
        yield (p + c, len(p)) if len(p + c) <= 2048 else None


def map_groups(a, reader, mode):
    """Join independently tokenized original texts to scored IDs. Never join by grade alone."""
    chosen, stats = read_validation()
    docs = [(q, s) for q, items in chosen.items() for s, g in items]
    inputs = dict(zip(docs, encode(docs, reader, mode), strict=True))
    at = defaultdict(list)
    known = set(map(tuple, a["valid"].tolist()))
    assert len(known) == len(a["valid"])
    for j in np.unique(a["valid"]):
        text = a["tokens"][a["offset"][j] : a["offset"][j + 1]]
        at[(len(text), int(a["q"][j]), tuple(text))].append(int(j))
    all_g = []
    reached = set()
    used = set()
    for q, items in chosen.items():
        matches = []
        for text, grade in items:
            x = inputs[q, text]
            if x is None:
                matches.append([])
                continue
            y, n = x
            matches.append(at.get((len(y), n, tuple(y)), []))
        if any(len(m) > 1 for m in matches):
            stats["ambiguous"] += 1
            continue
        links = {
            (j[0], k[0])
            for j, (_, g) in zip(matches, items)
            if j
            for k, (_, h) in zip(matches, items)
            if k and sum(g[:4]) > sum(h[:4])
        }
        reached.update(links & known)
        if not all(matches):
            stats["missing"] += 1
            continue
        order = [z[0] for z in matches]
        if len(set(order)) != len(order):
            stats["collision"] += 1
            continue
        if not links <= known:
            stats["incomplete"] += 1
            continue
        assert not used.intersection(order)
        used.update(order)
        f = np.asarray(
            [
                (*g, int(a["offset"][i + 1] - a["offset"][i] - a["q"][i]), len(s))
                for i, (s, g) in zip(order, items, strict=True)
            ],
            dtype=np.int64,
        )
        assert len(set(a["group"][order])) == 1
        all_g.append((t.normalize(q), f, order))
        stats[f"kept_{len(order)}"] += 1
    assert known == reached, (len(known), len(reached))
    stats.update(strict_links=len(known), retained=len(all_g), unique_keys=len({g[0] for g in all_g}))
    return all_g, dict(stats)


def historical(precision, models):
    a, p, _ = t.load()
    a.update(valid=p["valid"], group=a["query"])
    lengths = np.diff(a["offset"]) - a["q"]
    assert models[0] == "base"
    r = {}
    proof = {"bank": sha256_file(t.LOCK)}

    def vec(k, x):
        r[k] = x[None, :]

    for m in models:
        if precision == "bf16":
            v, _ = history.score.load(m, a)
            path = t.LOCAL / m
        else:
            v, _ = fine_score.load(m, "orientation", precision, a)
            path = fine_score.folders(m, "orientation", precision)
        proof[m] = sha256_file(path / "complete.json")
        v = v.astype(float)
        vec(m + "_raw", v.sum(1))
        vec(m + "_rawmean", v.sum(1) / lengths)
        if m == "base":
            ref = v
            continue
        score = history.convert(v - ref, lengths)
        for key, value in score.items():
            vec(m + "_" + key, value)
        vec(m + "_reverse", -score["total"])
    return a, r, proof


def experimental(reader, mode, n, arms):
    a, _, v, proof = exp.load(reader, mode, n, arms)
    fetch = exp.trial if mode == "short" else exp.full
    ref, hashval = fetch.reference(reader, a, proof["data"])
    assert hashval == proof["reference"]
    length = np.diff(a["offset"]) - a["q"]
    r = {"base_raw": np.broadcast_to(ref, (n, len(ref)))}
    r["base_rawmean"] = r["base_raw"] / length
    for method, w in v.items():
        r[method + "_total"] = w
        r[method + "_mean"] = w / length
        r[method + "_reverse"] = -w
        r[method + "_raw"] = w + ref
        r[method + "_rawmean"] = (w + ref) / length
    return a, r, dict(reference=hashval, cover=hx(proof), data=proof["data"])


def run(reader="tulu", mode="bf16", n=1, extra=False, check=False):
    assert sha256_file(ROOT / "prereg/v4_lists.md") == PLAN
    if reader == "tulu":
        assert mode in ("bf16", "fp16", "fp32") and n == 1
        names = t.MODELS if extra else t.MODELS[:5]
        a, r, proof = historical(mode, names)
        pairs = [("help_total", m + "_total") for m in names[2:]]
        main = "help_total"
    else:
        assert mode in exp.MODES and (not extra or mode == "short")
        names = exp.MAIN + (("short", "coin") if extra else ())
        a, r, proof = experimental(reader, mode, n, names)
        pairs = [("higher_total", m + "_total") for m in names if m != "higher"]
        main = "higher_total"
    groups, stats = map_groups(a, reader, mode)
    labels, features, ids = zip(*groups)
    rewards = {k: [v[:, j] for j in ids] for k, v in r.items()}
    result = u.analyze(features, rewards, labels, pairs)
    x, y = a["valid"].T
    row = {}
    for name in names[int(reader == "tulu") :]:
        s = r[name + "_total"][:, x] - r[name + "_total"][:, y]
        w = np.mean(np.sign(s) * 0.5 + 0.5, 0)
        row[name] = history.interval(w, a["group"][x])
    report = dict(
        plan=PLAN,
        policy=list(names),
        reader=reader,
        mode=mode,
        n=n,
        receipts=proof,
        groups=stats,
        links=row,
        program=sha256_file(__file__),
        estimator=sha256_file(u.__file__),
        **result,
    )
    target = DEST / (f"{reader}_{mode}_{n}" + ("_extended" if extra else "") + ".json")
    if check or target.exists():
        assert load_json(target) == report
    else:
        print("saved", save_json(target, report))
    print(stats)
    for key, p in result["panels"].items():
        print(
            key,
            p["prompts"],
            {
                k: round(p["methods"][k]["means"][0], 4)
                for k in (
                    "uniform",
                    "short_tokens",
                    "long_tokens",
                    *(m + "_total" for m in names if m != "base"),
                )
            },
            "delta",
            p["minus_uniform"][main]["means"][0],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", choices=("tulu", "qwen3", "o37"))
    parser.add_argument("mode", choices=("bf16", "fp16", "fp32", *exp.MODES))
    parser.add_argument("--n", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
