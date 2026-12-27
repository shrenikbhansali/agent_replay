"""Factorial comparison of histories changing unmatched and matched end markers."""

import argparse
import numpy as np
from tiebench import sha256_file, save_json
from . import uf_checks as check
from . import uf_design as d
from . import uf_bank as b
from . import uf_terminal as term
from . import uf_free as free
from . import report_free as rf
from . import uf_external_data as e
from . import uf_lexical as lex

ARMS = ("released", "endp", "endn", "reversed")
DRAWS = 10000


def decompose(y):
    """Shape (four conditions, seeds, observations)."""
    assert y.ndim == 3 and y.shape[0] == 4 and np.isfinite(y).all()
    a, b0, c, d0 = y.astype(float)
    full = a - d0
    end = ((a - c) + (b0 - d0)) / 2
    rest = ((a - b0) + (c - d0)) / 2
    np.testing.assert_allclose(end + rest, full, atol=1e-10)
    return dict(
        full=full,
        end=end,
        other=rest,
        end_when_other_plus=a - c,
        end_when_other_minus=b0 - d0,
        other_when_end_plus=a - b0,
        other_when_end_minus=c - d0,
        interaction=(a - c) - (b0 - d0),
    )


def paired(z, groups, draws=DRAWS):
    a = decompose(z)
    v = np.stack(list(a.values()), -1)
    n, p, k = v.shape
    names, ids = np.unique(groups, return_inverse=True)
    assert len(ids) == p
    m = len(names)
    arr = np.zeros((m, n, k))
    np.add.at(arr, ids, v.transpose(1, 0, 2))
    sizes = np.bincount(ids)
    rng = np.random.default_rng(143210)
    seeds = rng.multinomial(n, np.full(n, 1 / n), size=draws) / n
    out = []
    for start in range(0, draws, 128):
        w = seeds[start : start + 128]
        take = rng.multinomial(m, np.full(m, 1 / m), size=len(w)).astype(float)
        levels = (take @ arr.reshape(m, -1)).reshape(-1, n, k)
        out.append(np.einsum("ij,ijk->ik", w, levels) / (take @ sizes)[:, None])
    samples = np.concatenate(out)
    agg = {}
    for j, key in enumerate(a):
        q = np.percentile(samples[:, j], [0.625, 2.5, 97.5, 99.375])
        agg[key] = dict(
            point=float(v[:, :, j].mean()),
            per_seed=v[:, :, j].mean(1).tolist(),
            ci95=q[[1, 2]].tolist(),
            ci9875=q[[0, 3]].tolist(),
        )
    return dict(
        n=p,
        groups=m,
        levels={arm: float(x.mean()) for arm, x in zip(ARMS, z, strict=True)},
        effects=agg,
    )


def lexical(text, weights, equal):
    values = []
    for items in zip(*text, strict=True):
        width = min(128, min(map(len, items))) if equal else 128
        col = [
            float(lex.score([x[:width]], weights["original_idf"], weights["original_w"])[0])
            if x and width
            else 0.0
            for x in items
        ]
        values.append(col)
    return np.array(values).T


def writer(reader, seeds, certify):
    assert sha256_file(rf.wt.LOCK) == rf.WEIGHT
    weights = rf.wt.read()
    all_sets = {t: [] for t in free.data.TASKS}
    checks = {}
    for seed in seeds:
        temp = {t: [] for t in all_sets}
        for arm in ARMS:
            bank, params, tok, receipt = free.read(reader, arm, seed, certify)
            checks[arm + "_" + str(seed)] = receipt
            for t in temp:
                temp[t].append(rf.decode(t, bank, params, tok))
        for t, rows in temp.items():
            words = [ids for ids, _ in rows]
            levels = {k: np.stack([v[k] for _, v in rows]) for k in ("length", "limit", "words")}
            if t == "ifeval":
                levels["pass"] = np.stack([v["pass"] for _, v in rows])
            levels["text128"] = lexical(words, weights, False)
            levels["common128"] = lexical(words, weights, True)
            all_sets[t].append(levels)
    result = {}
    for t, records in all_sets.items():
        groups = [v["uid"] for v in free.data.prompts(t)]
        result[t] = {k: paired(np.stack([r[k] for r in records], 1), groups) for k in records[0]}
        print(t, result[t]["length"], flush=True)
    return result, checks


def rewards(reader, seeds, certify):
    ctx = check.common(reader, certify)
    data = ctx["data"]
    flags = np.array([z["tie"] for z in d.read("natural")])
    focus, report = term.split(data, flags, term.EOS[reader])
    assert free.data.tokenizer(reader).eos_token_id == term.EOS[reader]
    scores = []
    for seed in seeds:
        plus, minus = check.paired(ctx, "natural", 0, seed)
        p, m = check.paired(ctx, "natural", term.RULE, seed)
        for orient in (1, -1):
            label = ctx["labels"]["natural", term.RULE, orient, seed]
            assert np.all(label[focus] == orient) and np.all(label[flags & ~focus] == -orient)
            assert np.all(label[~flags] == 1)
        scores.append([plus, p, m, minus])
    scores = np.stack(scores, 1)
    result = {}
    for t in e.FRAMES:
        ids, ref, _, _ = check.frame(ctx, t)
        rows = e.load_frame(t, "pairs")
        high = np.array([r["high"] for r in rows])
        groups = np.array([r["group"] for r in rows])
        dif = scores[:, :, ctx["indices"][t]] - ref
        side = dif[:, :, ids[:, 0]] - dif[:, :, ids[:, 1]]
        votes = 50 * (1 + np.sign(side) * (1 - 2 * high))
        result[t] = paired(votes, groups)
        print(t, result[t], flush=True)
    return result, ctx["receipts"], report


def run(reader, n, with_text, certify):
    seeds = d.SEEDS[:n]
    panel, checks, counts = rewards(reader, seeds, certify)
    out = dict(
        design=b.FROZEN,
        protocol=term.PLAN,
        reader=reader,
        seeds=list(seeds),
        end=counts,
        preference=panel,
        fits=checks,
        draws=DRAWS,
        analysis=sha256_file(__file__),
    )
    if with_text:
        out["free"], out["generation"] = writer(reader, seeds, certify)
    suffix = "_text" if with_text else ""
    save_json(b.PUBLIC / reader / f"ending_{n}s{suffix}.json", out, overwrite=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=d.MODELS)
    p.add_argument("--n", type=int, default=3, choices=[1, 2, 3])
    p.add_argument("--text", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.reader, a.n, a.text, a.check)
