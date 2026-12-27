"""Does a training-only direction reach archived unaided greedy responses?"""

from collections import Counter
from itertools import product
import numpy as np
from tiebench import save_json, load_json, sha256_file, hx, model_path
from . import ROOT, REPORT
from . import hidden_preference as h
from . import uf_lexical as lex
from . import uf_score as us
from . import uf_external_data as e
from . import ifeval_data as it
from .report_lexical import LOCKED

PLAN = "a03b0a1bf1e8832197dce5a6185f49710c0b73e41418c1c57c0807efa26e085c"
DRAWS = 10000


def prefix(x, y):
    n = min(len(x), len(y))
    return next((i for i in range(n) if x[i] != y[i]), n)


def metric(x, y):
    return 50.0 * (1 + np.sign(x - y))


def lexical_weights(tok):
    lex.verify()
    assert sha256_file(lex.LOCK) == LOCKED
    lock = load_json(lex.LOCK)
    assert lock["source"] == sha256_file(lex.__file__)
    texts, digest = lex.training()
    assert digest == lock["train"]
    idf, w, delta = lex.fit(texts, len(tok))
    assert lex.signature(dict(w=w, idf=idf)) == lock["signature"]
    assert delta == lock["log_length_delta"] < 0
    return idf, w


def archive(tok, grader, records, prompts, a, s):
    folder = e.destination(a, s)
    receipt = load_json(folder / "complete.json")
    saved = folder / "private_generations.json"
    assert sha256_file(saved) == receipt["private_gen_sha256"]
    data = load_json(saved)["ifeval"]
    prior = records[a, s]["ifeval_256"]
    assert len(prompts) == len(data) == len(prior) == 256
    generated = [z["gen"] for z in data]
    assert [int(z["key"]) for z in prompts] == [z["key"] for z in data] == [z["key"] for z in prior]
    assert list(map(len, generated)) == [z["char_len"] for z in prior]
    checks = [grader(q["key"], text) for q, text in zip(prompts, generated, strict=True)]
    encoded, clip = us.tokenize(
        tok, [dict(q=q["prompt"], a=y) for q, y in zip(prompts, generated, strict=True)]
    )
    return dict(
        text=generated,
        ids=[y for _, y in encoded],
        clip=clip,
        old=[int(z["strict_pass"]) for z in prior],
        strict=[int(c[0]) for c in checks],
        verified=receipt["private_gen_sha256"],
    )


def pack(raw, idf, w):
    out = {}
    for a, rows in raw.items():
        ids = [x for r in rows for x in r["ids"]]

        def matrix(v):
            return np.array(v).reshape(len(rows), -1)

        val = dict(
            score=matrix(lex.score(ids, idf, w)),
            short=matrix(lex.score([t[:64] for t in ids], idf, w)),
            length=matrix(list(map(len, ids))),
            chars=matrix([len(y) for r in rows for y in r["text"]]),
            words=matrix([len(y.split()) for r in rows for y in r["text"]]),
            empty=matrix([not y for r in rows for y in r["text"]]),
        )
        for key in ("clip", "old", "strict"):
            val[key] = np.array([r[key] for r in rows])
        out[a] = val
    return out


def divergence(raw, w):
    pos = []
    first = []
    same = []
    for a, b in zip(raw["released"], raw["reversed"], strict=True):
        p = []
        f = []
        for x, y in zip(a["ids"], b["ids"], strict=True):
            j = prefix(x, y)
            p.append(j)
            f.append(metric(w[x[j]], w[y[j]]) if j < min(len(x), len(y)) else 50.0)
        pos.append(p)
        first.append(f)
        same.append([i == j for i, j in zip(a["text"], b["text"], strict=True)])
    return np.array(pos), np.array(first), np.array(same)


def bootstrap(groups, values, draws=DRAWS):
    rng = np.random.default_rng(143179)
    keys = [k for k, (v, m) in values.items() if m.any()]
    p = len(groups)
    assert len(set(groups)) == p
    v = np.stack([values[k][0] for k in keys], axis=-1)
    m = np.stack([values[k][1] for k in keys], axis=-1)
    assert v.shape == m.shape == (3, p, len(keys)) and np.isfinite(v).all() and m.dtype == bool
    joint = lambda z: z.transpose(1, 0, 2).copy().reshape(p, -1).astype(float)
    temp = joint(np.concatenate([v * m, m], axis=-1))
    seed = rng.multinomial(3, [1 / 3] * 3, size=draws)
    scores = []
    for i in range(0, draws, 250):
        sw = seed[i : i + 250]
        sample = rng.multinomial(p, np.full(p, 1 / p), size=len(sw))
        agg = (sample @ temp).reshape(len(sw), 3, -1)
        a, b = np.split(np.einsum("ijk,ij->ik", agg, sw), 2, axis=1)
        with np.errstate(invalid="ignore"):
            scores.append(a / b)
    trials = np.concatenate(scores)
    out = {}
    for j, k in enumerate(keys):
        x, mask = values[k]
        n = int(mask.sum())
        out[k] = dict(
            n=n,
            point=float(x[mask].mean()),
            groups=int(mask.any(0).sum()),
            per_seed=[float(a[z].mean()) if z.any() else None for a, z in zip(x, mask, strict=True)],
            ci95=np.nanpercentile(trials[:, j], [2.5, 97.5]).tolist(),
            draws=int(np.isfinite(trials[:, j]).sum()),
        )
    return out


def analyze(data, div, groups, overlaps, draws=DRAWS):
    a, b = data["released"], data["reversed"]
    pos, initial, same = div
    accuracy = metric(a["score"], b["score"])
    lengths = metric(b["length"], a["length"])
    full = np.ones_like(accuracy, bool)
    similar = 4 * np.maximum(a["length"], b["length"]) <= 5 * np.minimum(a["length"], b["length"])
    ok = (a["strict"] == 1) & (b["strict"] == 1)
    cut = (a["length"] >= 510) | (b["length"] >= 510)
    mask = full & ~overlaps[None, :]
    clip = (a["clip"] + b["clip"]) > 0
    old = (a["old"] == 1) & (b["old"] == 1)
    subset = dict(
        all=full,
        similar=similar,
        both_pass=ok,
        both_local=old,
        distinct=~same,
        nocap=~cut,
        disjoint=mask,
        conservative=mask & ~cut & ~clip & similar,
        matched_words=a["words"] == b["words"],
    )
    values = {"identify_" + k: (accuracy, z) for k, z in subset.items()}
    values.update(
        length_only=(lengths, full),
        over_length=(accuracy - lengths, full),
        prefix_length=(pos, full),
        first_difference=(initial, full),
        first64=(metric(a["short"], b["short"]), full),
        same_text=(100.0 * same, full),
        near_cap=(100.0 * cut, full),
        score_difference=(a["score"] - b["score"], full),
        lexical_length_disagree=(accuracy, (accuracy - 50) * (lengths - 50) < 0),
    )
    for k in ("strict", "old"):
        f, r = a[k], b[k]
        values[k + "_change"] = (100.0 * (f - r), full)
        values[k + "_only_released"] = (100.0 * ((f == 1) & (r == 0)), full)
        values[k + "_only_reversed"] = (100.0 * ((r == 1) & (f == 0)), full)
    for k in ("length", "words", "chars"):
        values["difference_" + k] = (a[k] - b[k], full)
    for x, y in product(("released", "random", "tie_aware"), ("reversed", "random", "tie_aware")):
        if x == "released" and y != "reversed" or y == "reversed" and x != "released":
            values[x + "_vs_" + y] = (metric(data[x]["score"], data[y]["score"]), full)
    contrasts = bootstrap(groups, values, draws)
    arm = {}
    for k, v in data.items():
        arm[k] = {label: float(z.mean()) for label, z in v.items()}
        arm[k].update(
            changed_grades=int((v["old"] != v["strict"]).sum()),
            near_cap=int((v["length"] >= 510).sum()),
        )
    m = contrasts["identify_all"]
    return dict(arms=arm, contrasts=contrasts, positive=m["ci95"][0] > 50 and min(m["per_seed"]) > 50)


def run():
    from transformers import AutoTokenizer

    assert sha256_file(ROOT / "prereg/v4_hidden_generation.md") == PLAN
    grader, _ = it.scorer()
    tok = AutoTokenizer.from_pretrained(model_path("zs"), use_fast=True, local_files_only=True)
    idf, w = lexical_weights(tok)
    _, records, _ = h.archive()
    prompts = load_json(it.SUB)
    groups = np.array([hx(e.norm(z["prompt"])) for z in prompts])
    repeated = Counter(groups)
    train, _, _ = e.overlaps()
    overlap = np.array([p in train for p in groups])
    raw = {}
    for a in h.ARMS:
        raw[a] = [archive(tok, grader, records, prompts, a, s) for s in h.SEEDS]
    data = pack(raw, idf, w)
    result = analyze(data, divergence(raw, w), groups, overlap)
    sources = {a: [row["verified"] for row in arr] for a, arr in raw.items()}
    rec = dict(
        history=h.E15,
        protocol=PLAN,
        source=sha256_file(__file__),
        weights=LOCKED,
        subset=it.OLD,
        official=dict(code=it.SOURCE, nltk=it.NLTK, scorer=sha256_file(it.__file__)),
        generation=sources,
        prompts=len(repeated),
        overlap=int(overlap.sum()),
        draws=DRAWS,
        **result,
    )
    print("n", len(repeated), "overlap", overlap.sum(), "positive", result["positive"])
    for k in (
        "identify_all",
        "first64",
        "first_difference",
        "length_only",
        "strict_change",
        "old_change",
    ):
        print(k, rec["contrasts"][k])
    save_json(REPORT / "hidden/generation.json", rec, overwrite=True)


if __name__ == "__main__":
    run()
