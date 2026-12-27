"""A paired probe-to-decision test using the actual masked scoring tokens."""

import argparse
import numpy as np

from tiebench import sha256_file, model_path
from . import blind_probe as probe, uf_score as us, uf_checks as modern
from . import uf_lexical as lex, uf_external_data as ext
from . import report_orientation as human

DRAWS = 10000
HS = ("valid", "hs2", "arena", "reward")


def aggregate(y, groups, macro):
    """Exact paired seed and prompt bootstrap on the distinct cluster outcomes."""
    a = np.asarray(y, float)
    assert a.ndim == 2 and a.shape[1] == len(groups) and np.isfinite(a).all()
    if macro:
        return human.summarize(a / 100, groups, DRAWS)
    levels, ix, n = np.unique(groups, return_inverse=True, return_counts=True)
    m, s = len(n), len(a)
    stats = np.zeros((m, s))
    np.add.at(stats, ix.reshape(-1), a.T)
    rows, c = np.unique(np.column_stack((stats, n)), axis=0, return_counts=True)
    gen = np.random.default_rng(146333)
    seeds = gen.multinomial(s, np.ones(s) / s, size=DRAWS) / s
    samples = np.zeros((DRAWS, s))
    for j in range(0, DRAWS, 256):
        w = gen.multinomial(m, c / m, size=min(256, DRAWS - j)) @ rows
        samples[j : j + len(w)] = w[:, :s] / w[:, s, None]
    out = dict(
        point=float(a.mean()),
        per_fit=a.mean(1).tolist(),
        n=len(groups),
        prompts=len(levels),
        resamples=DRAWS,
    )
    for key, u in (("ci95", 0.025), ("ci975", 0.0125), ("ci9875", 0.00625)):
        out[key] = np.quantile((seeds * samples).sum(1), [u, 1 - u]).tolist()
    return out


def mean(z, w):
    return float(np.sum(z * w[None, :]) / (w.sum() * len(z)))


def cosine(x, y, w, remove=None):
    def dot(a, b):
        return (w[None, :] * a * b).sum()

    if remove is not None:
        cost = dot(remove, remove)
        if cost:
            x = x - dot(x, remove) / cost * remove
            y = y - dot(y, remove) / cost * remove
    norm = np.sqrt(dot(x, x) * dot(y, y))
    return float(dot(x, y) / norm) if norm > 0 else None


def assess(group, ids, clip, length, x, y, pred, macro, details=True):
    """x/y are two signed reward gaps in nats before taking a decision."""
    assert x.shape == y.shape == (len(x), len(ids)) and np.isfinite(x + y).all()
    assert group.shape == (len(ids),) and length.shape == clip.shape and min(length) > 0
    win = 50 * (np.sign(x) - np.sign(y))
    actual = x - y
    mass = np.abs(win)
    n = len(x)
    longer = (length[ids[:, 0]] - length[ids[:, 1]]).astype(float)
    basic = dict(longer=np.broadcast_to(longer, x.shape), shorter=np.broadcast_to(-longer, x.shape))
    masks = {
        "all": np.ones(len(group), bool),
        "uncut": ~clip[ids].any(1),
        "near": 10 * np.abs(longer) <= np.max(length[ids], axis=1),
        "equal": longer == 0,
    }
    out = {}
    for key, keep in masks.items():
        if not keep.any():
            continue
        g = group[keep]
        u, v, c = np.unique(g, return_inverse=True, return_counts=True)
        w = 1.0 / c[v.reshape(-1)] if macro else np.ones(len(g))
        shift = actual[:, keep]
        response = win[:, keep]
        scale = mass[:, keep]
        delta = basic["longer"][:, keep]
        result = {}
        amount = mean(scale, w)
        for k, z in {**basic, **pred}.items():
            assert z.shape == x.shape and np.isfinite(z).all()
            score = z[:, keep]
            T = np.sign(score) * response
            r = mean(T, w)
            detail = dict(
                T=r,
                conditional=(1.0 + r / amount) / 2 if amount else None,
                cos=cosine(score, shift, w),
                partial=cosine(score, shift, w, delta),
                mae=mean(abs(score - shift), w),
            )
            if details and (key == "all" or (key in ("uncut", "near") and k in ("logp", "longer"))):
                point = aggregate(T, g, macro)
                assert np.isclose(point["point"], r)
                detail["resampled"] = point
            result[k] = detail
        comp = {}
        if key == "all" and details:
            for k, z in {**basic, **pred}.items():
                if k not in ("longer", "lexical", "source"):
                    continue
                comp[k] = aggregate(
                    (np.sign(pred["logp"][:, keep]) - np.sign(z[:, keep])) * response, g, macro
                )
        record = dict(
            scores=result,
            change_pp=amount,
            weighted=macro,
            prompts=len(u),
            n=len(g),
            gaps=n * len(g),
            zero_mae=mean(abs(shift), w),
            vs=comp,
        )
        if key == "all" and details:
            for k, e in (("sign", result["logp"]["resampled"]), ("vs_longer", comp["longer"])):
                record["pass_" + k] = bool(n == 3 and e["ci9875"][0] > 0 and min(e["per_fit"]) > 0)
        out[key] = record
    return out


def predict(x, ids, packed, eos):
    """Compute one scalar displacement per document once, then subtract across pairs."""
    assert x.ndim == 4 and x.shape[1:3] == (2, 3)
    n = len(packed)
    offsets = np.r_[0, np.cumsum([len(k) for k in packed])]
    index = offsets[:-1]
    words = np.concatenate(packed).astype(np.int32, copy=False)
    assert len(index) == n and np.all(np.diff(offsets) > 0)
    assert words.max() < x.shape[-1] and words.min() >= 0
    i, j = ids.T

    def score(z):
        v = np.add.reduceat(z[words], index)
        final = words[offsets[1:] - 1]
        w = v - (z[final] * (final == eos))
        return v, w

    def contrast(d):
        return d[:, i] - d[:, j]

    result = {}
    for k, b, c in (("logp", 0, 0), ("logit", 0, 1), ("mixture", 0, 2), ("first", 1, 0)):
        sums = np.stack([score(z[b, c]) for z in x])
        result[k] = contrast(sums[:, 0])
        if k == "logp":
            result["normalized"] = contrast(sums[:, 0] / np.diff(offsets)[None, :])
            result["body"] = contrast(sums[:, 1])
    return result


def documents(data, which):
    off = data["offset"]
    return [data["tokens"][off[i] + data["q"][i] : off[i + 1]] for i in which]


def paired(u, v, ids):
    return (u[:, ids[:, 0]] - u[:, ids[:, 1]]), (v[:, ids[:, 0]] - v[:, ids[:, 1]])


def archive(arms, seeds):
    models = {}
    checks = {}
    for arm, seed in [("zs_base", 0), *[(a, s) for s in seeds for a in arms]]:
        models[arm, seed], checks[arm + "_" + str(seed)] = us.read(arm, seed)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path("zs"), local_files_only=True)
    for t in ext.FRAMES:
        base, l, c = models["zs_base", 0][t]
        bank = us.inputs(t)
        pairs, clip = us.tokenize(tok, bank)
        assert us.describe(pairs, clip) == us.rebuild(t)[0]
        docs = [y for _, y in pairs]
        assert np.array_equal([len(y) for y in docs], l) and np.array_equal(clip, c)

        def values(arm):
            return np.stack([models[arm, s][t][0] - base for s in seeds])

        yield t, (docs, l, c, values(arms[0]), values(arms[1]), checks)


def current(reader, seeds):
    ctx = modern.common(reader, False)
    values = np.stack([modern.paired(ctx, "natural", 0, s) for s in seeds])
    for t in ext.FRAMES:
        ids, v, l, clip = modern.frame(ctx, t)
        sl = ctx["indices"][t]
        a, b = values[:, 0, sl] - v, values[:, 1, sl] - v
        docs = documents(ctx["data"], np.arange(sl.start, sl.stop))
        assert np.array_equal([len(y) for y in docs], l)
        yield t, (docs, l, clip, a, b, ctx["receipts"])


def helpstudy(reader, arms, seeds):
    # Re-verify all scores and preserve the exact subset and repeated questions.
    x, _, m, cert = human.load(reader, "short", len(seeds), arms)
    for t in HS:
        use, ids = np.unique(x[t], return_inverse=True)
        ids = ids.reshape(-1, 2)
        assert np.array_equal(use[ids], x[t])
        group = x["group"][x[t][:, 0]]
        lens = (np.diff(x["offset"]) - x["q"])[use]
        yield (
            t,
            (documents(x, use), lens, x["clip"][use], m[arms[0]][:, use], m[arms[1]][:, use], cert),
            ids,
            group,
        )


def task_data(r, a, seeds):
    if a in ("orientation", "length"):
        yield from helpstudy(r, probe.PAIRS[a], seeds)
    else:
        rows = archive(probe.PAIRS[a], seeds) if r == "zs" else current(r, seeds)
        for t, packed in rows:
            frame = ext.load_frame(t, "pairs")
            ids = np.array([z["which"] for z in frame], np.int64)
            group = np.asarray([z["group"] for z in frame])
            yield t, packed, ids, group


def run(reader, group, n):
    seeds = probe.schedule(reader, group)[:n]
    a, b = probe.PAIRS[group]
    _, cfg = probe.spec(reader)
    probe_ids = {}
    features = {}
    for name, seed in probe.policies(reader, group, seeds):
        tag = name + "_" + str(seed)
        features[name, seed], probe_ids[tag] = probe.read(reader, name, seed)
    diff = np.stack([features[a, s] - features[b, s] for s in seeds])
    out = {}
    macro = group in ("orientation", "length")
    for t, (docs, lens, clip, p, q, checks), ids, g in task_data(reader, group, seeds):
        score = predict(diff, ids, docs, cfg["eos"])
        if not macro:
            frame = ext.load_frame(t, "pairs")
            delta = np.asarray([(1 - 2 * z["high"]) * z["gap"] for z in frame])
            array, _ = lex.read(t)
            words = array["scores"][:, 0] - array["scores"][:, 1]
            assert len(words) == len(g)
            for tag, z in (("source", delta), ("lexical", words)):
                score[tag] = np.broadcast_to(z, (len(seeds), len(z)))
        x, y = paired(p, q, ids)
        result = assess(g, ids, clip, lens, x, y, score, macro)
        out[t] = dict(checks=checks, results=result)
        print(
            t,
            {
                k: (round(v["T"], 3), round(v["cos"] or 0, 3))
                for k, v in result["all"]["scores"].items()
            },
            result["all"]["change_pp"],
            flush=True,
        )
    record = dict(
        reader=reader,
        group=group,
        seeds=list(seeds),
        protocol=probe.PLAN,
        tools=[sha256_file(k.__file__) for k in (us, probe, modern, human, lex)],
        program=sha256_file(__file__),
        probes=probe_ids,
        panels=out,
    )
    human.save(record, probe.OUT / reader / (group + "_" + str(n) + ".json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=probe.MODELS)
    p.add_argument("group", choices=probe.PAIRS)
    p.add_argument("--n", type=int, choices=(1, 2, 3), default=3)
    v = p.parse_args()
    run(v.reader, v.group, v.n)
