"""Signed model-file tests on the published DPO changes using only SFT probes."""

import argparse
from pathlib import Path
import numpy as np
import sentencepiece as sp
from tiebench import load_json, save_json, sha256_file, model_path
from . import random_direction as rp
from . import zephyr_trace as ze, negative_score as neg
from .tulu_data import STORAGE
from .uf_revision import PATH
from .report_negative import reduce
import expand as ext
import readout as read
import decisions as dec
import omitted

d = dec.d


def directions(k):
    bos, avg = rp.verify(k)
    random = np.random.Generator(np.random.PCG64(45108)).standard_normal(len(bos))
    vec = dict(average=avg, bos=bos, sign=np.sign(avg), ones=np.ones(len(bos)), normal=random)
    return {n: read.unit(x.astype(np.float64)) for n, x in vec.items()}


def token_scores(bank, vector, split=None, mode="tail"):
    f = d.features(bank)
    total = d.counts(bank)[0].sum(0)
    if split is not None:
        z = sum(dec.influence(total, vector, mode, split == b) for b in (0, 1))
    else:
        z = dec.influence(total, vector, mode)
    return dec.value(bank, f, z)


def tulu():
    old = load_json(PATH / "head_readout.json")
    assert sha256_file(PATH / "head_readout.json") == d.CENSUS
    hist, _, _ = ext.inputs(STORAGE, old)
    names = ext.NAMES
    first = len(ext.OLD)
    pred = {m: {k: read.predictor(hist[k], m) for k in names} for m in ("tail", "all")}
    cols = np.stack([p["w"] for p in pred["tail"].values()], axis=1)
    raw = {}
    for i, k in enumerate(names):
        # Fit column k only to its documented file. These are diagnostics, not used for the SFT probe.
        z = np.zeros(5120)
        for s, v in read.chunks(STORAGE, k):
            z += v.T @ cols[s, i]
        raw[k] = read.unit(z)
    labels = directions("base")
    signed = {**labels, "common6": read.unit(np.sum([raw[k] for k in ext.OLD if k != "hh"], axis=0))}
    signed["five"] = read.unit(sum(raw[k] for k in ext.OLD if k not in ("mean", "overall")))
    single = {"from_" + k: raw[k] for k in ext.OLD}
    # All 7 x 6 ordered mismatches; average their direction after normalization.
    wrong = []
    for i, k in enumerate(ext.OLD):
        x = np.zeros((5120, first))
        for s, v in read.chunks(STORAGE, k):
            x += v.T @ cols[s, :first]
        wrong.extend(read.unit(x[:, j]) for j in range(first) if i != j)
    signed["wrong"] = read.unit(np.sum(wrong, axis=0))
    vectors = {**signed, **single}
    matrix = np.stack(list(vectors.values()), axis=1)
    keys = list(vectors)
    projections = {}
    for i, k in enumerate(names):
        y = np.zeros((32000, len(keys) + 1))
        keep = [u for u in names if u != k]
        v = np.column_stack((matrix, read.unit(np.sum([raw[m] for m in keep], axis=0))))
        for s, x in read.chunks(STORAGE, k):
            y[s] = x @ v
        projections[k] = {t: y[:, j] for j, t in enumerate([*keys, "others"])}
    diag = {k: {m: float(x @ raw[m]) for m in names} for k, x in vectors.items()}
    results = {}
    for mode, features in pred.items():
        out = {}
        for label in [*vectors, "others"]:
            a = np.array(
                [[read.signed(features[o], projections[k][label]) for o in names] for k in names]
            )
            assert np.isfinite(a).all()
            rec = {"new": ext.summarize(a[first:, first:], ext.EXTRA, False)}
            if label in labels:
                rec.update(
                    original=ext.summarize(a[:first, :first], ext.OLD, False),
                    mixed=ext.summarize(a, names, False),
                )
                print(
                    mode,
                    label,
                    {
                        k: (t["row"]["first"], t["column"]["first"], t["sum"]["correct"])
                        for k, t in rec.items()
                    },
                    flush=True,
                )
            out[label] = rec
        results[mode] = out
    second = load_json(PATH / "second.json")
    np.testing.assert_allclose(
        results["tail"]["common6"]["new"]["scores"], second["signed"]["common"]["scores"], atol=1.0e-7
    )
    panels = {}
    for tag in (
        "reverse_mean_overall",
        "mean_positive",
        "mean_negative",
        "overall_positive",
        "overall_negative",
        "mean_unused",
        "overall_unused",
    ):
        h, _ = d.read(STORAGE, tag)
        scores = {}
        for label in [*labels, "five"]:
            if tag.startswith("reverse"):
                coef = projections["mean"][label] - projections["overall"][label]
            else:
                k = tag.split("_")[0]
                coef = projections[k][label] * (-1 if tag.endswith("negative") else 1)
            scores[label] = token_scores(h, coef)
        panels[tag] = dict(
            orientation={k: dec.describe(h, u) for k, u in scores.items()},
            baseline=dec.baseline(h),
            paired=dec.compare(h, scores["average"], scores["five"]),
        )
    # Correct reference for the pair test uses the five non-UF mappings.
    h, _ = d.read(STORAGE, "reverse_mean_overall")
    basis = read.unit(sum(raw[k] for k in ext.OLD if k not in ("mean", "overall")))
    vec = np.zeros(32000)
    for k, sign in (("mean", 1), ("overall", -1)):
        for s, v in read.chunks(STORAGE, k):
            vec[s] += sign * (v @ basis)
    other = token_scores(h, vec)
    case = panels["reverse_mean_overall"]
    case["five"] = dec.describe(h, other)
    case["vs_five"] = dec.compare(
        h, token_scores(h, projections["mean"]["average"] - projections["overall"]["average"]), other
    )
    ref = load_json(PATH / "conflict.json")["panels"]["reverse_mean_overall"]["score"]["tail"][
        "interaction"
    ]
    assert abs(case["five"]["all"]["accuracy"]["value"] - ref["all"]["accuracy"]["value"]) < 1e-10
    return dict(
        calibration=diag,
        results=results,
        panels=panels,
        classes=list(names),
        frozen=sha256_file(PATH / "second.json"),
    )


def zephyr():
    x, records, _ = ze.panels()
    tokenizer = sp.SentencePieceProcessor(model_file=str(model_path("zs") / "tokenizer.model"))
    h = d.join(x, tokenizer)
    a, _ = ze.readout("zs")
    b, _ = ze.readout("zd")
    delta = b - a
    split, models = ze.calc({"change": delta}, h)
    coef = {k: delta @ v for k, v in directions("zs").items()}
    old = load_json(PATH / "zephyr_trace.json")["panels"]
    out = {}
    for k, records_k in records.items():
        h = d.join(records_k, tokenizer)
        y = {r: token_scores(h, w) for r, w in coef.items()}
        y["calibrated"] = token_scores(h, models["change"], split)
        original = old[k]["scores"]["change"]["all"]["accuracy"]["value"]
        assert abs(np.mean(dec.wins(y["calibrated"])) - original) < 1.0e-10
        length = h["length"][:, 0] - h["length"][:, 1]
        y.update(longer=length, shorter=-length)
        y["all_tokens"] = token_scores(h, coef["average"], mode="all")
        if k == "exchange_train_train":
            pairs = [z for z in neg.bank.read()[k] if len(z["new_batches"]) == 3]
            base, n, clip, _ = neg.read(neg.BASE, 0)
            pub, m, t, _ = neg.read(neg.PUBLIC, 0)
            assert np.array_equal(n, m) and np.array_equal(clip, t)
            u, _ = reduce(pairs, {(neg.BASE, 0): base, (neg.PUBLIC, 0): pub}, n, t)
            y["behavior"] = u[neg.PUBLIC, 0][:, 1]
            assert len(y["behavior"]) == 6954 and int((y["behavior"] > 0).sum()) == 5615
        out[k] = dict(
            orientation={name: dec.describe(h, z) for name, z in y.items()},
            paired={
                name: dec.compare(h, y["average"], z) for name, z in y.items() if name != "average"
            },
        )
        print(
            k,
            {j: round(w["all"]["accuracy"]["value"], 4) for j, w in out[k]["orientation"].items()},
            flush=True,
        )
    return dict(panels=out, frozen=sha256_file(PATH / "zephyr_trace.json"))


def run(k):
    cfg = dict(
        plan=rp.PROTO,
        probe=sha256_file(rp.PUBLIC / (k + ".json")),
        program=sha256_file(__file__),
        source=[sha256_file(Path(t.__file__)) for t in (d, dec, ext, ze, neg, read, omitted)],
    )
    out = tulu() if k == "base" else zephyr()
    dest = rp.PUBLIC / (k + "_outcomes.json")
    obj = dict(config=cfg, **out)
    if dest.is_file():
        read.verify(obj, load_json(dest))
    else:
        save_json(dest, obj)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=rp.MODELS)
    run(p.parse_args().model)
