"""Paired ordinary and hybrid task accuracy with native decoding and cap checks."""

import argparse
from collections import defaultdict
from functools import lru_cache

import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import stopping as s, stopping_data as data, stopping_metrics as metrics
from . import report_free as boot, orientation_bank as training


@lru_cache(maxsize=1)
def judge():
    return data.ife.scorer()[0]


def decode_function(reader, tok):
    if reader == "tulu":
        return lambda ids: tok.decode(ids).strip()
    return lambda ids: tok.decode(
        ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    ).strip()


def outputs(task, rows, paths, cut, decode, cache):
    """Cache decoded prefixes within the same writer only. Never serialize them."""
    cols = defaultdict(list)
    text = []
    guess = []
    assert len(paths) == len(cut) == len(rows)
    for i, (z, n) in enumerate(zip(rows, cut, strict=True)):
        key = (i, int(n))
        if key not in cache:
            value = decode(paths[i, :n].tolist())
            result = (
                metrics.grade_ifeval(value, z, judge())
                if task == "ifeval"
                else metrics.grade_gsm(value, z["number"])
            )
            cache[key] = (value, *result)
        value, answer, stats = cache[key]
        text.append(value)
        guess.append(answer)
        for k, v in stats.items():
            cols[k].append(v)
        cols["empty"].append(100.0 * (not value))
        cols["words"].append(float(len(value.split())))
    values = {k: np.asarray(v, dtype=float) for k, v in cols.items()}
    values["length"] = cut.astype(float)
    values["cap"] = 100.0 * (cut == data.LIMITS[task])
    return values, text, guess


def summary(rows, values):
    use = metrics.retained(rows)
    return dict(
        full=metrics.totals(values, rows, np.ones(len(rows), dtype=bool)),
        eligible=metrics.totals(values, rows, use),
    )


def agreement(a, b, rows, task):
    a_text, a_answer = a
    b_text, b_answer = b
    keep = metrics.retained(rows)
    same = 100.0 * np.asarray([l == r for l, r in zip(a_text, b_text, strict=True)])
    joint = np.asarray(
        [l is not None and r is not None for l, r in zip(a_answer, b_answer, strict=True)]
    )
    correct = joint & np.asarray([l == r for l, r in zip(a_answer, b_answer, strict=True)])
    metric = "number" if task == "gsm" else "instruction_checks"
    report = dict(
        eligible=int(keep.sum()),
        equal_text=float(same[keep].mean()),
        unit=metric,
        answers_available=int((joint & keep).sum()),
        same_output=int((correct & keep).sum()),
        same_output_all=100.0 * float(correct[keep].mean()),
    )
    return report, dict(equal_text=(same, keep), equal_output=(100.0 * correct, keep))


def descriptors(mode):
    if mode == "public":
        return dict(base="base", help="help", mean="mean")
    if mode == "base":
        return dict(base="base")
    return dict(m="min", h="higher")


def one(task, reader, tok, mode, panels):
    rows = data.records()[0][task]
    use = metrics.retained(rows)
    decode = decode_function(reader, tok)
    full = {}
    views = {}
    checks = {}
    trimmed = {}
    summaries = {}
    for short, writer in descriptors(mode).items():
        path, cut = panels[writer][task]
        variants = {short + "n": cut["natural"]}
        if mode not in ("public", "base"):
            variants.update(
                {
                    short + "h": cut["higher"],
                    short + "m": cut["min"],
                    short + "v": np.minimum(cut["min"], cut["higher"]),
                }
            )
        else:
            variants[short + "t"] = cut[writer]
        agg = (cut[writer] - cut["natural"])[use]
        checks[writer] = dict(
            identical=float((agg == 0).mean()),
            mean_abs=float(abs(agg).mean()),
            shorter=int((agg < 0).sum()),
            longer=int((agg > 0).sum()),
            max_abs=int(abs(agg).max()),
        )
        cache = {}
        for key, positions in variants.items():
            values, text, guess = outputs(task, rows, path, positions, decode, cache)
            full[key] = values
            views[key] = (text, guess)
            summaries[key] = summary(rows, values)
            # Shared caps are secondary. "cap" means that the imposed limit binds.
            trimmed[key] = {}
            for cap in (128, 256, 512):
                vals, _, _ = outputs(task, rows, path, np.minimum(positions, cap), decode, cache)
                vals["cap"] = 100.0 * (positions >= cap)
                trimmed[key][str(cap)] = metrics.totals(vals, rows, use)
    contrasts = {}
    rates = {}
    if mode == "public":
        for key, other in (("helpn", "basen"), ("helpn", "meann"), ("meann", "basen")):
            tag = key[:-1] + "_minus_" + other[:-1]
            rates[tag], c = agreement(views[key], views[other], rows, task)
            contrasts[tag] = {**metrics.difference(full[key], full[other], rows), **c}
        for key in descriptors(mode):
            contrasts[key + "_rates"] = {k: (full[key + "n"][k], use) for k in ("acc", "length")}
    elif mode == "base":
        contrasts["base_rates"] = {k: (full["basen"][k], use) for k in ("acc", "length")}
    else:
        rates["natural"], same = agreement(views["hn"], views["mn"], rows, task)
        contrasts["higher_minus_min"] = dict(metrics.model_contrasts(full, rows), **same)
        for a, b in (("mm", "mh"), ("hm", "hh"), ("hn", "hh"), ("mn", "mm")):
            rates[a + "_" + b] = agreement(views[a], views[b], rows, task)[0]
    return dict(panels=summaries, shorter_caps=trimmed, agreement=rates, teacher=checks), contrasts


def evaluate(reader, mode, n, check=False):
    assert (reader == "tulu") == (mode == "public")
    solo = mode in ("public", "base")
    assert n == 1 if solo else n in (1, 2, 3)
    seeds = [0] if solo else list(training.SEEDS[:n])
    tok, _, _ = data.inputs(reader)
    summary = defaultdict(list)
    vectors = defaultdict(lambda: defaultdict(list))
    audit = {}
    for seed in seeds:
        scores = {}
        for writer in descriptors(mode).values():
            args = (reader, mode, writer, seed)
            scores[writer], proof = s.read(*args, check)
            receipt = load_json(s.location(*args) / "complete.json")
            valid = all(v["n"] == v["exact"] for v in receipt["direct"].values())
            if not valid:
                raise ValueError(
                    ("Direct greedy comparison failed on first batch", writer, seed, receipt["direct"])
                )
            audit[f"{writer}_{seed}"] = proof
        for task in data.TASKS:
            m, c = one(task, reader, tok, mode, scores)
            summary[task].append(m)
            for k, v in c.items():
                vectors[task][k].append(v)
            print(
                task,
                reader,
                mode,
                seed,
                {k: round(z["eligible"]["acc"], 2) for k, z in m["panels"].items()},
                flush=True,
            )
    report = {}
    for task in data.TASKS:
        intervals = {k: boot.bootstrap(v, seed=not solo) for k, v in vectors[task].items()}
        record = dict(fits=summary[task], inference=intervals)
        if not solo:
            numerical = metrics.numerical(summary[task])
            record["diagonal"] = numerical
            record["decision"] = metrics.evidence(intervals["higher_minus_min"], numerical["valid"])
            print(task, numerical, record["decision"])
        report[task] = record
    out = dict(
        protocol=data.PROTO,
        bank=sha256_file(data.LOCK),
        analysis=sha256_file(__file__),
        resampling=sha256_file(boot.__file__),
        metrics=sha256_file(metrics.__file__),
        reader=reader,
        mode=mode,
        seeds=seeds,
        proof=audit,
        tasks=report,
    )
    store = data.PUBLIC / reader / f"{mode}_{n}.json"
    if store.exists():
        assert out == load_json(store)
    else:
        save_json(store, out)
    print("Verified", store.name, hx(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=data.SUBJECTS)
    p.add_argument("mode", choices=s.MODES)
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    evaluate(a.reader, a.mode, a.n, a.check)
