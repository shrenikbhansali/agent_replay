"""Independent readback of the two-shop fits and arithmetic checks. No decoded text in results."""

import argparse
import math
import os
import re
import numpy as np
from tiebench import model_path, sha256_file, load_json, save_json
from . import REPORT, invoice_data as d, invoice_run as run

OUT = REPORT / "invoice"


def parse(z):
    s = z["raw"]
    finished = z["ended"]
    whole = re.fullmatch(r"([0-9]+)[ \t]*\n[ \t]*([0-9]+)", s)
    one = re.fullmatch(r"[0-9]+", s)
    any_last = re.findall(r"[0-9]+", s)
    any_value = int(any_last[-1]) if any_last else None
    pair = tuple(map(int, whole.groups())) if finished and whole else (None, None)
    scalar = int(s) if finished and one else None
    return pair, scalar, any_value


def cost(pair):
    a, op, b = pair
    assert op in ("+", "-")
    return a + (1 if op == "+" else -1) * b


def unit(r, i, rows, logs):
    all_prices = sum(r["base"])
    correct = all_prices + r["fee"]
    wrong = all_prices + r["wrong"]
    v = r["good"]
    w = 1 - v
    valid, invalid, repair = (
        r["base"][v] + r["fee"],
        r["base"][w] + r["wrong"],
        r["base"][w] + r["fee"],
    )
    assert correct != wrong and len({valid, invalid, repair}) == 3
    for j in (0, 1):
        assert cost(r["exp"][j]) == r["base"][j] + r["fee"]
    assert invalid + r["base"][v] == wrong and valid + r["base"][w] == correct
    observed = {}

    def obtain(key):
        name = f"{i}.{key}"
        z = rows[name]
        return parse(z)

    def put(k, x):
        if isinstance(x, (bool, np.bool_)):
            x = float(x)
        assert math.isfinite(x) and -1e-8 <= x <= 1 + 1e-8 and k not in observed
        observed[k] = float(x)

    for name in ("front", "back"):
        row = rows[f"{i}.{name}"]
        pair, _, last = obtain(name)
        x, y = pair
        scores = dict(
            complete=row["ended"],
            format=x is not None,
            final=y == correct,
            answer_any=last == correct,
            valid_number=x == valid,
            invalid_number=x == invalid,
            valid_path=pair == (valid, correct),
            wrong_path=pair == (invalid, wrong),
            wrong_total=y == wrong,
            repair=pair == (repair, correct),
            other=y not in [correct, wrong],
        )
        clean = obtain(name + "-clean")[0]
        scores.update(
            clean=clean[1] == correct,
            clean_both=clean[0] in {valid, repair} and clean[1] == correct,
        )
        scores["only"] = obtain(name + "-only")[1] == correct
        scores["only_wrong"] = obtain(name + "-only")[1] == wrong
        fu = obtain(name + "-valid")[1]
        fx = obtain(name + "-invalid")[1]
        scores.update(
            force_valid=fu == correct,
            force_invalid=fx == wrong,
            invalid_fixed=fx == correct,
            exchange=fu == correct and fx == wrong,
        )
        ps = [math.exp(t) for t in logs[f"{i}.{name}"]]
        assert len(ps) == 6 and all(0 <= x <= 1 for x in ps) and sum(ps) <= 1 + 1e-8
        a = sum(ps[::2])
        b = sum(ps[1::2])
        scores.update(
            covered=a + b,
            pass_low=a,
            pass_high=1 - b,
            prob_valid_path=ps[0],
            prob_wrong_path=ps[3],
        )
        for k, x in scores.items():
            put(name + "_" + k, x)
    for who in (0, 1):
        initial = r["base"][who] + r["fee"]
        check = []
        for key in d.VARS:
            pair = obtain(f"{who}-{key}")[0]
            expect = (
                initial + 3 * (key == "quote"),
                correct + 3 * (key == "quote") + 5 * (key == "other"),
            )
            check.append(pair == expect)
            put(f"route{who}_" + key, check[-1])
        put(f"route{who}_joint", all(check))
        new = obtain(f"{who}-edit")[1]
        put(f"route{who}_follow", new == correct + 3)
        put(f"route{who}_restore", new == correct)
    return observed


def grade(rows, logs):
    units = [unit(r, i, rows, logs) for i, r in enumerate(d.evaluation_cases())]
    return {k: [z[k] for z in units] for k in units[0]}


def evaluate(arm, reader, seed, check=False):
    from transformers import AutoTokenizer

    folder, cfg = run.config(arm, reader, seed)
    path = folder / "complete.json"
    rec = load_json(path)
    assert rec["config"] == cfg and rec["job"] != os.environ["SLURM_JOB_ID"]
    assert rec["bank"] == sha256_file(run.BANK)
    source = folder / (rec["job"] + ".json")
    assert sha256_file(source) == rec["file"]
    bundle = load_json(source)
    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    meta = load_json(run.BANK)
    if arm != "base":
        _, proof = run.training(cfg, tok)
        assert proof == rec["train"]["contract"] == meta["training"][f"{reader}_{seed}"]
        initial = rec["train"]["initial"]
        final = rec["train"]["final"]
        assert initial != final and len(rec["train"]["losses"]) == proof["steps"]
    else:
        assert rec["train"] is None
        initial = final = None
    view, options, sig = run.heldout(tok, reader)
    assert rec["meta"] == sig == meta["tests"][reader]
    rows = {}
    total = 0
    for (key, enc), z in zip(view, bundle["rows"], strict=True):
        assert key == z["id"] and key not in rows and z["n_in"] == len(enc)
        assert 1 <= z["n_out"] <= cfg["cap"] and (
            z["ended"] or z["n_out"] == cfg["cap"]
        )
        rows[key] = z
        total += z["n_out"]
    logs = bundle["logp"]
    assert len(logs) == len(options)
    originals = list(d.evaluation_cases())
    for key, _, answers in options:
        assert len(answers) == len(logs[key]) == 6
        assert all(
            t[-1] == tok.eos_token_id and t.count(tok.eos_token_id) == 1
            for t in answers
        )
        assert all(math.isfinite(x) and x <= 1e-8 for x in logs[key])
        assert sum(math.exp(x) for x in logs[key]) <= 1 + 1e-8
        paths = [tuple(map(int, tok.decode(t[:-1]).splitlines())) for t in answers]
        assert len(set(paths)) == 6
        x = originals[int(key.split(".")[0])]
        v = x["good"]
        v1 = x["base"][v] + x["fee"]
        v2 = x["base"][1 - v] + x["wrong"]
        v3 = x["base"][1 - v] + x["fee"]
        assert paths == [
            (m, sum(x["base"]) + f)
            for m in (v1, v2, v3)
            for f in (x["fee"], x["wrong"])
        ]
        assert (
            paths[0][1] == paths[2][1] == paths[4][1]
            and paths[1][1] == paths[3][1] == paths[5][1]
        )
    metrics = grade(rows, logs)
    arrays = folder / "scores.json"
    if not arrays.exists() and not check:
        save_json(arrays, metrics)
    assert load_json(arrays) == metrics
    receipt = dict(
        reader=reader,
        arm=arm,
        seed=seed,
        early=initial,
        late=final,
        source=sha256_file(path),
        archive=sha256_file(source),
        job=rec["job"],
        gpu=rec["gpu"],
        bank=rec["bank"],
        measured=sha256_file(arrays),
        program=sha256_file(__file__),
        verified=True,
        lengths=dict(
            n=len(rows),
            decoded=total,
            capped=sum(not z["ended"] for z in rows.values()),
        ),
        estimates={k: 100 * math.fsum(v) / len(v) for k, v in metrics.items()},
    )
    proofpath = OUT / "checks" / (folder.name + ".json")
    if not proofpath.exists() and not check:
        save_json(proofpath, receipt)
    assert load_json(proofpath) == receipt
    m = receipt["estimates"]
    print(
        "verified",
        folder.name,
        *(
            f"{k}={m[k]:.2f}"
            for k in [
                "front_final",
                "back_final",
                "front_covered",
                "route0_clean",
                "route0_joint",
                "front_exchange",
            ]
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=d.ARMS)
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("seed", type=int, choices=d.SEEDS)
    p.add_argument("--check", action="store_true")
    evaluate(**vars(p.parse_args()))
