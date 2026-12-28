"""Original-order agreement conditional on two controlled endpoint displays."""

import argparse
import numpy as np
from tiebench import load_json, save_json, sha256_file, model_path
from . import derivation_data as d, derivation_run as run, report_derivations as a

PROTOCOL = "c7c0b3502c311b45d9aebcd5ac1649c5018ff091e41978f68b05ccee1ac3aa63"
STAGES = {"effect": ("Early", "Late"), "log": ("Logged", "Draw")}


def row_data(test, raw, mapping):
    from exp1302b_genselect_audit import extract_last_boxed

    arrays = a.scores(test, raw, mapping)
    text = []
    boxes = []
    correct = []
    bad = []
    for k in d.VIEWS:
        strings = []
        answers = []
        wrong = []
        good = []
        for i, r in enumerate(test):
            z = raw[mapping[k][i]]
            assert z["id"] == mapping[k][i]
            msg = z["raw"].strip() if z["ended"] else ""
            strings.append(msg)
            answers.append((extract_last_boxed(z["raw"]) or "").strip())
            good.append(bool(msg and msg == r["candidates"][r["jud_idx"]].strip()))
            v = d.display(r, k)
            other = v[-1 if k == "first" else 0]
            wrong.append(bool(msg and msg == r["candidates"][other].strip()))
        text.append(strings)
        boxes.append(answers)
        correct.append(good)
        bad.append(wrong)
    arrays.update(
        text=np.array(text, object).T,
        box=np.array(boxes, object).T,
        right=np.array(correct, bool).T,
        wrong=np.array(bad, bool).T,
    )
    return arrays


def measure(x, y, key):
    """All arrays index [fit, problem, view]."""
    u, v = x[key], y[key]
    assert u.shape == v.shape and u.ndim == 3 and u.shape[-1] == 3
    same = u[:, :, 2] == v[:, :, 2]
    identical = (x["text"][:, :, 2] == y["text"][:, :, 2]) & (x["text"][:, :, 2] != "")
    answer = (x["box"][:, :, 2] == y["box"][:, :, 2]) & (x["box"][:, :, 2] != "")
    assert np.all(~identical | same)
    first, last = u[:, :, 0] != v[:, :, 0], u[:, :, 1] != v[:, :, 1]
    event, reverse = a.events(u, v)
    assert np.all(~(event | reverse) | (first & last))
    right = x["right"][:, :, 0] & y["right"][:, :, 1]
    wrong = x["wrong"][:, :, 1] & y["wrong"][:, :, 0]
    fields = dict(
        n=np.ones_like(same),
        first=first,
        last=last,
        either=first | last,
        both=first & last,
        event=event,
        reverse=reverse,
        wrong_copies=event & wrong,
        all_copies=event & wrong & right,
    )
    for i in [0, 1]:
        for j in [0, 1]:
            fields["original_" + str(i) + str(j)] = (u[:, :, 2] == i) & (
                v[:, :, 2] == j
            )
    masks = dict(all=fields["n"], equal_grade=same, same_box=answer, verbatim=identical)
    return masks, fields


def count(mask, fields):
    table = {}
    for label, v in fields.items():
        z = mask & v
        table[label] = dict(
            n=int(z.sum()), by_seed=z.sum(1).tolist(), distinct=int(z.any(0).sum())
        )
    return table


def report(reader, n, stage, check):
    from transformers import AutoTokenizer

    assert sha256_file(d.ROOT / "prereg/v4_math_orders.md") == PROTOCOL
    src = d.OUT / f"{reader}_{stage}_{n}s.json"
    base = load_json(src)
    assert (
        base["report_sha"] == sha256_file(a.__file__) and base["protocol"] == d.PROTOCOL
    )
    arms = STAGES[stage]
    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    cfg, rec, _, _ = a.certified(reader, arms[0], d.SEEDS[0])
    test, enc, displays, mapping = run.resolve(cfg, tok)
    del enc
    masks = {}
    k = np.asarray([q["k"] for q in test])
    p = np.asarray([q["jud_idx"] for q in test])
    assert np.array_equal(np.array(displays["original"]) == displays["first"], p == 0)
    assert np.array_equal(
        np.array(displays["original"]) == displays["last"], p == k - 1
    )
    masks.update(all=k > 0, first=p == 0, last=p == k - 1, inside=(p > 0) & (p < k - 1))
    for j in np.unique(k):
        masks[f"length{j}"] = k == j
    combined = []
    for name in arms:
        history = []
        for seed in d.SEEDS[:n]:
            _, record, raw, _ = a.certified(reader, name, seed)
            assert base["sources"][f"{name}_{seed}"] == sha256_file(
                run.receipt(reader, name, seed)
            )
            assert record["mapping"] == mapping
            history.append(row_data(test, raw, displays))
        combined.append(
            {
                field: np.stack([z[field] for z in history], axis=0)
                for field in history[0]
            }
        )
    output = {}
    for name, fkey, keep in [
        ("all", "pass", k > 0),
        ("rational", "strict", np.array([d.strict_eval(q) for q in test])),
    ]:
        stats = base["results"][name]
        assert sum(keep) == stats["n"]
        groups, fields = measure(*combined, fkey)
        assert not (fields["event"] & groups["equal_grade"] & ~masks["inside"]).any()
        table = {
            key: {g: count(keep & rows & mask, fields) for g, mask in groups.items()}
            for key, rows in masks.items()
        }
        total = table["all"]["all"]
        primary = stats["contrasts"]["_".join(arms)]
        assert total["event"]["n"] == primary["switch"]["count"]
        assert total["reverse"]["n"] == primary["reverse"]["count"]
        scale = n * stats["n"]
        point = 100 * (total["original_10"]["n"] - total["original_01"]["n"]) / scale
        assert abs(point - primary["original"]["estimate"]) < 1e-7
        output[name] = dict(n=stats["n"], original=primary["original"], table=table)
        print(
            reader,
            stage,
            name,
            [(g, m["n"]["n"], m["event"]["n"]) for g, m in table["all"].items()],
        )
    doc = dict(
        protocol=PROTOCOL,
        source=sha256_file(__file__),
        input_card=sha256_file(src),
        reader=reader,
        stage=stage,
        seeds=list(d.SEEDS[:n]),
        results=output,
    )
    target = d.OUT / "orders" / src.name
    if not check:
        save_json(target, doc)
    assert load_json(target) == doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", choices=d.READERS)
    parser.add_argument("n", type=int, choices=(1, 3))
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--check", action="store_true")
    report(**vars(parser.parse_args()))
