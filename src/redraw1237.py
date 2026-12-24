"""One logged winner per question. Only the displayed order changes between fits."""
from collections import Counter
import importlib.util
import os
from pathlib import Path
import sys

import fit1220 as g
import ties1219 as t
from ties1219 import ROOT, MODELS, hx, sha, a, l, e

PLAN = ROOT/"notes/1237_pre.md"
OUT = ROOT/"results/program/1237"
HISTORIES = dict(sql=t, math=g)
SIZE = dict(sql=1480, math=720)
POLICIES = ("logged", "mirror", "redraw")


def coin(label, family, seed, k):
    return int(hx([1237, label, family, seed, k])[-1], 16) % 2


def stop(order, checks):
    """Consult a second result only if the first one fails."""
    if checks[order]:
        return order, 1
    if checks[1-order]:
        return 1-order, 2
    raise ValueError("Ineligible record")


def parse(args):
    model, k, family, policy = args
    assert family in HISTORIES and policy in POLICIES and model in MODELS and k in ("1", "2", "3")
    return model, 119300+int(k), family, policy


def draw(family, seed, data):
    source = data[-1]
    field = "key" if family == "sql" else "i"
    rows = sorted(source["rows"], key=lambda x: hx([1237, "enroll", x[field]]))[:SIZE[family]]
    assert len({x[field] for x in rows}) == len(rows) == SIZE[family]
    rows.sort(key=lambda x: hx([1237, "fit", family, seed, x[field]]))
    answers = []
    for item in rows:
        k = item[field]
        before = coin("entry", family, seed, k)
        shuffle = coin("display", family, seed, k)
        index, checks = stop(before, item["correct"])
        assert item["correct"][index] and index == t.winner(item, "first", before, 0)
        assert checks == 1+int(not item["correct"][before])
        kind = item["kind"]
        assert (kind in ("tie", "equal")) == all(item["correct"])
        answers.append((k, kind, before, shuffle, index, checks))
    return answers


def counts(args, policy):
    k, kind, order, shuffle, index, checks = args
    display = dict(logged=order, mirror=1-order, redraw=shuffle)[policy]
    visible = kind != "equal"
    return display, dict(n=1, visible=int(visible), checks=checks, tie=int(kind == "tie"),
        equal=int(kind == "equal"), accept_o=int(index == 0), accept_q=int(index == 1),
        o_enters=int(order == 0), o_displayed_first=int(display == 0), unaltered=int(order == display),
        target_first=int(visible and display == index), target_last=int(visible and display != index),
        tied_target_first=int(kind == "tie" and display == index))


def training(tk, data, seed, policy, family):
    records = draw(family, seed, data)
    total, fields = Counter(), []
    for record in records:
        k, kind, _, _, index, _ = record
        pos, fields_count = counts(record, policy)
        total.update(fields_count)
        drafts = [data[-2][m][k] for m in MODELS]
        assert all(x and x != t.c.MISSING for x in drafts)
        assert (drafts[0] == drafts[1]) == (kind == "equal")
        x, y = drafts[pos], drafts[1-pos]
        if family == "sql":
            msgs = t.sql(data[0], data[1][k], x, y)
        else:
            task = data[0][k]
            assert all(g.m.score_number(v) is not None for v in drafts)
            assert g.m.score_number(drafts[index]) == task["gold"]
            msgs = t.math(task["question"], x, y)
        assert msgs[-1]["content"].count(t.FIELD) == 2
        fields.append((str(k), msgs, drafts[index], 1.0))
    assert total["target_first"]+total["target_last"] == total["visible"] == total["n"]-total["equal"]
    if policy in ("mirror", "logged"):
        assert total["tied_target_first"] == (total["tie"] if policy == "logged" else 0)
    batches = l.tokenize(tk, [fields[i:i+8] for i in range(0, len(fields), 8)])
    stats = l.summarize(batches)
    assert stats["n"] == stats["mass"] == stats["nonzero"] == 8*stats["steps"] == SIZE[family]
    flat = [row for step in batches for row in step]
    for (k, _, answer, mass), (k2, prompt, target, w) in zip(fields, flat, strict=True):
        assert k == k2 and mass == w == 1 and target[-1] == tk.eos_token_id
        assert l.c.decoded(tk, target[:-1]) == answer
    targets = [(k, y, w) for k, _, y, w in flat]
    lengths = [len(row[1]) for row in flat]
    fixed = dict(family=family, n=len(records), records=hx(records), targets=hx(targets),
                 steps=len(batches), target_tokens=stats["out"])
    return batches, dict(fixed=fixed, history=hx(batches), stats=stats, counts=dict(total),
                         lengths=lengths, prompts=hx([(k, x) for k, x, _, _ in flat]))


def engine(family):
    parent = HISTORIES[family]
    spec = importlib.util.spec_from_file_location("single_pass_"+family, Path(parent.__file__))
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    def args(seq):
        m, seed, corpus, method = parse(seq)
        assert family == corpus
        return m, seed, method
    def pins():
        return {**parent.pins(), **{e.localpath(x): sha(x) for x in (PLAN, Path(__file__))}}
    w.parse, w.pins = args, pins
    w.training = lambda tk, data, seed, role: training(tk, data, seed, role, family)
    w.OUT = OUT
    return w


def test(model):
    class StopCheck:
        def __getitem__(self, index):
            assert index == 1
            return True
    assert stop(1, StopCheck()) == (1, 1)
    e.cpu()
    a.setup(model)
    tk = l.c.get_tokenizer(model)
    for family in HISTORIES:
        runner = engine(family)
        data = runner.c.resources()
        for i in (1, 2, 3):
            fixed, first, lengths = None, None, []
            for policy in POLICIES:
                m, seed, p = runner.parse([model, str(i), family, policy])
                xs, ds = runner.training(tk, data, seed, p)
                if not fixed:
                    fixed, first = ds["fixed"], ds["counts"]
                assert fixed == ds["fixed"]
                for key in ("n", "visible", "checks", "tie", "equal", "accept_o", "accept_q", "o_enters"):
                    assert first[key] == ds["counts"][key]
                if policy == "mirror":
                    assert first["target_first"] == ds["counts"]["target_last"]
                lengths.append(ds["lengths"])
                print(family, i, p, "win1", ds["counts"]["target_first"], "of", ds["counts"]["visible"],
                      "tie", first["tie"], "tests", first["checks"], "tokens", ds["stats"]["inp"],
                      "log", fixed["records"][:12], "answers", fixed["targets"][:12], flush=True)
                del xs
            print("length changes", family, i, sum(len(set(v)) > 1 for v in zip(*lengths, strict=True)), flush=True)
        print("checked", family, model, hx(runner.pins()), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test(sys.argv[2])
    elif sys.argv[1] == "run":
        engine(sys.argv[4]).run(sys.argv[2:], os.environ["SLURM_JOB_ID"], False)
    elif sys.argv[1] == "check":
        engine(sys.argv[5]).run(sys.argv[3:], sys.argv[2], True)
    else:
        raise ValueError(sys.argv[1])
