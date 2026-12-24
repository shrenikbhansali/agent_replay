"""Keep every record of a tie archive. Assign it to the first or second pass."""
import importlib.util
from pathlib import Path
import os
import sqlite3
import sys

import extra1223 as base
from extra1223 import l, t, e, v, ROOT, sha, hx, load, adapter_digest

PLAN = ROOT/"notes/1228_pre.md"
OUT = ROOT/"results/program/1228"
SCHEDULES = ("blockF", "blockL", "mixF", "mixL", "local", "tailF", "tailL")
STEPS = 1482
EXTRA = 280
RATE = 1e-4


def parse(args):
    model, k, arm = args
    assert model in v.MODELS and k in ("1", "2", "3") and arm in SCHEDULES
    return model, 119300+int(k), arm


def pins(model):
    assert model in v.MODELS
    return {**base.pins(model), **{e.localpath(p): sha(p) for p in (Path(__file__), PLAN)}}


def pair(tk, seed):
    resources = t.c.resources()
    order = sorted(resources[-1]["rows"], key=lambda q: hx([1219, seed, q["key"]]))
    (a, left), (b, right) = [t.training(tk, resources, seed, rule) for rule in ("first", "last")]
    assert left["fixed"] == right["fixed"]
    assert left["tie_choices"] == right["tie_choices"][::-1] == [2812, 0]
    assert len(a) == len(b) == 741 and len(order) == STEPS
    groups = []
    tied = 0
    filler = False
    for j, row in enumerate(order):
        i = (j % 2)*4
        f, g = (u[j//2][i:i+4] for u in (a, b))
        for first, last in zip(f, g, strict=True):
            assert first[0] == last[0] and first[1] == last[1] and first[3] == last[3] == 1
            assert (first[2] != last[2]) == (row["kind"] == "tie")
        keep = sum(row["correct"]) == 1
        if not filler and row["kind"] == "equal":
            keep = filler = True
        groups.append((f, g, tied if row["kind"] == "tie" else None, keep))
        tied += int(row["kind"] == "tie")
    assert tied == 703 and filler and sum(val[-1] for val in groups) == 560
    return groups, dict(shared=left["fixed"], first=left["history"], last=right["history"],
                        suffix=hx([row["key"] for row, group in zip(order, groups, strict=True) if group[-1]]))


def choose(arm, idx, slot):
    """0 uses First on the second pass. Reverse this decision on pass one."""
    if idx is None:
        return 0
    if arm == "local":
        return slot % 2
    return int(arm.endswith("L")) ^ (idx % 2 if arm.startswith("mix") else 0)


def schedule(basis, arm):
    assert arm in SCHEDULES
    groups, info = basis
    seq = [[], []]
    tail = []
    choices = []
    # Validate each position against the same two tokenized source records, without pooling across questions.
    for f, g, rank, keep in groups:
        column = [choose(arm, rank, j) for j in range(4)]
        if rank is not None:
            choices.extend(column)
        for phase in (0, 1):
            quad = [(f, g)[slot ^ (1-phase)][i] for i, slot in enumerate(column)]
            assert [z[0] for z in quad] == [z[0] for z in f]
            assert sorted(z[2] for z in quad) == sorted(z[2] for z in f)
            seq[phase].extend(quad)
        for j, (left, right) in enumerate(zip(f, g, strict=True)):
            s, u = (v0[-4+j] for v0 in seq)
            assert (s is left and u is right) or (s is right and u is left)
        if keep:
            assert f == g and rank is None
            tail.extend(f)
    assert len(choices) == 2812
    count = [choices.count(0), choices.count(1)]
    if arm.startswith(("block", "tail")):
        assert count == ([2812, 0] if arm.endswith("F") else [0, 2812])
    elif arm.startswith("mix"):
        assert count == ([1408, 1404] if arm.endswith("F") else [1404, 1408])
    else:
        assert count == [1406, 1406]
    history = seq[0]+seq[1]
    if arm.startswith("tail"):
        history += tail
    blocks = [history[i:i+8] for i in range(0, len(history), 8)]
    assert len(blocks) == STEPS+EXTRA*int(arm.startswith("tail"))
    stats = l.summarize(blocks)
    assert stats["steps"] == len(blocks) and stats["n"] == stats["nonzero"] == len(history)
    return blocks, dict(basis=info, counts=count, policy=hx(choices), stats=stats,
                        prefix=hx(blocks[:STEPS]), suffix=hx(blocks[STEPS:]))


def training(tk, seed, arm):
    return schedule(pair(tk, seed), arm)


class Learning:
    """Keep the ordinary optimizer and packing. Set and verify each learning rate."""
    def __getattr__(self, name):
        return getattr(l, name)

    def train(self, r, rows):
        core = l.ap.core
        prior = core.adjust
        sizes, checkpoints = [], []
        assert len(rows) in (STEPS, STEPS+EXTRA)

        def constant(j, n, lr):
            assert j == len(sizes) and n == len(rows) and lr == RATE
            if j == STEPS:
                checkpoints.append(adapter_digest(r))
            sizes.append(lr)
            return lr

        try:
            core.adjust = constant
            bill = l.train(r, rows, lr=RATE)
        finally:
            core.adjust = prior
        if len(rows) == STEPS:
            checkpoints.append(adapter_digest(r))
        assert len(checkpoints) == 1
        return dict(bill, prefix=checkpoints[0], sizes=sizes)

    def checkbill(self, bill, rows):
        l.checkbill(bill, rows)
        assert bill["sizes"] == [RATE]*len(rows)
        assert len(bill["prefix"]) == 64


def engine():
    spec = importlib.util.spec_from_file_location("time_1228", Path(base.__file__))
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    w.OUT, w.parse, w.pins, w.training = OUT, parse, pins, training
    w.l = Learning()
    w.POSITION = SCHEDULES
    return w


def test(model):
    w = engine()
    with w.setup(model):
        tk = w.l.c.get_tokenizer(model)
        source = pair(tk, 119301)
        by_role, checks = {}, {}
        for role in SCHEDULES:
            batches, data = schedule(source, role)
            by_role[role] = data
            assert checks.setdefault("basis", data["basis"]) == data["basis"]
            assert checks.setdefault((role.startswith("tail"), "stats"), data["stats"]) == data["stats"]
            assert checks.setdefault((role.startswith("tail"), "suffix"), data["suffix"]) == data["suffix"]
            for task in w.t.DOMAINS:
                assert w.views(task, role) == ("oq", "qo")
            print(model, role, data["stats"], data["counts"], data["prefix"], flush=True)
        assert len({z["prefix"] for z in by_role.values()}) == 5
        for a in "FL":
            assert by_role["block"+a]["prefix"] == by_role["tail"+a]["prefix"]
        for env in t.DOMAINS:
            ids, data = w.preparation(env, tk, "blockF")
            assert len(ids) == {"spider": 305, "bird": 457, "gsm": 87, "svamp": 42}[env]
            assert tuple(data) == w.PLAIN
        print("Verified all pooled and within-step constraints, shared prefixes and evaluations.", hx(pins(model)))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test(sys.argv[2])
    elif sys.argv[1] == "run":
        engine().run(sys.argv[2:], os.environ["SLURM_JOB_ID"], False)
    elif sys.argv[1] == "check":
        engine().run(sys.argv[3:], sys.argv[2], True)
    else:
        raise ValueError(sys.argv[1])
