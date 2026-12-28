"""Hold the original input tokens and batch membership fixed. Recompute the output projection in FP32."""

import argparse
from contextlib import contextmanager, ExitStack, nullcontext
from unittest.mock import patch

import numpy as np
from tiebench import sha256_file, load_json
from . import (
    ROOT,
    NEW,
    RUN,
    REPORT,
    order_bench as b,
    order_score as worker,
    order_inputs as entry,
    order_panels as panel,
    answer_identity,
)

PLAN = "bdbfb2516589522c291e1ae5eb9f9607b3a7f7b9fb9e956218cf75dad1abe164"
STUDY = "answer_precision"
PARTS = ("core", "common")


def high_projection(model):
    import torch
    from torch.nn import functional as fn

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    head = model.get_output_embeddings()
    assert isinstance(head, torch.nn.Linear)
    assert head.weight.dtype == torch.bfloat16 and not head.training
    projection = head.weight.detach().to(dtype=torch.float32)
    bias = None if head.bias is None else head.bias.detach().float()
    record = {"hits": 0}

    def high(x):
        assert x.shape[-1] == projection.shape[1] and x.dtype in (
            torch.bfloat16,
            torch.float32,
        )
        assert not torch.is_grad_enabled() and not torch.backends.cuda.matmul.allow_tf32
        assert not torch.is_autocast_enabled()
        y = fn.linear(x.float(), projection, bias)
        assert y.dtype == torch.float32
        if not record["hits"]:
            # Compare a small submatrix against individual double precision dot products.
            v = x.reshape(-1, x.shape[-1])[0].double()
            dst = y.reshape(-1, y.shape[-1])[0, :64].double()
            ref = projection[:64].double().mv(v)
            if bias is not None:
                ref += bias[:64].double()
            assert torch.allclose(dst, ref, atol=0.00015, rtol=0.00003)
            print(
                "Checked projection",
                float((ref - dst).abs().max()),
                x.dtype,
                flush=True,
            )
        record["hits"] += 1
        return y

    head.forward = high
    return record


@contextmanager
def protocol():
    assert sha256_file(ROOT / "prereg/v4_precision.md") == PLAN
    assert (b.BASE, b.RESULTS, b.HIDDEN) == (
        REPORT / "answer_order",
        RUN / "answer_order",
        NEW / "answer_order",
    )
    normal, loader = worker.prepare, worker.load_local
    state = {}
    src = b.HIDDEN
    public = b.BASE

    def setup(who, part):
        raw, plan, groups, sample = normal(who, part)
        prev = load_json(public / "checks" / (entry.identifier(who, part) + ".json"))
        assert plan == prev["measurement"]["config"]
        plan = dict(plan, protocol=PLAN, head="fp32", projection=sha256_file(__file__))
        return raw, plan, groups, sample

    def load(who, folder):
        model, tok = loader(who, folder)
        state["head"] = high_projection(model)
        return model, tok

    with ExitStack() as patcher:
        for base, k, v in (
            (
                entry,
                "destination",
                lambda w, p: public / "inputs" / (entry.identifier(w, p) + ".json"),
            ),
            (entry, "backing", lambda w, p: src / (entry.identifier(w, p) + ".npz")),
            (b, "BASE", REPORT / STUDY),
            (b, "RESULTS", RUN / STUDY),
            (b, "HIDDEN", NEW / STUDY),
            (panel, "DEST", REPORT / STUDY / "panels"),
            (panel, "FILES", NEW / STUDY / "panels"),
            (worker, "prepare", setup),
            (worker, "load_local", load),
        ):
            patcher.enter_context(patch.object(base, k, v))
        yield state


def compare(who, part, check):
    original, raw, _, _ = worker.checked(who, part, True)
    meta = worker.public(who, part)
    items = b.select(part)
    y, _ = b.indices(items)
    count = np.bincount(y[:, 0])
    old = worker.parse(raw, y, original["letters"])
    with protocol():
        plan, now, _, _ = worker.checked(who, part, True)
        assert (
            len(now) == len(raw) == count.sum()
            and original["schedule"] == plan["schedule"]
        )
        high = worker.parse(now, y, plan["letters"])
        newer = worker.public(who, part)
        assert load_json(newer)["source"] == sha256_file(worker.done(who, part))
    data = {}
    for task in b.tasks(part):
        mask = np.repeat(
            np.array([t == task for t, _, _ in items]),
            np.diff(np.r_[b.indices(items)[1], len(raw)]),
        )
        both = mask & old["tie"]
        strict = mask & ~old["tie"]
        choice = old["top"] != high["top"]
        grade = old["hit"] != high["hit"]
        assert not (grade & ~choice).any()
        data[task] = dict(
            n=int(mask.sum()),
            old_ties=int(both.sum()),
            new_ties=int(high["tie"][mask].sum()),
            choice=int(choice[mask].sum()),
            grade=int(grade[mask].sum()),
            tied_choice=int(choice[both].sum()),
            tied_grade=int(grade[both].sum()),
            strict_choice=int(choice[strict].sum()),
            strict_grade=int(grade[strict].sum()),
            changed_logits=int(np.any(now[mask, :5] != raw[mask, :5], axis=1).sum()),
            max_abs=float(np.abs(now[mask, :5] - raw[mask, :5]).max()),
        )
        assert data[task]["changed_logits"] > mask.sum() * 0.95
    out = dict(
        plan=PLAN, previous=sha256_file(meta), current=sha256_file(newer), stats=data
    )
    b.record(
        REPORT / STUDY / "comparisons" / (entry.identifier(who, part) + ".json"),
        out,
        check,
    )
    print(who, part, data, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "grade", "panel", "compare", "test"))
    p.add_argument("who", choices=b.MODELS + ("six", "ten"))
    p.add_argument("parts", nargs="+")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.action == "panel":
        assert a.who in ("six", "ten")
        with protocol():
            for key in a.parts:
                assert key in ("arc", "mmlu", "openbook", "csqa")
                panel.collect(key, a.who == "ten", a.check)
                answer_identity.run(key + "_" + a.who, a.check)
        return
    assert a.who in b.MODELS and set(a.parts) <= set(PARTS)
    if a.action == "compare":
        for part in a.parts:
            compare(a.who, part, a.check)
        return
    engine = nullcontext()
    if a.who == "gemma412" and a.action == "run":
        from .plus_generate import runtime

        engine = runtime("gemma412")
    with engine, protocol() as state:
        if a.action == "run":
            worker.work(a.who, a.parts)
            assert state["head"]["hits"] > 0
        else:
            for part in a.parts:
                if a.action == "test":
                    _, p, _, _ = worker.prepare(a.who, part)
                    print(p["head"], a.who, p["total"], flush=True)
                else:
                    worker.grade(a.who, part)
    if a.action == "grade":
        for part in a.parts:
            compare(a.who, part, a.check)


if __name__ == "__main__":
    main()
