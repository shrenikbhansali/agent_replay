"""Exploratory first-line interface on the two original frozen generations."""

import argparse
import os
from time import monotonic
import numpy as np

from tiebench import hx, load_json, save_json, sha256_file
from . import signed_data as v, signed_report as s, same_acceptance as paired

a, d, b = v.a, v.d, v.b
PLAN = a.ROOT / "prereg/v4_advice_line.md"
HOME = a.HOME / "line"
CARD = a.FREEZE.parent / "lines.json"
SOURCES = (*a.ARMS, "matched")


def extract(row):
    text, sep, _ = row["raw"].partition("\n")
    return text, v.g.expr.parse(text, bool(sep or row["ended"]))


def census():
    old = load_json(v.OUT / "bank.json")
    assert old["program"] == sha256_file(v.__file__)
    banks = []
    status = {}
    for ix, model in enumerate(b.MODELS):
        result = {}
        ended = 0
        for part in range(4):
            folder = b.HOME / f"{model}-{part}"
            card = load_json(folder / "complete.json")
            assert hx(card) == old["teacher"][ix][part]
            path = folder / (card["job"] + ".json")
            assert sha256_file(path) == card["file"]
            for row in load_json(path):
                assert row["id"] not in result
                result[row["id"]] = extract(row)
                ended += int(row["ended"])
        banks.append(result)
        status[model] = dict(n=len(result), ended=ended)
    questions, manifest = b.cohort()
    assert manifest == old["bank"]
    original, _, _ = v.panels()
    cohort, novel, counts = {}, {}, {}
    for k, problem in questions.items():
        prior = {row[1] for row in original[k]}
        rows = [(k, u, q, y, banks[0][u], banks[1][u]) for u, q, y in problem]
        selected = [
            item
            for item in rows
            if d.p.conflict(item[2], item[3], item[4][1], item[5][1])
        ]
        assert all(
            d.path_check.conditions(q, y, x, z, t, w)["hidden"]
            for _, _, q, y, (t, x), (w, z) in selected
        )
        cohort[k] = selected
        novel[k] = [item for item in selected if item[1] not in prior]
        counts[k] = dict(
            n=len(rows),
            original=len(prior),
            legal=sum(v.g.legal(row[4][1]) and v.g.legal(row[5][1]) for row in rows),
            first_line=len(selected),
            new=len(novel[k]),
            ids=hx([u[1] for u in selected]),
        )
    for panel in (cohort, novel):
        assert all(panel.values())
    desc = dict(
        source=sha256_file(__file__),
        protocol=sha256_file(PLAN),
        prior=hx(old),
        original_termination=status,
        counts=counts,
        job_program=sha256_file(s.__file__),
    )
    return cohort, novel, desc


def prompts(panel, r):
    tok = d.p.tokenizers([r])[r]
    empty = {k: [] for k in panel}
    ev = [[u, d.td.v.encode(tok, r, q)] for u, q in v.evaluation(panel, empty)]
    assert len(ev) == len({u for u, x in ev}) == 14 * sum(map(len, panel.values()))
    assert max(len(x) for u, x in ev) <= 4096
    return ev


def prepare():
    panel, new, desc = census()
    print(desc, flush=True)
    for r in d.READERS:
        ev = prompts(panel, r)
        path = HOME / (r + ".gz")
        if not path.exists():
            d.td.cache.write(path, ev)
        assert ev == list(d.td.cache.decode(path))
        desc[r] = dict(n=len(ev), inputs=hx(ev), file=sha256_file(path))
    if not CARD.exists():
        save_json(CARD, desc)
    assert desc == load_json(CARD)


def origin(r, src, arm, i):
    if src == "matched":
        return paired.folder(r, arm, i)
    return s.train.station(r, src, arm, i)


def slot(r, src, arm, i):
    return HOME / f"{r}-{src}-{arm}-{i}"


def read(r):
    doc = load_json(CARD)
    assert doc["protocol"] == sha256_file(PLAN) and doc["source"] == sha256_file(
        __file__
    )
    path = HOME / (r + ".gz")
    assert sha256_file(path) == doc[r]["file"]
    ev = list(d.td.cache.decode(path))
    assert doc[r]["inputs"] == hx(ev)
    return ev, doc


def adapter(r, src, arm, i):
    start = origin(r, src, arm, i)
    receipt = load_json(start / "complete.json")
    model = start / receipt["job"]
    digest = receipt["adapter"]
    if src == "matched":
        assert receipt["enrollment"] == sha256_file(paired.FREEZE)
        digest = {"adapter_model.safetensors": digest}
    else:
        assert receipt["config"]["plan"] == sha256_file(a.PLAN)
    for f, h in digest.items():
        assert sha256_file(model / f) == h
    return model, receipt


def apply(r, src, arm, i):
    from peft import PeftModel
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    t = monotonic()
    job = os.environ["SLURM_JOB_ID"]
    save = slot(r, src, arm, i)
    assert not (save / "complete.json").exists()
    ev, ref = read(r)
    model, fit = adapter(r, src, arm, i)
    net, tok = s.train.math_generate.load_model(r)
    reader = PeftModel.from_pretrained(net, str(model), is_trainable=False).eval()
    cfg = dict(probe=False, limit=4096, cap=96, batch=96, budget=20000)
    out = s.train.crossover.infer(
        reader, tok, [u for u, x in ev], [x for u, x in ev], cfg
    )
    path = save / (job + ".gz")
    d.td.cache.write(path, out)
    save_json(
        save / "complete.json",
        dict(
            job=job,
            fit=hx(fit),
            bank=hx(ref),
            n=len(ev),
            seconds=monotonic() - t,
            outputs=sha256_file(path),
            cfg=cfg,
        ),
    )


def estimates(arms, src):
    if src == "matched":
        contrasts = dict(
            ordering=dict(o332=1, ms24=-1),
            olmo=dict(o332=1, fair=-1),
            mistral=dict(ms24=1, fair=-1),
        )
        family = 2
    elif src == "common":
        contrasts = dict(
            slope=dict(high=1, low=-1),
            excess=dict(max=1, mention=-1),
            negative=dict(min=1),
            low_fair=dict(low=1, fair=-1),
            high_fair=dict(high=1, fair=-1),
            fair_mention=dict(fair=1, mention=-1),
            fair_remove=dict(fair=1, remove=-1),
            max_remove=dict(max=1, remove=-1),
        )
        family = 6
    else:
        contrasts = dict(
            logged=dict(keep=1, redraw=-1),
            logged_matched=dict(keep=1, redraw=-1, permute=0),
            residual=dict(keep=1, permute=-1),
            rate=dict(permute=1, redraw=-1),
            without=dict(keep=1, remove=-1),
            suppression=dict(redraw=1, remove=-1),
            absolute=dict(keep=1),
        )
        family = 4
    result = dict(
        absolute={k: s.means(v0, True) for k, v0 in arms.items()}, contrasts={}
    )
    for label, weights in contrasts.items():
        est = s.contrasts(arms, weights, True, "primary", family)
        n = len(est["by_seed"])
        components = {}
        for metric in (
            "primary",
            "bad_wrong",
            "good_wrong",
            "bad_correct",
            "good_correct",
            "no_correct",
            "bad_valid",
            "good_valid",
            "no_valid",
            "full_trace",
            "para",
        ):
            by_task = {
                k: sum(w * arms[key][k][metric][:n] for key, w in weights.items())
                for k in b.SRC
            }
            components[metric] = dict(
                macro=float(
                    100
                    * np.mean([arr.mean() for arr in s.grouped(by_task, True).values()])
                ),
                pooled=float(
                    100 * np.concatenate(list(by_task.values()), axis=1).mean()
                ),
            )
        assert np.isclose(components["primary"]["macro"], est["pp"])
        result["contrasts"][label] = dict(**est, components=components)
    return result


def report(r, src):
    ev, ref = read(r)
    all_items, extra, desc = census()
    assert all(ref[k] == v0 for k, v0 in desc.items())
    assert prompts(all_items, r) == ev
    arms = paired.ARMS if src == "matched" else a.ARMS[src]
    logs = {}
    complete, novel = {}, {}
    for arm in arms:
        panels = []
        extras = []
        for i in paired.SEEDS if src == "matched" else a.seeds(src, arm):
            _, fit = adapter(r, src, arm, i)
            path = slot(r, src, arm, i)
            rec = load_json(path / "complete.json")
            assert rec["fit"] == hx(fit) and rec["bank"] == hx(ref)
            assert rec["job"] != os.environ["SLURM_JOB_ID"] and rec["job"] not in logs
            logs[rec["job"]] = hx(rec)
            output = s.read_values(path / (rec["job"] + ".gz"), rec, ev)
            for bucket, source in ((panels, all_items), (extras, extra)):
                bucket.append(
                    {
                        k: s.stats.table(output, rows, s.stats.conflict)
                        for k, rows in source.items()
                    }
                )
        complete[arm] = s.stack(panels)
        novel[arm] = s.stack(extras)
    assert sha256_file(s.__file__) == ref["job_program"]
    save_json(
        HOME / f"{r}-{src}.json",
        dict(
            reader=r,
            source=src,
            bank=hx(ref),
            logs=logs,
            exploratory=True,
            all_lines=estimates(complete, src),
            new_only=estimates(novel, src),
        ),
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("prepare", "apply", "report"))
    p.add_argument("r", nargs="?", choices=d.READERS)
    p.add_argument("src", nargs="?", choices=SOURCES)
    p.add_argument("arm", nargs="?")
    p.add_argument("i", nargs="?", type=int)
    args = p.parse_args()
    if args.mode == "prepare":
        prepare()
    elif args.mode == "apply":
        apply(args.r, args.src, args.arm, args.i)
    else:
        report(args.r, args.src)
