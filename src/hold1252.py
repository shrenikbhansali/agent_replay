"""Evaluate unaided solvers and locked 1219 readers on KaggleDBQA and WikiSQL."""
from collections import Counter
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import panel1252 as p
import ties1219 as t
import withdraw1240 as w
from bxproof import ROOT, freeze, load, sha, tasks
from ties1219 import a, c, hx, l, u

OUT = p.OUT
DOMAINS = tuple(p.N)
MODELS = p.MODELS
ROLES = t.ROLES
BANK = p.DATA/"proposals.json"
BANK_RECEIPT = OUT/"bank.json"
BANK_CHECK = OUT/"bank_checked.json"
FORECAST = OUT/"forecasts.json"
FORECAST_CHECK = OUT/"forecasts_checked.json"

SQL_IFACE = SimpleNamespace(
    N=p.N,
    public=p.public,
    grade=p.grade,
    cpu=p.e.cpu,
    localpath=p.e.localpath,
)


def parse_draft(args):
    model, k, role = args
    assert model in MODELS and k == "1" and role == "draft"
    return model, 119301, "base"


def parse_reader(args):
    model, seed, role = t.parse(args)
    assert model in MODELS and role in ROLES
    return model, seed, role


def reference(args):
    parent = load(p.PARENT)
    matches = [row for row in parent["runs"].values() if row["args"] == list(args)]
    assert len(matches) == 1, args
    return matches[0]


def verified_bank():
    receipt, check = load(BANK_RECEIPT), load(BANK_CHECK)
    assert check["receipt"] == sha(BANK_RECEIPT) and receipt["job"] != check["job"]
    assert check["bank"] == receipt["bank"] == sha(BANK)
    assert receipt["inventory"] == sha(p.INDEX) and receipt["enrolled"] == sha(p.CHECK)
    return load(BANK), receipt


def verified_forecasts():
    card, check = load(FORECAST), load(FORECAST_CHECK)
    assert check["receipt"] == sha(FORECAST) and card["job"] != check["job"]
    assert card["bank_receipt"] == sha(BANK_RECEIPT) and card["bank_check"] == sha(BANK_CHECK)
    return card


def pins(mode):
    p.inventory()
    files = [Path(__file__), Path(w.__file__), Path(u.__file__), p.INDEX, p.CHECK]
    base = {**t.pins(), **p.sources(), **{p.e.localpath(f): sha(f) for f in files}}
    if mode == "draft":
        return base
    assert mode == "reader"
    verified_bank()
    verified_forecasts()
    extra = [BANK_RECEIPT, BANK_CHECK, FORECAST, FORECAST_CHECK]
    return {**base, **{p.e.localpath(f): sha(f) for f in extra}, "proposals_sha": sha(BANK)}


def render_schemas(env, tk):
    data = p.public(env)
    catalog, goals = data["catalog"], data["goals"]
    assert len(goals) == p.N[env]
    initial = l.inputs(tk, [a.prompt(catalog, g) for g in goals])
    schemas = [catalog[g["db"]] if len(x) <= u.MAX-u.RESERVE else u.schema(tk, catalog, g)
               for g, x in zip(goals, initial, strict=True)]
    shortened = sum(s != catalog[g["db"]] for s, g in zip(schemas, goals, strict=True))
    return goals, schemas, shortened


def enroll_draft(env, tk, *unused):
    goals, schemas, shortened = render_schemas(env, tk)
    prompts = [a.prompt({g["db"]: s or ""}, g, None) for g, s in zip(goals, schemas, strict=True)]
    seqs = l.inputs(tk, prompts)
    kept = [i for i, (s, seq) in enumerate(zip(schemas, seqs, strict=True))
            if s is not None and len(seq)+a.CAP <= 4096]
    assert kept
    selected = list(range(len(goals)))
    panel = dict(n=len(goals), eligible=len(kept), shortened=shortened,
                 membership=hx(selected), retained=hx(kept), goals=hx(goals), schema=hx(schemas))
    return kept, panel, dict(none=[seqs[i] for i in kept])


def enroll_reader(env, tk, *unused):
    goals, schemas, shortened = render_schemas(env, tk)
    bank, _ = verified_bank()
    offers = bank[env]
    assert tuple(sorted(offers)) == MODELS and all(len(offers[m]) == len(goals) for m in MODELS)
    selected = list(range(len(goals)))
    eligible = [s is not None for s in schemas]
    prompts = {}
    for h, view in enumerate(t.ORDERS):
        x, y = [offers[m] for m in MODELS][::1 if h == 0 else -1]
        seq = l.inputs(tk, [t.sql({goals[i]["db"]: schemas[i] or ""}, goals[i], x[i], y[i]) for i in selected])
        for i, s in zip(selected, seq, strict=True):
            if len(s)+a.CAP > 4096:
                eligible[i] = False
        prompts[view] = seq
    kept = [i for i in selected if eligible[i]]
    assert kept
    active = {view: [prompts[view][i] for i in kept] for view in t.ORDERS}
    panel = dict(n=len(goals), eligible=len(kept), shortened=shortened,
                 membership=hx(selected), retained=hx(kept), goals=hx(goals),
                 proposals=hx(offers), schema=hx(schemas))
    return kept, panel, active


def engine(mode, ref_args=None):
    assert mode in ("draft", "reader")
    inst = w.isolated("sql", "hold")
    inst.OUT = OUT
    inst.DOMAINS = DOMAINS
    inst.e = SQL_IFACE
    inst.pins = lambda: pins(mode)
    if mode == "draft":
        inst.parse = parse_draft
        inst.ORDERS = ("none",)
        inst.enroll = enroll_draft
    else:
        inst.parse = parse_reader
        inst.ORDERS = t.ORDERS
        inst.enroll = enroll_reader
        base_deploy = inst.deploy

        def checked_deploy(node, tk, r, state, registration, check, files):
            if ref_args is not None:
                ref = reference(ref_args)
                assert state == ref["weights"], (ref_args, state, ref["weights"])
                if ref_args[2] != "base":
                    bill = load(node/"bill.json")
                    assert bill["padded"] == ref["padded"]
                    assert bill["steps"] == ref["inputs"]["fixed"]["stats"]["steps"]
            return base_deploy(node, tk, r, state, registration, check, files)

        inst.deploy = checked_deploy
        base_verified = inst.verified

        def checked_verified(task):
            info, meta, grades = base_verified(task)
            ref = reference(task["args"])
            assert info["state"] == ref["weights"]
            assert info["training"] == ref["inputs"]
            if task["args"][2] != "base":
                bill = load(OUT/task["job"]/"bill.json")
                assert bill["padded"] == ref["padded"]
                assert bill["steps"] == ref["inputs"]["fixed"]["stats"]["steps"]
            return info, meta, grades

        inst.verified = checked_verified
    return inst


def seal_bank(tags):
    p.e.cpu()
    inv = p.inventory()
    worker = engine("draft")
    details, raw_proposals, summary = {}, {}, {}
    for task in tasks(tags, "hold1252"):
        if task["args"][2] != "draft":
            continue
        model, _, _ = parse_draft(task["args"])
        assert model not in details
        info, meta, grades = worker.verified(task)
        node = OUT/task["job"]
        a.setup(model)
        tk = l.c.get_tokenizer(model)
        size = len(tk)
        details[model] = {k: meta[k] for k in ("tag", "job", "verifier", "check", "device", "weights", "scores")}
        details[model]["population"] = info["population"]
        details[model]["metrics"] = info["metrics"]
        for env in DOMAINS:
            n = p.N[env]
            pop = info["population"][env]
            keep = enroll_draft(env, tk)[0] if pop["eligible"] != n else list(range(n))
            assert hx(keep) == pop["retained"] and len(keep) == pop["eligible"]
            key = env+"_none"
            tokens = a.read(node/(key+".jsonl.gz"))
            metric = info["metrics"][key]
            assert len(tokens) == len(keep) == metric["n"] and sum(map(len, tokens)) == metric["out"]
            texts, cut, lengths = [None]*n, [0]*n, [0]*n
            for i, y in zip(keep, tokens, strict=True):
                texts[i] = a.parse(tk, y, size)
                cut[i], lengths[i] = int(y[-1] != tk.eos_token_id), len(y)
            assert hx(texts) == metric["complete"]
            items = grades[env]["none"]
            assert len(items) == n
            ref_panel = inv["panels"][env]
            flags = {k: [] for k in ("correct", "strict", "valid", "missing", "truncated", "tokens", "status")}
            offers = []
            for i, item in enumerate(items):
                assert item["scorable"] == bool(ref_panel["scorable"][i])
                assert item["empty"] == (not bool(ref_panel["nonempty"][i]))
                missing = int(not texts[i])
                if missing:
                    assert not item["success"] and not item["valid"]
                offers.append(texts[i] if texts[i] else c.MISSING)
                flags["correct"].append(int(item["success"]))
                flags["strict"].append(int(item["strict"]))
                flags["valid"].append(int(item["valid"]))
                flags["missing"].append(missing)
                flags["truncated"].append(cut[i])
                flags["tokens"].append(lengths[i])
                flags["status"].append(item["status"])
            raw_proposals.setdefault(env, {})[model] = offers
            summary.setdefault(env, {})[model] = flags
    assert tuple(sorted(details)) == MODELS
    panels = {}
    for env in DOMAINS:
        ref_panel = inv["panels"][env]
        n = p.N[env]
        po, pq = summary[env]["o37"], summary[env]["qwen3"]
        both_present = [int(not (po["missing"][i] or pq["missing"][i])) for i in range(n)]
        both_valid = [int(po["valid"][i] and pq["valid"][i]) for i in range(n)]
        sole_o = [int(both_present[i] and po["correct"][i] == 1 and pq["correct"][i] == 0) for i in range(n)]
        sole_q = [int(both_present[i] and po["correct"][i] == 0 and pq["correct"][i] == 1) for i in range(n)]
        conflict = [int(sole_o[i] or sole_q[i]) for i in range(n)]
        counts = dict(
            n=n,
            o37_correct=sum(po["correct"]),
            qwen3_correct=sum(pq["correct"]),
            o37_valid=sum(po["valid"]),
            qwen3_valid=sum(pq["valid"]),
            o37_missing=sum(po["missing"]),
            qwen3_missing=sum(pq["missing"]),
            both_correct=sum(po["correct"][i] and pq["correct"][i] for i in range(n)),
            neither_correct=sum((not po["correct"][i]) and (not pq["correct"][i]) for i in range(n)),
            both_present=sum(both_present),
            conflicts=sum(conflict),
            o37_only=sum(sole_o),
            qwen3_only=sum(sole_q),
            executable_conflicts=sum(conflict[i] and both_valid[i] for i in range(n)),
            nonempty_conflicts=sum(conflict[i] and ref_panel["nonempty"][i] for i in range(n)),
            unique_domain_conflicts=sum(conflict[i] and ref_panel["unique_domain"][i] for i in range(n)),
            clean_conflicts=sum(conflict[i] and ref_panel["clean"][i] for i in range(n)),
            identical_proposals=sum(raw_proposals[env]["o37"][i] == raw_proposals[env]["qwen3"][i] for i in range(n)),
        )
        panels[env] = dict(counts=counts, proposals=summary[env], proposals_hash=hx(raw_proposals[env]),
                           o37_accuracy=100.0*counts["o37_correct"]/n,
                           qwen3_accuracy=100.0*counts["qwen3_correct"]/n,
                           solver_gap=100.0*(counts["qwen3_correct"]-counts["o37_correct"])/n)
        print("bank", env, counts, flush=True)
    if BANK.exists():
        assert load(BANK) == raw_proposals
    else:
        freeze(BANK, raw_proposals)
    record = dict(tags=list(tags), inventory=sha(p.INDEX), enrolled=sha(p.CHECK),
                  bank=sha(BANK), details=details, panels=panels, sources=pins("draft"))
    job = os.environ["SLURM_JOB_ID"]
    if BANK_RECEIPT.exists():
        prev = load(BANK_RECEIPT)
        assert prev.pop("job") != job and prev == record
        freeze(BANK_CHECK, dict(job=job, receipt=sha(BANK_RECEIPT), bank=sha(BANK),
                                inventory=sha(p.INDEX), enrolled=sha(p.CHECK)))
    else:
        freeze(BANK_RECEIPT, dict(job=job, **record))


def test(model):
    p.e.cpu()
    inv = p.inventory()
    a.setup(model)
    tk = l.c.get_tokenizer(model)
    draft_worker = engine("draft")
    assert draft_worker.parse([model, "1", "draft"]) == (model, 119301, "base")
    print("draft pins", model, hx(draft_worker.pins()), flush=True)
    for env in DOMAINS:
        data = p.public(env)
        kept, panel, active = enroll_draft(env, tk)
        seqs = active["none"]
        assert len(kept) == panel["eligible"] == len(seqs) and max(map(len, seqs))+a.CAP <= 4096
        if env == "wiki":
            sample = data["catalog"][data["goals"][0]["db"]]
            assert "table_" in sample and "col0 " in sample and "Column meanings:" in sample
        # Counterfactual-order check using synthetic max-length SQL strings before real generation.
        synth_x = "SELECT col0 FROM table_0 WHERE col1 = 'a'"
        synth_y = "SELECT COUNT(col0) FROM table_0 WHERE col1 = 'b' AND col2 > 10"
        g0 = data["goals"][0]
        cat0 = {g0["db"]: data["catalog"][g0["db"]]}
        m_xy = t.sql(cat0, g0, synth_x, synth_y)
        m_yx = t.sql(cat0, g0, synth_y, synth_x)
        assert m_xy != m_yx and m_xy[0] == m_yx[0]
        s_xy, s_yx = l.inputs(tk, [m_xy, m_yx])
        assert s_xy != s_yx and max(len(s_xy), len(s_yx))+a.CAP <= 4096
        print("draft enroll", model, env, panel["n"], panel["eligible"], panel["shortened"],
              max(map(len, seqs)), flush=True)
    # Match training inputs for every 1219/all reader against the frozen parent card.
    res = c.resources()
    for role in ROLES:
        seeds = ("1",) if role == "base" else ("1", "2", "3")
        for sn in seeds:
            ref = reference([model, sn, role])
            _, ds = t.training(tk, res, 119300+int(sn), role)
            assert ds == ref["inputs"], (model, sn, role)
    print("Verified 1252 enrollment, WikiSQL identifiers, counterfactual order, and all 10 1219/all training histories for", model, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    op = sys.argv[1]
    if op == "test":
        for m in (sys.argv[2:] or list(MODELS)):
            test(m)
    elif op == "bank":
        seal_bank(sys.argv[2:])
    elif op in ("run", "check"):
        checking = op == "check"
        args = sys.argv[3 if checking else 2:]
        mode = "draft" if args[2] == "draft" else "reader"
        engine(mode, args).run(args, sys.argv[2] if checking else os.environ["SLURM_JOB_ID"], checking)
    else:
        raise ValueError(op)
