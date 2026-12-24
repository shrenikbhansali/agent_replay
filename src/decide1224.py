"""Measure next-digit decisions after the original SQL and arithmetic updates."""
from pathlib import Path
import os
import sys
import time

import numpy as np
import choices1224 as c
import choose1217 as v
import ties1219 as t
import fit1220 as math
from bxproof import ROOT, tasks, confirm, load, sha, freeze
from choose1217 import a, e, f, hx, l, u, adapter_digest, MODELS
from choices1224 import OUT, PLAN, N

BANK = c.DATA/"drafts.json"
PROOF = OUT/"solvers.json"
PAIRED = OUT/"solvers_checked.json"
DUAL = ("oqA", "oqB", "qoA", "qoB")
PLAIN = ("oq", "qo")
ARMS = dict(source=("A", "B", "balanced"), sql=("first", "last", "equal"),
            math=("first", "last", "equal"), reference=("base", "draft"))
SYSTEM = "Solve the multiple-choice problem. The digits identify the options."
BUDGET = {"qwen3": 4096, "o37": 5120}
MISSING = "[no answer]"
FIELDS = ("success", "o", "q", "proper", "tie", "gap", "p_correct", "p_o", "p_q", "absent")


def parse(args):
    model, k, family, role = args
    assert model in MODELS and k in ("1", "2", "3") and role in ARMS[family]
    assert not (family == "reference" or role == "balanced") or k == "1"
    return model, 119300+int(k), family, role


def pins(family, role):
    files = [Path(__file__), c.INDEX, c.CHECK]
    if role != "draft":
        files.extend((PROOF, PAIRED))
    earlier = dict(source=v.pins, sql=t.pins, math=math.pins, reference=v.pins)[family]()
    return {**earlier, **c.pins(), **{e.localpath(k): sha(k) for k in files}}


def training(tk, seed, family, role):
    if family == "source":
        return f.dataset(tk, e.amended.resources(), seed, role)
    if family == "sql":
        return t.training(tk, t.c.resources(), seed, role)
    if family == "math":
        return math.training(tk, math.c.resources(), seed, role)
    assert family == "reference"
    return [], None


def bank():
    proof = load(PROOF)
    assert load(PAIRED)["receipt"] == sha(PROOF) and proof["bank"] == sha(BANK)
    data = load(BANK)
    assert set(data) == set(N)
    for env, group in data.items():
        assert set(group) == set(MODELS)
        assert all(len(row) == N[env] for row in group.values())
        assert hx(group) == proof["parts"][env]
    return data


def visible(family, role):
    if role == "draft":
        return ("none",)
    if role == "base":
        return DUAL+PLAIN
    return DUAL if family == "source" else PLAIN


def message(task, name, pair):
    text = task["question"]+"\n\n"+"\n".join(str(i)+". "+x for i, x in enumerate(task["options"]))
    if name != "none":
        sign = 1 if name[:2] == "oq" else -1
        roles = ("another solver",)*2
        if name in DUAL:
            roles = tuple("solver "+q for q in ("AB" if name[-1] == "A" else "BA"))
        for solver, answer in list(zip(roles, pair, strict=True))[::sign]:
            draft = str(answer) if answer >= 0 else MISSING
            text += t.FIELD.replace("another solver", solver)+draft
    text += "\n\nReturn just the digit of the correct option."
    return [dict(role="system", content=SYSTEM), dict(role="user", content=text)]


def allowed(tk):
    items = [tk.encode(str(i), add_special_tokens=False) for i in range(10)]
    assert all(len(x) == 1 and tk.decode(x) == str(k) for k, x in enumerate(items))
    vocab = [q[0] for q in items]
    assert len(set(vocab)) == 10
    return vocab


def render(tk, env, items, offers, names):
    vocab = allowed(tk)
    assert len(items) == N[env]
    pairs = [(x, y) for x, y in zip(*(offers[m] for m in MODELS), strict=True)] if offers else [None]*len(items)
    views = {}
    for name in names:
        group = [message(task, name, pair) for task, pair in zip(items, pairs, strict=True)]
        seq = l.inputs(tk, group)
        assert len(seq) == len(items)
        for j in (0, len(seq)//2, len(seq)-1):
            reference = l.chat(tk, group[j])
            for digit in range(len(items[j]["options"])):
                assert tk.encode(reference+str(digit), add_special_tokens=False) == seq[j]+[vocab[digit]]
        views[name] = seq
        del group
    for x, y in (("oqA", "oqB"), ("qoA", "qoB"), ("oq", "qo")):
        if x not in names:
            continue
        for r, s, pair in zip(views[x], views[y], pairs, strict=True):
            if y == "qo" and -1 in pair:
                continue
            assert len(r) == len(s)
            diff = [(i, j) for i, j in zip(r, s, strict=True) if i != j]
            if y == "qo":
                p, q = (vocab[a0] for a0 in pair)
                assert diff == ([] if p == q else [(p, q), (q, p)])
            else:
                assert len(diff) == 2 and diff[0] == diff[1][::-1]
    valid = [max(map(len, each))+1 <= 4096 for each in zip(*views.values(), strict=True)]
    sizes = [len(z["options"]) for z in items]
    spec = dict(n=len(items), max_len=max(max(map(len, g)) for g in views.values()),
                passed=sum(valid), lengths=hx(sizes), covered=hx(valid), ids=vocab)
    return views, valid, sizes, spec


def test(model, real=False):
    e.cpu()
    assert set(c.keys()) == set(N)
    a.setup(model)
    tk = l.c.get_tokenizer(model)
    print("letters", model, allowed(tk), flush=True)
    props = bank() if real else {}
    for env, items in c.questions().items():
        demo = {m: [k if k == 0 else len(z["options"])-1 for z in items] for k, m in enumerate(MODELS)}
        views, _, _, spec = render(tk, env, items, props.get(env, demo), DUAL+PLAIN+("none",))
        print(env, spec, flush=True)
        del views
    print("Verified the seven views, source field swaps and legal choices.", model, hx(pins("reference", "draft")))


def groups(prompts, valid, budget=12288):
    order = sorted((j for j, x in enumerate(valid) if x), key=lambda i: len(prompts[i]))
    take = []
    for idx in order:
        n = len(prompts[idx])
        if take and (n*(len(take)+1) > budget or len(take) >= 128):
            yield take
            take = []
        take.append(idx)
    if take:
        yield take


def forward(r, prompts, valid, vocab):
    import torch
    ts = time.monotonic()
    tokens = torch.tensor(vocab, device="cuda")
    rows = [None]*len(prompts)
    selection = {0, 1, 7, 24, 63, 127, len(rows)//2, len(rows)-1}
    padded = 0

    def evaluate(ids):
        nonlocal padded
        X = [prompts[i] for i in ids]
        width = max(map(len, X))
        z = torch.tensor([p+[r.tok.pad_token_id]*(width-len(p)) for p in X], device="cuda")
        padded += z.numel()
        idx = torch.tensor([len(p)-1 for p in X], device="cuda")
        state = r.decoder(input_ids=z, use_cache=False, return_dict=True).last_hidden_state
        logits = l.readout(r, state[torch.arange(len(idx), device=z.device), idx]).float()
        assert torch.isfinite(logits).all()
        part = logits.index_select(1, tokens).cpu().tolist()
        best = logits.argmax(1).cpu().tolist()
        return [[v, w] for v, w in zip(part, best, strict=True)]

    with torch.no_grad():
        done = 0
        for ids in groups(prompts, valid):
            for i, z in zip(ids, evaluate(ids), strict=True):
                assert rows[i] is None
                rows[i] = z
            if done//2048 != (done+len(ids))//2048:
                print("decisions", done+len(ids), round(time.monotonic()-ts, 1), flush=True)
            done += len(ids)
        checks = [[i, evaluate([i])[0]] for i in sorted(selection) if i < len(rows) and valid[i]]
    assert done == sum(valid)
    return dict(rows=rows, checks=checks, padded=padded)


def unpack(value, prompts, valid, sizes, vocab):
    vals, audits = value["rows"], value["checks"]
    assert len(vals) == len(prompts) == len(sizes)
    assert all((row is not None) == ok for row, ok in zip(vals, valid, strict=True))
    fixed = sorted(k for k in {0, 1, 7, 24, 63, 127, len(vals)//2, len(vals)-1} if k < len(vals) and valid[k])
    assert [a0[0] for a0 in audits] == fixed
    widths = sum(len(indices)*max(len(prompts[i]) for i in indices) for indices in groups(prompts, valid))
    assert value["padded"] == widths+sum(len(prompts[k]) for k in fixed)
    x = np.array([z[0] if z is not None else [0]*10 for z in vals], dtype=float)
    assert x.shape == (len(vals), 10) and np.isfinite(x).all()
    x[np.arange(10)[None] >= np.asarray(sizes)[:, None]] = -np.inf
    winner = x.argmax(axis=1)
    q = np.exp(x-x.max(1, keepdims=True))
    q /= q.sum(1, keepdims=True)
    ordered = np.sort(x, axis=1)
    gap = ordered[:, -1]-ordered[:, -2]
    use = np.asarray(valid, bool)
    proper = np.asarray([int(z is not None and z[1] in vocab[:k]) for z, k in zip(vals, sizes, strict=True)])
    assert np.allclose(q.sum(1), 1)
    gap[~use], winner[~use], q[~use] = 0, -1, 0
    check_diff = [float(np.max(np.abs(np.subtract(z[0], vals[i][0])))) for i, z in audits]
    changes = [int(winner[i] != np.argmax(z[0][:sizes[i]])) for i, z in audits]
    stats = dict(inputs=hx(prompts), sizes=hx(sizes), covered=hx(valid), decisions=hx(winner.tolist()),
                 tokens=sum(map(len, prompts)), padded=value["padded"], top=int(proper.sum()), n=len(vals),
                 ties=int(((gap == 0) & use).sum()), checked=len(fixed), changed=sum(changes),
                 max_diff=max(check_diff), lost=int((~use).sum()))
    return winner, proper, gap, q, stats


def grade(winner, proper, gap, q, gold, pair):
    flags = []
    for i, target in enumerate(gold):
        z = winner[i]
        x, y = (pair[model][i] for model in MODELS) if pair else (-1, -1)
        flags.append([int(z == target), int(z >= 0 and z == x), int(z >= 0 and z == y), int(proper[i]),
                      int(z >= 0 and gap[i] == 0), round(float(gap[i]), 6), round(float(q[i, target]), 7),
                      round(float(q[i, x]), 7) if x >= 0 else 0, round(float(q[i, y]), 7) if y >= 0 else 0,
                      int(z < 0)])
    return flags


def deploy(node, r, tk, family, role, state, files, check):
    names = visible(family, role)
    fields = c.questions()
    options = {} if role == "draft" else bank()
    if check:
        e.cpu()
        gold = c.keys()
    outcomes, spans, metrics = {}, {}, {}
    for env in N:
        streams, valid, sizes, spans[env] = render(tk, env, fields[env], options.get(env), names)
        outcomes[env] = {}
        print("inputs", env, spans[env], flush=True)
        for name, prompts in streams.items():
            key = env+"_"+name
            rel = key+".json"
            if check:
                value = load(node/rel)
            else:
                value = forward(r, prompts, valid, spans[env]["ids"])
                freeze(node/rel, value)
                assert adapter_digest(r) == state["after"]
            files.append(rel)
            pred, top, gap, probs, metrics[key] = unpack(value, prompts, valid, sizes, spans[env]["ids"])
            if check:
                outcomes[env][name] = grade(pred, top, gap, probs, gold[env], options.get(env))
            print(key, "ties", metrics[key]["ties"], "delta", metrics[key]["max_diff"], flush=True)
            del value
        del streams
    return outcomes, spans, metrics


def run(args, job, check):
    model, seed, family, role = parse(args)
    if not check:
        u.w.strict.setup("strict")
    a.setup(model)
    lock = pins(family, role)
    node = OUT/job
    if check:
        e.cpu()
        prev = load(node/"complete.json")
        assert prev["args"] == args and prev["job"] == job and prev["pins"] == lock
        assert all(sha(node/p) == value for p, value in prev["digests"].items())
        r, tk, state = None, l.c.get_tokenizer(model), prev["state"]
    else:
        node.mkdir(parents=True)
        r = l.init(model, seed, node)
        r.budget = BUDGET[model]
        tk = r.tok
        state = dict(before=adapter_digest(r))
    meta = load(node/"environment.json")
    assert meta["seed"] == seed and meta["model"] == model and "H200" in meta["device"]
    assert meta["base"] == load(ROOT/"env"/(model+".json"))
    assert meta["rank"] == 8 and meta["max_logit_diff"] < .25
    files = ["environment.json"]
    rows, data = training(tk, seed, family, role)
    if check:
        assert data == prev["training"]
    if family == "reference":
        if not check:
            state["after"] = adapter_digest(r)
        assert data is None and state["before"] == state["after"]
    else:
        if check:
            bill = load(node/"bill.json")
        else:
            print("fit", args, hx(data), flush=True)
            bill = l.train(r, rows)
            state["after"] = adapter_digest(r)
            freeze(node/"bill.json", bill)
        assert state["before"] != state["after"] and bill["lr"] == .0001
        l.checkbill(bill, rows)
        files.append("bill.json")
    del rows
    print("weights", args, state, flush=True)
    grades, population, metrics = deploy(node, r, tk, family, role, state, files, check)
    assert pins(family, role) == lock
    record = dict(job=job, args=args, state=state, device=meta["device"], pins=lock, population=population,
                  budget=BUDGET[model], training=data, metrics=metrics, digests={k: sha(node/k) for k in files})
    if check:
        assert record == prev and os.environ["SLURM_JOB_ID"] != job
        freeze(node/"grades.json", grades)
        stamp = dict(receipt=sha(node/"complete.json"), verifier=os.environ["SLURM_JOB_ID"])
        freeze(node/"scores.json", dict(stamp, grades=sha(node/"grades.json"), keys=sha(c.KEY)))
        freeze(node/"checked.json", dict(record, **stamp))
    else:
        freeze(node/"complete.json", record)


def verified(task):
    info, meta = confirm(OUT, task)
    node = OUT/task["job"]
    stamp = load(node/"scores.json")
    model, seed, family, role = parse(task["args"])
    assert info["args"] == task["args"] and info["pins"] == pins(family, role)
    assert info["device"] == meta["device"] and (meta["model"], meta["seed"], meta["gpu"]) == (model, seed, "h200")
    assert stamp["keys"] == c.record()["secret"] and all(stamp[k] == info[k] for k in ("receipt", "verifier"))
    assert stamp["grades"] == sha(node/"grades.json")
    grades = load(node/"grades.json")
    names = visible(family, role)
    assert set(grades) == set(N)
    assert set(info["metrics"]) == {k+"_"+h for k in N for h in names}
    for env, n in N.items():
        assert set(grades[env]) == set(names)
        assert all(np.shape(vals) == (n, len(FIELDS)) for vals in grades[env].values())
    return info, dict(meta, weights=info["state"], scores=sha(node/"scores.json")), grades


def solvers(tags, check):
    e.cpu()
    details, rates, drafts = {}, {}, {env: {} for env in N}
    gold, prompts = c.keys(), c.questions()
    for task in tasks(tags, "decide1224"):
        info, meta, grades = verified(task)
        model, _, family, role = parse(task["args"])
        assert family == "reference" and role == "draft" and model not in details
        details[model] = meta
        rates[model] = {}
        for env, n in N.items():
            key = env+"_none"
            value = load(OUT/task["job"]/(key+".json"))
            raw = value["rows"]
            assert len(raw) == n
            new = []
            for i, (z, item, truth) in enumerate(zip(raw, prompts[env], gold[env], strict=True)):
                assert 0 <= truth < len(item["options"])
                idx = max(range(len(item["options"])), key=lambda j: z[0][j]) if z else -1
                assert grades[env]["none"][i][0] == int(idx == truth)
                new.append(idx)
            assert hx(new) == info["metrics"][key]["decisions"]
            drafts[env][model] = new
            summary = np.array(grades[env]["none"])
            rates[model][env] = dict(n=n, right=int(summary[:, 0].sum()), proper=int(summary[:, 3].sum()),
                                     tie=int(summary[:, 4].sum()), missing=new.count(-1))
            print(model, env, rates[model][env], flush=True)
    assert set(details) == set(MODELS)
    population = {}
    for env in N:
        z = np.array([drafts[env][m] for m in MODELS])
        wins = z == np.asarray(gold[env])
        mask = (wins.sum(0) == 1) & (z.min(0) >= 0)
        population[env] = dict(n=N[env], total=int(mask.sum()), right=wins[:, mask].sum(1).tolist(),
                               agree=int((z[0] == z[1]).sum()), both_wrong=int((wins.sum(0) == 0).sum()),
                               selected=hx(mask.nonzero()[0].tolist()))
        print(env, population[env], flush=True)
    obj = dict(details=details, tags=tags, rates=rates, population=population,
               sources=pins("reference", "draft"), parts={env: hx(group) for env, group in drafts.items()})
    job = os.environ["SLURM_JOB_ID"]
    if check:
        prev = load(PROOF)
        assert job != prev["job"] and load(BANK) == drafts
        assert prev == dict(obj, bank=sha(BANK), job=prev["job"])
        freeze(PAIRED, dict(job=job, receipt=sha(PROOF)))
    else:
        freeze(BANK, drafts)
        freeze(PROOF, dict(obj, bank=sha(BANK), job=job))


if __name__ == "__main__":
    os.umask(0o077)
    cmd = sys.argv[1]
    if cmd == "test":
        test(sys.argv[2], len(sys.argv) > 3)
    elif cmd == "run":
        run(sys.argv[2:], os.environ["SLURM_JOB_ID"], False)
    elif cmd == "check":
        run(sys.argv[3:], sys.argv[2], True)
    elif cmd in ("solvers", "repeat"):
        solvers(sys.argv[2:], cmd == "repeat")
    else:
        raise ValueError(cmd)
