"""Reader runs on Gemma paired with each original solver, after locking forecasts."""
import importlib.util
import os
from pathlib import Path
import sys

import forecast1234 as plan
import ties1219 as t
from forecast1234 import OUT, MODELS, SQL, G, ORIGINAL, COMMIT, hx, load, sha
from ties1219 import v, a, e, l, u, c, adapter_digest

REPLAY = OUT/"verified.json"
ORDERS = {"o37": ("go", "og"), "qwen3": ("gq", "qg")}
ROLES = ("first", "last")


def parse(args):
    m, seed, role = t.parse(args)
    assert role in ROLES
    return m, seed, role


def pins():
    assert load(REPLAY)["forecast"] == sha(COMMIT)
    assert load(REPLAY)["job"] != load(COMMIT)["job"]
    plan.original()
    files = [Path(__file__), Path(plan.__file__), PLAN, ORIGINAL, COMMIT, REPLAY]
    return {**t.pins(), **{e.localpath(p): sha(p) for p in files}}


PLAN = plan.PLAN


def render(env, tk):
    goals, schemas, offers = v.render(env, tk)
    commitments = load(COMMIT)
    assert commitments["checks"][env] == hx({k: offers[k] for k in (*MODELS, G)})
    base = load(ORIGINAL)
    m = Path(tk.name_or_path).name
    assert m in MODELS
    observed = dict(goals=hx(goals), schema=hx(schemas), n=len(goals))
    for rec in base["runs"].values():
        if rec["model"] == m:
            assert all(rec["population"][env][k] == x for k, x in observed.items())
    displays = {}
    observed["proposals"] = commitments["checks"][env]
    for partner in MODELS:
        eligible = [x is not None for x in schemas]
        seqs = {}
        for index, view in enumerate(ORDERS[partner]):
            first, last = (G, partner)[::(-1 if index else 1)]
            prompts = [t.sql({goal["db"]: schema or ""}, goal, x, y)
                       for goal, schema, x, y in zip(goals, schemas, offers[first], offers[last], strict=True)]
            inputs = l.inputs(tk, prompts)
            eligible = [ok and len(ids)+a.CAP <= 4096 for ok, ids in zip(eligible, inputs, strict=True)]
            seqs[view] = inputs
        retain = [j for j, ok in enumerate(eligible) if ok]
        assert retain
        observed[partner] = dict(retain=retain, eligible=len(retain))
        for view, values in seqs.items():
            displays[view] = retain, [values[j] for j in retain]
    return observed, displays


def deploy(node, tk, r, state, registration, check, files):
    populations, results, inputs = {}, {}, {}
    for env in SQL:
        card, display = render(env, tk)
        populations[env] = card
        inputs[env] = {}
        for view, (keep, seq) in display.items():
            key = env+"_"+view
            replies, metrics = a.generate(node, key, tk, seq, r)
            full = [None]*e.N[env]
            for i, response in zip(keep, replies, strict=True):
                full[i] = response
            inputs[env][view] = full
            results[key] = dict(metrics, complete=hx(full))
            files.append(key+".jsonl.gz")
            if not check:
                assert state["after"] == adapter_digest(r)
        del display
    return populations, results, inputs, {}


def engine():
    spec = importlib.util.spec_from_file_location("paired_forecast", Path(t.__file__))
    instance = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(instance)
    instance.OUT, instance.parse, instance.pins = OUT, parse, pins
    instance.DOMAINS = SQL
    instance.ORDERS = ORDERS["o37"]+ORDERS["qwen3"]
    instance.deploy = deploy
    return instance


def test(m):
    a.setup(m)
    tk = l.c.get_tokenizer(m)
    print("Committed", hx(pins()), flush=True)
    for env in SQL:
        meta, views = render(env, tk)
        assert set(views) == set(engine().ORDERS)
        print(env, m, meta["n"], {k: (len(x), max(map(len, y)), hx(y)) for k, (x, y) in views.items()}, flush=True)
    print("Ready", m, flush=True)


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
