"""Replay 1248 with exactly the original preflight key order in each BFCL tool descriptor."""
import json
import os
from pathlib import Path
import sys

import calls1248 as w
from bxproof import tasks as submissions, sha

PLAN = w.ROOT/"notes/1248_order.md"
original, previous = w.inputs, w.stage


def ordered():
    data = original()
    # Frozen metadata JSON sorts dictionaries recursively. Restore the precise
    # presentation that was used to compute each population token hash.
    rows = []
    with w.b.fetchbfcl.archive() as z:
        for category in w.b.SIZES:
            path = "bfcl_eval/data/BFCL_v4_"+category+".json"
            for raw in z.read(path).splitlines():
                row = json.loads(raw)
                rows.append(dict(q=row["question"][0][0]["content"], tools=row["function"]))
    assert rows == data["bfcl"]
    data["bfcl"] = rows
    return data


def stage(solve):
    return {**previous(solve), **{w.e.localpath(f): sha(f) for f in (Path(__file__), PLAN)}}


def tasks(tags, worker):
    assert worker == "calls1248"
    return submissions(tags, "ordered1248")


def test():
    w.e.cpu()
    data = ordered()
    target = w.system_data()
    for model in w.MODELS:
        w.a.setup(model)
        tk = w.l.c.get_tokenizer(model)
        for env, items in data.items():
            _, pop = w.render(tk, env, items)
            assert pop == target["shapes"][model][env]
            print("matched", model, env, pop["fit"], pop["hashes"]["none"], flush=True)


w.inputs, w.stage, w.tasks = ordered, stage, tasks


if __name__ == "__main__":
    os.umask(0o077)
    action = sys.argv[1]
    if action == "test":
        test()
    elif action == "bank":
        w.freeze_bank(sys.argv[2:])
    else:
        assert action in ("run", "check")
        check = action == "check"
        args = sys.argv[3 if check else 2:]
        worker = w.engine(args[0], args[2])
        worker.run(args, sys.argv[2] if check else os.environ["SLURM_JOB_ID"], check)
