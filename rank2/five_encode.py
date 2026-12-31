"""Isolated grade-free input cache for the five direct correctness controls."""
import json
import os
from pathlib import Path
import sys
import numpy as np

from rank2 import direct_encode as d, direct_score as score
from rank2.acquire import ROOT, sha

TASKS = ("bbh", "korbench", "finqa", "medqa", "kandk")
PLAN = ROOT/"prereg/rank2_direct_five.md"
OUT = d.BASE/"five"
GOAL = ("Is the candidate's final answer correct for the question? Check it against the problem "
        "and its instructions. Accept a correct final answer without an explanation. "
        "Treat missing, ambiguous or contradictory final answers as incorrect. Ignore incidental formatting.")


def manifest(tag):
    return ROOT/"rank2/evidence"/f"five_enc_{tag}.json"


def pins(tag):
    assert tag in d.MODELS and __debug__ and score.SEED == 2026123174
    assert PLAN.read_text().count("> "+GOAL+"\n") == 1
    record = json.loads(d.manifest(tag).read_bytes())
    assert record["tag"] == tag and record["model"]["repo"] == d.MODELS[tag][0]
    assert record["code"] == sha(Path(d.__file__)) and record["plan"] == sha(d.PLAN)
    assert record["bank"] == sha(d.BANK)
    files = [d.manifest(tag), d.BANK, d.PLAN, PLAN, Path(__file__), Path(d.__file__),
             Path(score.__file__), ROOT/"rank2/infer.py", ROOT/"rank2/rbench_encode.py"]
    return dict(tag=tag, pins={str(p.resolve().relative_to(ROOT)): sha(p) for p in files},
                model=record["model"], tokenizer=record["tokenizer"], versions=record["versions"])


def validate(x, task, z):
    assert task in TASKS and list(z["tasks"]) == list(TASKS)
    s = d.source()["suites"][task]
    a = z["tasks"][task]
    assert a["meta"] == dict(tag=z["tag"], pins=z["pins"], task=task, goal=d.hexsum(GOAL), data=s["sha"])
    info = a["token"]
    assert info["sig"] == {k: d.sig(v) for k, v in x.items()}
    n = s["rows"]
    assert n == info["rows"] and s["slots"] == info["slots"] == n*20
    assert x["ref"].shape == x["raw"].shape == (n,20)
    assert len(x["tokens"]) == info["tokens"] == x["offset"][-1]
    assert x["offset"][0] == 0 and len(x["offset"]) == info["unique"]+1
    assert np.array_equal(np.unique(x["ref"]), np.arange(info["unique"]))
    assert (np.diff(x["offset"]) >= 10).all()
    assert np.array_equal(np.diff(x["offset"])[x["ref"]], np.minimum(d.CAP,x["raw"]))
    assert schedule(x, z["tag"]) == z["schedule"][task]


def schedule(x, tag):
    steps = list(score.batches(np.diff(x["offset"]), score.TOKEN_LIMIT[tag]))
    assert np.array_equal(np.sort(np.concatenate(steps)), np.arange(len(x["offset"])-1))
    return dict(batches=len(steps), schedule=score.hobj(steps),
                blocks=(len(steps)+score.BLOCK-1)//score.BLOCK)


def load(tag, task, source=None):
    z = json.loads((source or manifest(tag)).read_bytes())
    assert __debug__ and tag in d.MODELS and task in TASKS
    assert all(z[k] == v for k,v in pins(tag).items())
    f = OUT/"tokens"/tag/f"{task}.npz"
    assert f.is_file() and not f.is_symlink() and z["tasks"][task]["fp"] == sha(f)
    with np.load(f, allow_pickle=False) as raw:
        x = dict(raw)
    validate(x,task,z)
    return x,z


def main(tag):
    os.environ["RAYON_NUM_THREADS"] = os.environ.get("SLURM_CPUS_PER_TASK", "2")
    import transformers,tokenizers
    z = pins(tag)
    tok, config = d.tokenizer(tag)
    assert z["versions"] == [transformers.__version__, tokenizers.__version__]
    assert z["tokenizer"] == config
    d.verify(tag,z)
    b = d.source()
    tasks, schedules = {}, {}
    folder = OUT/"tokens"/tag
    job = os.environ["SLURM_JOB_ID"]
    for task in TASKS:
        path = d.BASE/b["job"]/f"{task}.jsonl"
        r = b["suites"][task]
        assert sha(path) == r["sha"] and r["slots"] == 20*r["rows"]
        tasks[task] = d.build(task,path,GOAL,folder,tag,tok,dict(tag=tag,pins=z["pins"]))
        with np.load(folder/f"{task}.npz",allow_pickle=False) as raw:
            schedules[task] = schedule(raw,tag)
        print("encoded",tag,task,tasks[task]["token"]["unique"],schedules[task]["blocks"],flush=True)
    assert z == pins(tag)
    (d.BASE/job).mkdir(exist_ok=True)
    path = d.BASE/job/manifest(tag).name
    d.atomic(path,dict(**z, job=job,tasks=tasks,schedule=schedules))
    for task in TASKS:
        load(tag,task,path)
    print("PASS",tag,len(tasks),flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
