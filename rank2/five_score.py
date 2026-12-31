"""Frozen correctness scoring, resumable by task and slice. No grade access."""
from pathlib import Path
import json
import os
import sys
import numpy as np
from rank2 import five_encode as e, direct_score as d
from rank2.acquire import sha,ROOT

FOLDER = e.OUT/"scores"


def report(tag, task):
    return ROOT/"rank2/evidence"/f"five_{tag}_{task}.json"


def process(tag, task, model=None, first=0, stop=None):
    assert __debug__ and task in e.TASKS
    x, z = e.load(tag, task)
    spec = z["schedule"][task]
    schedule = list(d.batches(np.diff(x["offset"]), d.TOKEN_LIMIT[tag]))
    assert d.hobj(schedule) == spec["schedule"] and len(schedule) == spec["batches"]
    plan = dict(manifest=sha(e.manifest(tag)),code=sha(Path(__file__)),
                direct=sha(Path(d.__file__)), tag=tag,task=task,
                tokens=len(x["tokens"]),rows=len(x["offset"])-1,seed=d.SEED,
                limit=d.TOKEN_LIMIT[tag],block=d.BLOCK,**spec)
    result = d.cached(tag,task,model,first,stop,plan,x,z,schedule,FOLDER/tag/task)
    assert plan["manifest"] == sha(e.manifest(tag)) and plan["direct"] == sha(Path(d.__file__))
    return result


def verified(tag, task):
    s, r = process(tag,task)
    assert r == json.loads(report(tag,task).read_bytes())
    assert r["parity"]["pearson"] >= .98 and s.shape[1:] == (20,2)
    return s


def main(tag,task,*args):
    assert __debug__ and tag in d.MODELS and task in e.TASKS
    if args == ("verify",):
        _, r = process(tag,task)
        name = report(tag,task).name
        d.atomic(Path(os.environ["RANK_PRIVATE"])/name,r)
        print("PASS",name,flush=True)
        return
    assert len(args) in (0,2)
    import torch
    torch.manual_seed(d.SEED)
    with torch.inference_mode():
        z = json.loads(e.manifest(tag).read_bytes())
        assert all(z[k] == v for k,v in e.pins(tag).items())
        process(tag,task,d.model_for(tag,z),*map(int,args))


if __name__=="__main__":
    main(*sys.argv[1:])
