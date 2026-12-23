"""Load only a verified, sealed parent or replay adapter. Cold means zero LoRA delta."""
from pathlib import Path
import cxlearn938 as l
from cxlearn938 import c,ROOT,ap,sha,put,read,hx
import parent938 as parent
import replay939 as replay

def bundle(m,seed,arm):
    if arm=="Cold":return None,[]
    study=938 if arm=="B" else 939
    assert arm=="B" or arm in replay.RULES
    dst=c.dest(study,m,seed,arm)
    proof=read(dst/"checked.json")
    src=c.folder(study,m,seed,arm,proof["gpu"])
    seal=src/"sealed.json"
    assert proof["summary"]==sha(dst/"summary.json")
    assert proof["sealed"]==sha(seal)
    z=read(seal)
    assert (z["job"],z["sig"]["model"],str(z["sig"]["seed"]))==(proof["gpu"],m,str(seed))
    if study==939:assert z["sig"]["rule"]==arm
    weights=src/("parent.safetensors" if study==938 else "adapter.safetensors")
    assert z["hashes"][str(weights.relative_to(ROOT))]==sha(weights)
    assert z["sig"]["files"][str((ROOT/"env"/(m+".json")).relative_to(ROOT))]==sha(ROOT/"env"/(m+".json"))
    return weights,[seal,weights,dst/"checked.json",dst/"summary.json"]

def files(m):
    return [*c.basefiles(m),Path(__file__),Path(l.__file__),Path(parent.__file__),Path(replay.__file__)]

def init(m,seed,folder,weights):
    r=l.init(m,seed,folder)
    if weights is not None:ap.core.loadweights(r,weights)
    else:
        import torch
        bs=[v for k,v in r.net.named_parameters() if "lora_B" in k]
        assert bs and all(not torch.count_nonzero(v).item() for v in bs)
    return r

