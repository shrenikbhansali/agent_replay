"""Matched tokenizer sensitivity on every changed Mistral solver input only."""
import json,os,sys
from pathlib import Path
import numpy as np
from rank2 import hotpot_generate as g,hotpot_regex as audit
from rank2.hotpot_generate import inp as h,sha,m,atomic

TAG=audit.TAG
MANIFEST=m.PUBLIC/audit.NAME


def prepare():
    old,meta,z=h.load(TAG)
    check=json.loads(MANIFEST.read_bytes())
    assert check["code"]==sha(Path(audit.__file__)) and check["source"]==sha(h.path(TAG))
    f=h.e.BASE/check["job"]/"fixed.npz"
    assert sha(f)==check["fixed_file"] and meta["backend"]==check["native"]
    with np.load(f,allow_pickle=False) as bank:
        fixed=dict(bank)
    assert h.describe(TAG,fixed,meta,z["spec"]["n"])==check["spec"]
    selected=[]
    for i in range(z["spec"]["prompts"]):
        a,b=[x["tokens"][x["offset"][i]:x["offset"][i+1]] for x in (old,fixed)]
        if not np.array_equal(a,b):
            selected.append(i)
    assert len(selected)==sum(check["changed"].values())==154
    length=np.maximum(np.diff(old["offset"]),np.diff(fixed["offset"]))
    ids=sorted(selected,key=lambda i:(-int(length[i]),i))
    _,cap=h.limits(TAG)
    batch=[]
    while ids:
        k=min(48,cap//(int(length[ids[0]])+h.MAX_NEW))
        assert k>0
        batch.append(ids[:k])
        ids=ids[k:]
    return old,fixed,meta,check,batch


def run():
    import torch
    u,w,meta,check,batches=prepare()
    root=h.e.BASE/os.environ["SLURM_JOB_ID"]
    root.mkdir(mode=0o700)
    cols=[]
    with torch.inference_mode():
        model,cfg=g.fetch_model(TAG,meta)
        for data in (u,w):
            vals=np.vstack([g.generate(model,cfg,meta,data,b) for b in batches])
            g.valid(sum(batches,[]),vals,meta)
            cols.append(vals)
    np.savez(root/"pairs.npz",ids=sum(batches,[]),old=cols[0],fixed=cols[1],code=sha(Path(__file__)),
             scorer=sha(Path(g.__file__)),audit=sha(MANIFEST))
    print("PASS",len(cols[0]),flush=True)


def verify(job):
    assert job.isdigit()
    u,w,meta,check,batches=prepare()
    src=h.e.BASE/job/"pairs.npz"
    tok,conf=m.template(TAG)
    assert conf==meta
    fixed,config=h.lm.tokenizer(TAG)
    assert check["fixed"]==config["backend"]
    with np.load(src,allow_pickle=False) as bank:
        assert bank["code"].item()==sha(Path(__file__)) and bank["audit"].item()==sha(MANIFEST)
        assert bank["scorer"].item()==sha(Path(g.__file__))
        ids=bank["ids"]
        assert ids.tolist()==sum(batches,[])
        for k in ("old","fixed"):
            g.valid(ids,bank[k],meta)
        a=g.decode(tok,bank["old"])
        b=g.decode(fixed,bank["fixed"])
    target=os.environ["SLURM_JOB_ID"]
    home=h.e.BASE/target
    atomic(home/"pairs.json",dict(ids=ids.tolist(),old=a,fixed=b))
    same=np.array(a)==np.array(b)
    n=check["spec"]["n"]
    records={}
    for j,k in enumerate(h.modes(TAG)):
        use=ids//n==j
        assert int(use.sum())==check["changed"][k]
        records[k]=dict(changed=int(use.sum()),different=int(np.sum(~same[use])))
    print("PASS",records)
    atomic(home/"hotpot_regex_generation.json",dict(job=target,source=job,file=sha(src),bank=sha(home/"pairs.json"),
          code=sha(Path(__file__)),audit=sha(MANIFEST),records=records))


if __name__=="__main__":
    if len(sys.argv)==1:run()
    else:verify(sys.argv[1])
