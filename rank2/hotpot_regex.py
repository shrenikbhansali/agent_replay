"""Compare the two Mistral tokenizer backends on actual prompts before any decoding."""
import json,os
from pathlib import Path
import numpy as np
from rank2 import hotpot_inputs as h
from rank2.hotpot_inputs import m,lm,sha,atomic

TAG="ms24"
NAME="hotpot_regex.json"


def main():
    z,meta,rec=h.load(TAG)
    model=m.verify(TAG)
    _,panel=h.source()
    tok,actual=lm.tokenizer(TAG)
    assert actual==json.loads(lm.manifest(TAG).read_bytes())["tokenizer"]
    assert actual["template"]==model["meta"]["fixed_template"]
    new=h.encode(TAG,tok,list(h.prompts(TAG,panel)),rec["spec"]["cap"])
    spec=h.describe(TAG,new,meta,len(panel["indices"]))
    changed=[]
    for i in range(spec["prompts"]):
        a,b=[x["tokens"][x["offset"][i]:x["offset"][i+1]] for x in (z,new)]
        changed.append(not np.array_equal(a,b))
    groups=np.asarray(changed).reshape(len(h.modes(TAG)),-1)
    result={k:int(v.sum()) for k,v in zip(h.modes(TAG),groups)}
    job=os.environ["SLURM_JOB_ID"]
    out=dict(job=job,code=sha(Path(__file__)),source=sha(h.path(TAG)),native=meta["backend"],
             fixed=actual["backend"],template=actual["template"],spec=spec,changed=result)
    dest=h.e.BASE/job
    if any(changed):
        file=dest/"fixed.npz"
        np.savez(file,**new)
        out["fixed_file"]=sha(file)
    else:
        assert spec==rec["spec"]
    atomic(dest/NAME,out)
    print("PASS",result,flush=True)


if __name__=="__main__":
    main()
