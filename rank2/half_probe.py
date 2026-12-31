"""Integer diagnostic for strict comparisons under half credit."""
import os
import json
from pathlib import Path
import numpy as np
import crossfit as c,champion,rank_space
from rank2 import verify_gpqa

def probe():
    verify_gpqa.pinned(c.DATA)
    roster,b=champion.problem(c.DATA,"gpqa","half")
    score=b["p"]
    n,m=len(b["start"]),len(roster)
    assert n==512 and m==13 and b["den"]==5120
    z=score[:,:,None]-score[:,None,:]
    endpoint=np.maximum.reduceat(z,b["start"],axis=0)
    total=endpoint.sum(0)
    summaries=[]
    for i in range(m):
        for j in range(m):
            if i==j:
                continue
            idx=z[:,i,j]==endpoint[b["rows"],i,j]
            parity=np.minimum.reduceat(np.where(idx[:,None],score%2,2),b["start"],axis=0)
            mx=np.maximum.reduceat(np.where(idx[:,None],score%2,-1),b["start"],axis=0)
            summaries.append(dict(winner=i,loser=j,endpoint=int(total[i,j]),min_odd=parity.sum(0).tolist(),
                                   parity_flexible=(mx!=parity).sum(0).tolist()))
    samples={}
    for step in (1,2):
        row,l,h,owner=rank_space.candidates(b,step)
        x=np.zeros((m,n),bool)
        keep=owner>=0
        x[owner[keep],row[keep]]=True
        samples[str(step)]=x.sum(1).tolist()
    report=dict(job=os.environ["SLURM_JOB_ID"],endpoints=sorted(summaries,key=lambda r:r["endpoint"]),
                switches=samples,odd=np.maximum.reduceat(score%2,b["start"],axis=0).sum(0).tolist())
    dst=Path(os.environ["RANK_PRIVATE"])/"half_probe.json"
    with dst.open("x") as f:
        json.dump(report,f,indent=2)
    print("PASS",samples,report["odd"],report["endpoints"][:3])

if __name__=="__main__":
    probe()
