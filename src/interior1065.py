"""Independent check of near-edge dots and list of interior tiles used in future experiments."""
import itertools,collections,json,os
from pathlib import Path
import geogrid1065 as g
from map1065 import ROOT,source,sha,swap,encode,WMS
CENSUS="7e351f9c13b540c1a1f512f6224628cbfb7a39cdd9407259c688bd9d01e7ee7c"
NOTE=ROOT/"notes/1065_edges.md"
HERE=Path(__file__).resolve()
OUT=ROOT/"results/program/1065/interior.json"
def pins():
    assert sha(g.RESULT)==CENSUS
    return {**g.deps(),**{str(f.relative_to(ROOT)):sha(f) for f in (NOTE,HERE,g.RESULT)}}
def inspect0():
    q=json.loads(g.RESULT.read_bytes())
    assert q["config"]==g.digest(g.maptext().encode()) and q["pins"]==g.deps()
    u=q["counts"];assert u["points"]==4987 and u["alias"]==10 and u["miss_tile"]==12
    assert u["empty"]+u["single"]+u["dual"]==len(q["rows"])==4005
    idx=g.index(source())
    return q,idx
def margin(m,area):
    a,b,c,d=area
    return min((min(x-a,y-b,c-x,d-y) for _,x,y in m),default=2)
def candidate(t,idx):
    i,j=t["ij"];pairs=[(i,j),(j,i)]
    return t["label"]!="empty" and t["clean"] and min(margin(idx[k],g.box(*k)) for k in pairs)>=.02
def project(mask,t,area):
    import numpy as np
    side=mask.shape[0]
    rows,cols=np.nonzero(mask)
    n,x,y=t
    a,b,c,d=area
    i=(x-a)*side/2
    j=(d-y)*side/2
    found=bool(((abs(cols-int(i))<=3)&(abs(rows-int(j))<=3)).any())
    sep=min(i,j,side-i,side-j)
    return found,sep
def compute():
    q,idx=inspect0();server=WMS()
    stats={};support=collections.defaultdict(list);lost=[]
    for side in (128,256,96):
        counts=collections.Counter()
        for t in q["rows"]:
            i,j=t["ij"]
            if t["label"]=="empty":continue
            usable=candidate(t,idx)
            if side==96 and not usable:continue
            for tile,ij in zip(t["tiles"],[(i,j),(j,i)]):
                box=g.box(*ij)
                image,mask=server.run(0,box,side,side)
                if side==128:assert image["pixels"]==tile["pixels"]
                if side==96:assert image["foreground"]==tile["tiny"]
                places=idx[ij];count=0
                for pt in places:
                    found,sep=project(mask,pt,box)
                    count+=found
                    near=sep<0.5
                    counts["N"]+=1;counts["near"]+=int(near)
                    if not found:
                        counts["missing"]+=1;counts["far_miss"]+=int(not near)
                        lost.append([side,t["name"],pt[0],sep])
                    if usable:counts["interior"]+=1;counts["interior_miss"]+=int(not found)
                if side==128:assert count==tile["found"]
                if usable:assert count==len(places) and bool(places)==bool(image["foreground"])
            if side==96:
                b=g.box(i,j)
                assert usable
                if not t["tiles"][0]["members"]:b=swap(b)
                support[t["label"]].append([t["name"],b])
        stats[side]=counts;print(side,counts,flush=True)
    assert stats[128]["missing"]==68
    print("eligible",{k:len(v) for k,v in support.items()},flush=True)
    g.write(OUT,dict(pins=pins(),job=os.environ["SLURM_JOB_ID"],stats=stats,support=support,missing=lost))
    print("sealed",sha(OUT),flush=True)
def checked():
    q,idx=inspect0();d=json.loads(OUT.read_bytes());assert d["pins"]==pins()
    assert all(t["interior_miss"]==0 for t in d["stats"].values())
    lookup={t["name"]:t for t in q["rows"] if candidate(t,idx)}
    assert len(lookup)==sum(len(v) for v in d["support"].values())
    for kind,lst in d["support"].items():
        for name,b in lst:
            t=lookup.pop(name)
            assert t["label"]==kind
            expected=g.box(*t["ij"])
            assert tuple(b)==(expected if t["tiles"][0]["members"] else swap(expected))
    assert not lookup
    return d["support"]
if __name__=="__main__":compute()
