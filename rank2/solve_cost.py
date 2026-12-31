"""Assess actual lengths of cached direct generations and distinct verdict inputs."""
import numpy as np
from rank2 import solve_archive as a, solve_generate as g
from rank2 import recognition
from rank2.solve_decision import weights


def solver(task,tag):
    x,meta,plan,blocks,native,folder=g.setup(task,tag)
    _,proof=g.read(task,tag)
    key=g.hobj(plan)
    full=np.full((plan["spec"]["prompts"],g.MAX_NEW),-2,dtype="<i4")
    for name,batches in g.gen.names(blocks,native):
        if name=="native.npz":
            continue
        ids=sum(batches,[])
        full[ids]=g.gen.load(folder/name,ids,key,meta)[0]
    assert proof["result"]==g.inp.hi.lm.sig(full)
    end=g.gen.valid(range(len(full)),full,meta)
    capped=~np.isin(full,meta["eos"]).any(1)
    n=plan["spec"]["n"]
    out={}
    for j,k in enumerate(a.ARMS):
        sl=slice(j*n,(j+1)*n)
        assert proof["measures"][k]["generated"]==int(end[sl].sum())
        assert proof["measures"][k]["reached_limit"]==int(capped[sl].sum())
        out["input",k]=np.diff(x["offset"])[sl]
        out["output",k]=end[sl]
        out["cap",k]=capped[sl]
    return out


def data(task,seq):
    engine=a.nq.p.enc if task=="nq" else a.sp.encoded
    source=a.nq.p.e if task=="nq" else a.sp.enroll
    _,ids=source.enrollment()
    active=~np.asarray(ids["select"])
    result={}
    cap={}
    for tag in a.TAGS:
        x,_=engine.read(tag)
        index=engine.rows(x,len(active))
        direct=solver(task,tag)
        for arm in ("q","e"):
            sl=index["c"+arm if task=="nq" else arm]
            for key,column in (("refs","ref"),("lengths","raw")):
                result.setdefault(key+"_"+arm,[]).append(x[column][sl][active][:,seq])
            for key in ("input","output"):
                result.setdefault(key+"_"+arm,[]).append(direct[key,arm][active])
        for key in ("input","output","cap"):
            for arm in a.ARMS:
                cap.setdefault(key+"_"+arm,[]).append(direct[key,arm][active])
    return [{k:np.stack(v,1) for k,v in bank.items()} for bank in (result,cap)]


def account(inputs,eligible,groups,plans):
    w=weights(groups[eligible])
    x,records=inputs
    view={k:v[eligible] for k,v in x.items()}
    report=recognition.costs(plans,weights=w,**view)
    return dict(ranking=report,
        direct={tag:{k:float(w@v[eligible,j]) for k,v in records.items()}
                for j,tag in enumerate(a.TAGS)})
