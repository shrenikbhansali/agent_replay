"""Paired historical records, solves and verdicts on a shared ordinal column axis."""
import json
from pathlib import Path

import numpy as np

from rank2 import solve_generate as new, solve_nq_grade as ng
from rank2 import nq_calibrate as nq, span_calibrate as sq, span_panel as sp
from rank2.solve_inputs import SIZES,ARMS,TAGS,sha,ROOT,hobj,m

DIR=m.PUBLIC
REG=ROOT/"prereg"
PRIMARY={"nq":"quasi_exact_match","span":"em","hotpot":"em"}
NQ_CHECK=DIR/"check_solve_nq.json"


def _read(path):
    return json.loads(path.read_bytes())


def _bank(task):
    source,ids=new.inp.original(task)
    n=SIZES[task]
    direct,uncut={},np.ones(n,bool)
    for t in TAGS:
        panel,proof=new.read(task,t)
        x,_,z=new.inp.load(task,t)
        assert z["source"]==hobj(source) and z["order"]==hobj(ids["indices"])
        assert proof["parity"]["first"]>=21 and proof["parity"]["text"]>=15
        direct[t]=panel
        uncut&=(x["raw"].reshape(3,n)<=z["spec"]["cap"]).all(0)
    solutions={a:np.array([direct[t][a] for t in TAGS],object).T for a in ARMS}
    return solutions,uncut,np.asarray(ids["select"]),np.array(ids["indices"])


def _ordered(seq,acts):
    """Map every original column ID into its position in the historical priority."""
    assert np.array_equal(np.sort(seq),np.arange(len(seq)))
    inverse=np.argsort(seq)
    out={}
    for k in (4,len(seq)):
        part=acts[k]
        row={"learned":inverse[part["learned"]]}
        for rule in ("full","max"):
            for a in ARMS:
                row[rule+"/"+a]=np.column_stack([inverse[part[f"{rule}/{a}/{t}"]] for t in TAGS])
        assert all(ids.min()>=0 and ids.max()<k for ids in row.values())
        out[k]=row
    return out


def _span():
    assert _read(DIR/"check_span_calibrate.json")["pass"] is True
    digest,lock,panel,acts,y=sq._sealed(sp,REG/sq.SEAL)
    assert digest==_read(DIR/sq.OUT)["seal"]
    seq=np.array(lock["fit"]["order"])
    train=sp.history(panel)
    def side(history,grades):
        rows=panel.responses(history)
        keep=panel.side(history)
        lengths=[panel.lengths[t][a][keep] for t in TAGS for a in ARMS]
        return dict(groups=panel.groups[keep],mask=panel.full[keep],rows=rows,
            answers=np.asarray([r.answers for r in rows],object)[:,seq],
            scores={a:np.stack([panel.scores[t][a][keep][:,seq] for t in TAGS],1) for a in ARMS},
            passages=np.array([r.context for r in rows],object),
            uncut=np.logical_and.reduce([(x<=8192).all(1) for x in lengths]),
            grades={k:v[:,seq] for k,v in grades.items()})
    return side(True,train),side(False,y),_ordered(seq,acts),seq


def _nq():
    check=_read(NQ_CHECK)
    assert check["code"]==sha(Path(ng.__file__))
    rec=check["record"]
    assert rec["rows"]==1000 and rec["models"]==31
    assert all(t["mismatches"]==0 and t["checked"]==31000 for g in rec["views"].values()
               for t in g["metrics"].values())
    archive=_read(DIR/"nq_calibrate.json")
    assert archive["pins"]==nq.pins()
    a,b,digest,lock=nq.p.assess()
    assert digest==rec["forecast"] and sha(nq.bc.MAIN)==rec["assessment"]
    x,z=nq.aligned(a,b)
    seq,acts=nq.fit(x,a.y["c"],z,nq.p.DIRECT)
    assert seq.tolist()==lock["selection"]["c"]["order"]
    assert archive["actions"]=={str(k):{key:nq.token(v) for key,v in t.items()} for k,t in acts.items()}
    # Conservative common support: all historical score banks under CQ and CE,
    # B for every direct judge, and all three generation views in _bank.
    _,ids=nq.bc.stage.enrollment()
    bag=np.ones(SIZES["nq"],bool)
    for tag in TAGS:
        scores,proof=nq.bc.score.process(tag)
        assert proof==_read(nq.bc.score.report(tag))
        bag&=(scores["b"][1]<=8192).all(1)
    def side(d,data,hist):
        use=np.asarray(ids["select"])==hist
        assert np.array_equal(d.index,np.asarray(ids["indices"])[use])
        return dict(groups=d.groups,mask=np.ones(len(d.index),bool),index=d.index,
            answers=np.asarray(d.answers["c"],object)[:,seq],
            scores={ar:np.stack([data.scores[ar+"/"+t][:,seq] for t in TAGS],1) for ar in ARMS},
            passages=np.asarray(d.passage["e"],object),uncut=d.fits["cq"]&d.fits["ce"]&bag[use],
            grades={k:v[:,seq] for k,v in d.grades["c"].items()})
    return side(a,x,True),side(b,z,False),_ordered(seq,acts),seq


def read(task):
    assert task in SIZES
    direct,uncut,side,idx=_bank(task)
    train,test,acts,seq=_nq() if task=="nq" else _span()
    assert not set(train["groups"])&set(test["groups"])
    for d,keep in ((train,side),(test,~side)):
        if task=="nq":
            assert np.array_equal(d["index"],idx[keep])
        d["uncut"] &= uncut[keep]
        d["direct"]={a:m[keep] for a,m in direct.items()}
        assert d["answers"].shape==(int(keep.sum()),len(seq))
        assert all(v.shape==d["answers"].shape for v in d["grades"].values())
        assert d["uncut"].shape==d["mask"].shape==(int(keep.sum()),)
        assert all(x.shape==(int(keep.sum()),len(TAGS),len(seq)) for x in d["scores"].values())
    for k,row in acts.items():
        for arm in ARMS:
            assert np.array_equal(row["max/"+arm],test["scores"][arm][:,:,:k].argmax(2))
    return train,test,acts,seq


def grade_direct(task,side):
    """Grade a single authorized view matched to the claimed original roster."""
    n=len(side["groups"])
    values=np.column_stack([side["direct"][k] for k in ARMS])
    assert values.shape==(n,9)
    if task=="nq":
        graded=ng.grades(side["index"].tolist(),values.tolist())
    else:
        rows=side["rows"]
        refs=sp.grade._references(sp.grade._request(rows))
        both=np.array([[sp.metric.score(a,refs[r.id]) for a in part]
                       for r,part in zip(rows,values,strict=True)])
        assert both.shape==(n,9,2)
        graded=dict(em=both[:,:,0],f1=both[:,:,1])
    assert set(graded)==set(side["grades"])
    return {metric:dict(zip(ARMS,np.split(y,3,axis=1))) for metric,y in graded.items()}


def verify(task):
    """Replay previously published choices, without calling grade_direct."""
    train,test,acts,order=read(task)
    assert set(acts)=={4,len(order)}
    for side in train,test:
        assert all(v.shape==(len(side["groups"]),3) for v in side["direct"].values())
    print("PASS",task,len(train["groups"]),len(test["groups"]),int(test["mask"].sum()),
          int(test["uncut"].sum()),[int(i) for i in order])


if __name__=="__main__":
    import sys
    verify(sys.argv[1])
