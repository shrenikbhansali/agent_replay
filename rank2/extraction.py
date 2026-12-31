"""Paired agreement screen and private extracted judge inputs for the five locked tasks."""
import json
import os
from pathlib import Path
import numpy as np
from rank2 import admission_five as study, identity_rbench as rb
from rank2 import rbench_bank as bank, discrimination as d, five_encode as full
from rank2.decision import save

ROOT,sha=bank.ROOT,bank.sha
PLAN=ROOT/"prereg/rank2_extraction.md"
REPORT=ROOT/"rank2/evidence/extraction.json"


def pins():
    paths=[Path(__file__),Path(rb.__file__),Path(bank.__file__),PLAN,bank.BANK,bank.EVID,full.PLAN]
    return dict(**study.provenance(),**{str(p.resolve().relative_to(ROOT)):sha(p) for p in paths})


def extract(task,pred):
    assert isinstance(pred,str) and task in full.TASKS
    if not pred.strip() or (task=="korbench" and pred=="NULL"):
        return ""
    return pred


def labels(rows):
    """Integer labels local to a single item. Zero means no extraction."""
    def group(row):
        idx={"":0}
        return [idx.setdefault(k,len(idx)) for k in row]
    return np.asarray([group(row) for row in rows],dtype=int)


def index(task,a,b):
    z=bank.check_manifest()
    r=z["suites"][task]
    assert r["systems"]==a.systems==b.systems
    idx,g,_=rb.ids(z,task)
    splits=[]
    for side,t in [("select",a),("assess",b)]:
        i=np.array([j for j,x in enumerate(g) if rb.part(x)==side])
        assert [rb.hid(task+"/"+str(idx[j])) for j in i]==t.ids.tolist()
        assert ["rbench:"+g[j] for j in i]==t.groups.tolist()
        splits.append(i)
    assert np.array_equal(np.sort(np.concatenate(splits)),np.arange(len(idx)))
    return z,idx,splits


def prepare(task,a,b,dest):
    z,idx,sides=index(task,a,b)
    raw=bank.load(task,a.systems)
    src=bank.BASE/z["job"]/(task+".jsonl")
    assert sha(src)==z["suites"][task]["sha"]
    short,original=[],[]
    with dest.open("x") as target,src.open() as lines:
        for j,line in enumerate(lines):
            q,v=json.loads(line)
            u=[x[idx[j]] for x in raw]
            assert all(x["prompt"]==q for x in u) and v==[bank.solution(x,task) for x in u]
            answer=[extract(task,x["prediction"]) for x in u]
            assert len(answer)==20
            target.write(json.dumps([q,answer],ensure_ascii=False)+"\n")
            short.append(answer)
            original.append(v)
    assert len(short)==len(idx)
    return describe(short,original,sides)


def describe(short,original,sides):
    x=labels(short)
    old=labels(original)
    sl=np.array([[len(s) for s in row] for row in short])
    ol=np.array([[len(s) for s in row] for row in original])
    equal=sum(s==t for a,b in zip(short,original) for s,t in zip(a,b))
    assert sl.shape==ol.shape==x.shape==old.shape and np.array_equal(x==0,sl==0)
    info=dict(rows=len(x),slots=x.size,distinct_within=sum(len(set(row)) for row in x),
              missing=int((x==0).sum()),longer128=int((sl>128).sum()),same=int(equal),
              chars=int(sl.sum()),full_chars=int(ol.sum()),max=int(sl.max()))
    return info,[(x[i],old[i],sl[i],ol[i]) for i in sides]


def masks(x,v,chars,y,mu):
    i,j=np.triu_indices(x.shape[1],1)
    delta=mu[i]-mu[j]
    shared=(x[:,i]==x[:,j])&(x[:,i]!=0)
    grade=y[:,i]==y[:,j]
    eligible=shared&(np.abs(delta)>1.e-12)
    tests=dict(all=eligible,distinct=eligible&(v[:,i]!=v[:,j]),equal=eligible&grade,
               short=eligible&(chars[:,i]<=128))
    meta=dict(shared=int(shared.sum()),discordant=int((shared&~grade).sum()),
              discordant_questions=int(np.any(shared&~grade,axis=1).sum()))
    return i,j,np.sign(delta),tests,meta


def estimates(view,take,value):
    """Compute all conditional means with the original weights and draws."""
    n=take.sum(1)
    if n.sum()==0:
        return None
    a=np.einsum("ik,ikj->ij",take,value)/np.maximum(n[:,None],1)
    z=d.reduce(view,np.column_stack((n>0,a)))
    assert np.all(z[:,0]>0)
    return z[:,1:]/z[:,:1]


def metric(a,b,arrays,base):
    x,v,chars,original=arrays
    i,j,sgn,tests,meta=masks(x,v,chars,b.y,a.w@a.y)
    source=np.dstack((b.scores,original.astype(float)))
    delta=np.sign(source[:,i,:]-source[:,j,:])*sgn[None,:,None]
    credit=.5*(1+delta)
    view=base.view(b,b.w)
    details={}
    vals={}
    for key,take in tests.items():
        out=estimates(view,take,credit)
        info=dict(pairs=int(take.sum()),questions=int(take.any(1).sum()),
                  groups=len(set(b.groups[take.any(1)])))
        details[key]=info
        if out is None:
            continue
        res=dict(zip(list(b.judges)+["length"],out.T))
        res["mean"]=out[:,:-1].mean(1)
        info["stats"]=d.summarize(res)
        vals.update({key+"/"+k:v for k,v in res.items()})
    return dict(**meta,filters=details),vals


def main():
    assert __debug__
    proof=pins()
    dest=Path(os.environ["RANK_PRIVATE"])
    tables,_,_,base=study.data()
    reports={}
    values=[]
    for task in full.TASKS:
        a,b=tables[task]
        path=dest/(task+".jsonl")
        info,(first,last)=prepare(task,a,b,path)
        history=masks(*first[:3],a.y,a.w@a.y)[-1]
        test,v=metric(a,b,last,base)
        reports[task]=dict(**info,history=history,assessment=test,sha=sha(path))
        print(task,history,test["discordant"],test["filters"]["all"],flush=True)
        values.append(v)
    keys=sorted(set.intersection(*(set(v) for v in values)))
    pooled=d.summarize(d.mean([{k:v[k] for k in keys} for v in values]))
    adequate=all(r["assessment"]["filters"]["all"]["questions"]>=30 for r in reports.values())
    advance=adequate and pooled["all/mean"]["ci"][1]>55
    assert proof==pins()
    out=dict(job=os.environ["SLURM_JOB_ID"],pins=proof,panels=reports,summary=pooled,
             seed=study.ex.SEED,draws=study.ex.DRAWS,advance=advance)
    save(dest/REPORT.name,out)
    print("PASS",pooled.get("all/mean"),advance,flush=True)


if __name__=="__main__":
    main()
