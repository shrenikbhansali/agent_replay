"""Authenticated joins, without outcomes unless grades is explicitly called."""
import json
from pathlib import Path

import numpy as np

from rank2 import hotpot_generate as gen, hotpot_score as hs, hotpot_grade as grade
from rank2 import hotpot_regex_run as rr
from rank2.hotpot_generate import inp, m, ROOT, sha, hobj

DIR=m.PUBLIC
BASE=hs.BASE
PREREG=ROOT/"prereg"
LOCK=PREREG/"rank2_hotpot_forecast.json"
SCHEDULE=PREREG/"rank2_hotpot_schedule.json"
REGEX=DIR/"hotpot_regex_generation.json"
ASSESS=DIR/"hotpot_assessment.json"
TAGS=tuple(hs.e.TAGS)
SYSTEMS=tuple(hs.e.SYSTEMS)
MODES="co"
ARMS="qre"
SEED=2026123243


def pins():
    assert __debug__ and TAGS==("ms24","o332","q314") and len(SYSTEMS)==8
    fs=[SCHEDULE,REGEX,rr.MANIFEST,hs.e.enroll.MANIFEST]
    fs+=[PREREG/("rank2_hotpot_"+s+".md") for s in
         ("design","enrollment","generation","scoring","trial")]
    for tag in SYSTEMS+TAGS:
        fs.extend([gen.report(tag),inp.path(tag),m.path(tag)])
    for tag in TAGS:
        fs.extend([hs.e.target(tag),hs.report(tag)])
    modules=("hotpot_models hotpot_stage hotpot_enroll hotpot_generate hotpot_inputs "
             "hotpot_encode hotpot_schedule hotpot_score hotpot_grade hotpot_regex hotpot_regex_run "
             "hotpot_panel hotpot_decision hotpot_calibrate hotpot_coord hotpot_joint hotpot_law "
             "hotpot_stats hotpot_envelope check_hotpot hotpot_diagnostics hotpot_fit hotpot_assess veto_nq helm_controls direct_score infer")
    fs+=[ROOT/"rank2"/(name+".py") for name in modules.split()]
    return {str(p.relative_to(ROOT)):sha(p) for p in fs}


def generation(tag,n):
    panel,proof=gen.read(tag)
    x,meta,plan,blocks,native,folder=gen.setup(tag)
    assert proof["plan"]==plan and plan["spec"]["n"]==n
    assert {p.name for p in folder.glob("*.npz")}==set(proof["files"])
    for k,v in proof["files"].items():
        assert sha(folder/k)==v
    parity=proof["parity"]
    assert parity["n"]>=24 and parity["first"]>=.85*parity["n"] and parity["text"]>=.60*parity["n"]
    out=np.full((len(x["raw"]),gen.MAX_NEW),-2,dtype="<i4")
    key=hobj(plan)
    for name,batches in gen.names(blocks,native):
        if name=="native.npz":
            continue
        ids=sum(batches,[])
        assert np.all(out[ids]==-2)
        out[ids]=gen.load(folder/name,ids,key,meta)[0]
    assert inp.lm.sig(out)==proof["result"]
    end=gen.valid(range(len(out)),out,meta)
    cutoff=~np.isin(out,meta["eos"]).any(1)
    lengths=np.diff(x["offset"])
    stats={}
    for j,k in enumerate(inp.modes(tag)):
        sl=slice(j*n,(j+1)*n)
        assert int(cutoff[sl].sum())==proof["measures"][k]["reached_limit"]
        assert int(end[sl].sum())==proof["measures"][k]["generated"]
        assert np.array_equal(x["raw"][sl],lengths[sl])
        stats[k]=dict(prompt=lengths[sl],new=end[sl],cutoff=cutoff[sl],
                      empty=np.array([a=="" for a in panel[k]]),
                      multiline=np.array(["\n" in a for a in panel[k]]))
    return panel,stats


def paired(mistral,n):
    z=json.loads(REGEX.read_bytes())
    saved=BASE/z["job"]/"pairs.json"
    assert z["bank"]==sha(saved) and z["file"]==sha(BASE/z["source"]/"pairs.npz")
    assert z["code"]==sha(Path(rr.__file__)) and z["audit"]==sha(rr.MANIFEST)
    d=json.loads(saved.read_bytes())
    ids=np.asarray(d["ids"])
    assert ids.shape==(154,) and len(set(ids))==154 and ids.min()>=0 and ids.max()<3*n
    assert rr.TAG=="ms24" and inp.modes(rr.TAG)==ARMS
    pairs=np.repeat(mistral.T.reshape(-1,1),2,axis=1)
    pairs[ids,0]=d["old"]
    pairs[ids,1]=d["fixed"]
    mask=np.zeros(3*n,dtype=bool)
    mask[ids]=True
    for i,k in enumerate(ARMS):
        sl=slice(n*i,n*(i+1))
        assert z["records"][k]==dict(changed=int(mask[sl].sum()),
             different=int((pairs[sl,0]!=pairs[sl,1]).sum()))
    return pairs.reshape(3,n,2).transpose(1,0,2),mask.reshape(3,n).T


def read():
    enrollment,u=hs.e.enroll.read()
    n=enrollment["eligible"]
    assert n==7400 and sum(u["select"])==2491
    plan=json.loads(SCHEDULE.read_bytes())["plans"]
    hits=np.array([len(set(r)&set(e)) for r,e in zip(u["r_index"],u["e_index"])])
    assert np.array_equal(hits==2,np.asarray(u["r"])==np.asarray(u["e"]))
    answers=np.empty((n,8,2),dtype=object)
    direct=np.empty((n,3,3),dtype=object)
    stats,scores,cost={}, {}, {}
    for j,t in enumerate(SYSTEMS+TAGS):
        panel,bank=generation(t,n)
        print("reader",t,len(bank),flush=True)
        for k,d in bank.items():
            for key,v in d.items():
                stats[t,k,key]=v
        if j<8:
            answers[:,j,:]=np.array([panel[k] for k in "qr"],dtype=object).T
        else:
            direct[:,j-8,:]=np.array([panel[k] for k in ARMS],dtype=object).T
    pairs,changed=paired(direct[:,TAGS.index("ms24"),:],n)
    for t in TAGS:
        vals=hs.verified(t)
        proof=json.loads(hs.report(t).read_bytes())
        assert proof["plan"]==plan[t] and set(vals)==set(hs.e.SUITES)
        assert all(d["parity"]["pearson"]>=.98 and d["clipped"]==0 for d in proof["cells"].values())
        with np.load(hs.e.HOME/t/"all.npz",allow_pickle=False) as src:
            ref=src["ref"]
        for k,sl in hs.e.rows({"ref":ref},n).items():
            cost[k,t,"ref"]=ref[sl]
            cost[k,t,"tokens"]=vals[k][1]
        for arm in ARMS:
            scores[arm,t]=np.stack([vals[k+arm][0] for k in MODES],axis=2)
            assert scores[arm,t].shape==(n,8,2) and np.isfinite(scores[arm,t]).all()
        assert np.array_equal(scores["r",t][hits==2],scores["e",t][hits==2])
    side=np.array(u["select"])
    d=dict(answers=answers,direct=direct,pairs=pairs,changed=changed,hits=hits,
           indices=np.array(u["indices"]),groups=np.array(u["groups"]),
           passages=np.array(u["r"],dtype=object),e_passages=np.array(u["e"],dtype=object),
           types=np.array(u["types"]),
           extra=np.array(u["extra_distractor_links"]),near=np.array(u["near"]),
           stats=stats,scores=scores,cost=cost)
    train,test=take(d,side),take(d,~side)
    assert not set(train["groups"])&set(test["groups"])
    return train,test


def take(d,ix):
    return {k:({key:a[ix] for key,a in v.items()} if isinstance(v,dict) else v[ix])
            for k,v in d.items() if k!="order"}


def grades(d,history):
    """Never write individual decisions or outcomes to a public artifact."""
    assert type(history) is bool and (history or LOCK.is_file())
    n=len(d["groups"])
    names=["answers","direct","pairs"]
    x=np.concatenate([d[k].reshape(n,-1) for k in names],axis=1)
    assert x.shape==(n,31)
    raw=grade.grades(d["indices"].tolist(),x.tolist(),history=history)
    result={}
    for metric,y in raw.items():
        assert y.shape==x.shape and np.all((y>=0)&(y<=1))
        if metric=="em":
            assert np.all((y==0)|(y==1))
        out=result[metric]={k:a.reshape(d[k].shape) for k,a in zip(names,np.split(y,[16,25],axis=1))}
        unchanged=~d["changed"]
        expected=out["direct"][:,TAGS.index("ms24")]
        assert np.array_equal(out["pairs"][unchanged],np.repeat(expected[unchanged,None],2,axis=1))
    return result
