"""HotpotQA exclusion and equal-throughput assignment controls.

Replay the primary forecast and the complete secondary action seal before
allowing any assessment grades. Report only component-level aggregate tests.
"""
import json
import os
from pathlib import Path
import sys

import numpy as np

from rank2 import hotpot_fit as main_fit, solve_decision as d
from rank2.hotpot_fit import p
from rank2.hotpot_stats import Cluster

SEAL=p.PREREG/"rank2_hotpot_secondary.json"
EXCLUDE=("cr","or","ce","oe")
ECHO=("or","cr","oq","oe")
RELATIVES={"o37","olmo7","olmo13","qwen3","zd"}


def pins():
    files=[p.LOCK, p.PREREG/"rank2_recognition.md",p.PREREG/"rank2_echo.md"]
    files+=[p.ROOT/"rank2"/(s+".py") for s in ("hotpot_secondary","solve_decision","recognition","echo")]
    return {str(f.relative_to(p.ROOT)):p.sha(f) for f in files}


def view(data,seq,mode,arm):
    j=p.MODES.index(mode)
    return dict(groups=data["groups"],answers=data["answers"][:,seq,j],
        direct={a:data["direct"][:,:,i] for i,a in enumerate(p.ARMS)},
        scores={a:np.stack([data["scores"][a,t][:,seq,j] for t in p.TAGS],axis=1)
                for a in set(("q",arm))},
        passages=data["e_passages" if arm=="e" else "passages"])


def cost(data,seq,mode,arm,plan):
    kwargs={}
    s=data["stats"]
    for a,key in zip(("q",arm),("q","e")):
        for field,item in (("refs","ref"),("lengths","tokens")):
            kwargs[field+"_"+key]=np.stack([data["cost"][mode+a,t,item][:,seq] for t in p.TAGS],1)
        for field,item in (("input","prompt"),("output","new")):
            kwargs[field+"_"+key]=np.stack([s[t,a,item] for t in p.TAGS],1)
    k="q" if mode=="c" else "r"
    for field,item in (("input","prompt"),("output","new")):
        kwargs["bank_"+field]=np.stack([s[p.SYSTEMS[i],k,item] for i in seq],1)
    return d.recognition.costs(plan,**kwargs)


def grades(raw,seq,cell):
    m=p.MODES.index(cell[0])
    return raw["answers"][:,seq,m],{a:raw["direct"][:,:,i] for i,a in enumerate(p.ARMS)}


def prepare(private):
    train,test,history,(_,trained,_)=private
    assert p.TAGS==d.TAGS
    seq=trained.order
    assert np.array_equal(seq,train["order"]) and np.array_equal(seq,test["order"])
    inverse=np.argsort(seq)
    related=np.array([p.SYSTEMS[i] in RELATIVES for i in seq])
    assert related.sum()==5
    rates=d.reliability(train["groups"],history["answers"][:,seq,:],item=True)
    assert all(x>=y for x,y in zip(rates,rates[1:]))
    report=dict(order=seq.tolist(),rates=[str(x) for x in rates],exclusion={},assignment={},cost={})
    bound,assign={},{}
    for name in dict.fromkeys(EXCLUDE+ECHO):
        mode,arm=name
        data=view(test,seq,mode,arm)
        if name in EXCLUDE:
            picks={w:{k:inverse[v] for k,v in row.items() if k in ("learned","max/q","max/"+arm)}
                   for w,row in trained.picks[mode].items()}
            act=d.proposal(data,picks,arm,p.grade.normalize)
            for w in (4,8):
                for k,key in (("q","q"),("e",arm)):
                    assert np.array_equal(act.picks[w][k],picks[w]["max/"+key])
            report["exclusion"][name]=act.receipt
            report["cost"][name]=cost(test,seq,mode,arm,act)
            bound[name]=act
        if name in ECHO:
            hist=view(train,seq,mode,arm)
            y,yd=grades(history,seq,name)
            obj=d.echo_fit(hist,data,y,yd,arm,p.grade.normalize,rates,item=True,related=related)
            report["assignment"][name]=obj.receipt
            assign[name]=obj
        print("frozen",name,flush=True)
    return report,(test,seq,bound,assign)

def exclude(private,raw,draws=d.DRAWS):
    test,seq,bound,_=private
    cluster=Cluster(test["groups"])
    panels={}
    for name,act in bound.items():
        panels[name]={}
        for metric,graded in raw.items():
            y,col=grades(graded,seq,name)
            binary=metric=="em"
            v=d.recognition.values(act,y,col["q"],col[name[1]],binary=binary)
            if binary:
                for w in ("4/","8/"):
                    for suffix in [""]+[":"+t for t in p.TAGS]:
                        assert np.array_equal(v[w+"nonmatch"+suffix],v[w+"nonmatch_both_wrong"+suffix])
                        # Signed gap to a repositioning oracle with both independent
                        # solves also eligible. Every successful EM has one class.
                        hit=(v[w+"solve_e"+suffix]+v[w+"solve_q"+suffix])>0
                        if suffix:
                            assert np.all(v[w+"e-augmented_upper"+suffix]<=v[w+"nonmatch"+suffix])
                            assert np.all(v[w+"nonmatch_e"+suffix][hit]==0)
            keys=("/nonmatch:", "/e-upper:", "/e_marked:", "/eligible:", "/e-solve_e:")
            stats=cluster.stats({k:x for k,x in v.items() if ":" not in k or any(s in k for s in keys)})
            resample={k:x for k,x in v.items() if k in stats and
                      any(s in k for s in ("/nonmatch","/e-upper","/e-augmented_upper"))}
            for k,interval in cluster.interval(resample,draws,seed=d.EXCLUDE).items():
                stats[k]["resampled"]=interval
            result=panels[name][metric]=dict(stats=stats,
                conditional={str(w):d.recognition.conditional(v,w) for w in (4,8)},
                by_judge={t:{str(w):d.recognition.conditional(v,w,tag=t) for w in (4,8)} for t in p.TAGS})
            if binary:
                result["joint"]=d.recognition.compatibility(v,8)
    test=panels["cr"]["em"]["stats"]["8/nonmatch"]
    return dict(panels=panels,draws=draws,seed=d.EXCLUDE,primary="cr/em/8/nonmatch",
                passed=bool(test["ci"][0]>0 and test["se"]>0),point_one=bool(test["mean"]>=.01))


def corroborate(private,raw,draws=d.DRAWS):
    test,seq,_,assign=private
    reports={}
    for name,act in assign.items():
        y,yd=grades(raw["em"],seq,name)
        reports[name]=d.echo.analyze(act,yd[name[1]],y,draws=draws,seed=d.ECHO)
        print("quota",name,reports[name]["metrics"]["quota/gain"],flush=True)
    cluster=reports["or"]["cluster"]
    t=cluster["quota/gain"]
    decision=bool(cluster["slack"] and not cluster["kink"] and t is not None
                  and t["se"]>1.e-14 and t["lower"]>0)
    gain=reports["or"]["metrics"]["quota/gain"]["point"]
    return dict(panels=reports,draws=draws,seed=d.ECHO,primary="or/quota/gain",
                passed=decision,point_half=bool(gain>=.005))


def main(mode):
    assert __debug__ and mode in ("fit","assess","echo")
    job=os.environ["SLURM_JOB_ID"]
    f=SEAL if mode=="fit" else p.DIR/("hotpot_secondary_"+mode+".json")
    target=Path(os.environ["RANK_PRIVATE"])/f.name
    assert not target.exists() and not f.exists()
    hashes=pins()
    forecast,_,primary=main_fit.replay()
    assert forecast==hashes[str(p.LOCK.relative_to(p.ROOT))]
    report,secondary=prepare(primary)
    frozen=dict(pins=hashes,forecast=forecast,**report)
    if mode=="fit":
        assert not p.ASSESS.exists()
        record=dict(job=job,**frozen)
    else:
        digest=p.sha(SEAL)
        z=json.loads(SEAL.read_bytes())
        assert z==dict(job=z["job"],**frozen) and z["job"].isdigit()
        assert p.sha(SEAL)==digest and pins()==hashes
        print("PASS sealed actions",digest,flush=True)
        scores=p.grades(secondary[0],False)
        method=exclude if mode=="assess" else corroborate
        record=dict(job=job,pins=hashes,seal=digest,forecast=forecast,
                    **method(secondary,scores))
        assert p.sha(SEAL)==digest
    assert pins()==hashes and hashes[str(p.LOCK.relative_to(p.ROOT))]==p.sha(p.LOCK)
    p.gen.atomic(target,record)
    assert record==json.loads(target.read_bytes())
    print("PASS",f.name,p.sha(target),flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
