"""Pre-outcome forecasts, grade-free certificates and action commitments for SQuAD."""
import os
import json
import math
from itertools import combinations,product
from statistics import NormalDist
import numpy as np
from rank2 import span_panel as m, span_route as r
from rank2.decision import save


def _one(arm):
    """A stronger finite action field. New choices on eligible questions only."""
    ev=arm["events"]
    options=[]
    eligible=ev["eligible"]
    # For each unordered pair the two directions can only choose these four
    # readers on a three-class item. On other rows both always use the fallback.
    for j,k in combinations(r.TAGS,2):
        f,b=[r.PAIRS.index(pair) for pair in ((j,k),(k,j))]
        assert np.array_equal(ev["first"][eligible,f],ev["review"][eligible,b])
        assert np.array_equal(ev["first"][eligible,b],ev["review"][eligible,f])
        cells=[]
        for action,i in (("first",f),("first",b),("new",f),("new",b)):
            ids=np.column_stack([np.where(eligible,ev[action][:,i],ev["chosen"][:,h]) for h in (f,b)])
            cells.append(ids)
        options.append(cells)
    for choices in product(range(4),repeat=3):
        choices_id="pair_"+"".join(map(str,choices))
        ids=np.column_stack([cols[i] for cols,i in zip(options,choices)])
        arm["policies"][choices_id]=r._probability(ids)


def supplement(p):
    return {k:v for k,v in p.items() if k not in {"B","C"}}


def candidates(p):
    return {k:v for k,v in supplement(p).items() if not k.startswith("pair_")}


def fallback(field,labels,mask,groups):
    getter,keys=r._selected(field,labels,mask,groups)
    mix={"fixed_RRRRRR":r.SCALE}
    a,b=r._fraction(getter,keys,mix)
    return {k:dict(upper=a/b,lp=None,fraction=[a,b],scale=r.SCALE,mixture=mix) for k in ("branch","all")}


def cost_side(p,seq,previous=None):
    bank=r.routes(seq,p.labels,p.scores,p.lengths,p.groups,p.history,refs=p.refs)
    report={}
    mask=p.full & ~p.history
    for arm,d in bank.items():
        _one(d)
        public={k:d[k] for k in ("diagnostics","cost")}
        public["actions"]={k:m.digest(v[~p.history]) for k,v in d["policies"].items()}
        public["ceilings"]={}
        # The larger field contains the original plus 64 unordered-pair policies.
        for group,get in (("registered",candidates),("extended",supplement)):
            comp=get(d["policies"])
            if previous is None:
                try:
                    cert=r.ceiling(comp,p.labels,mask,p.groups)
                except (RuntimeError,ImportError) as ex:
                    print("ceiling fallback",arm,group,type(ex).__name__,flush=True)
                    cert=fallback(comp,p.labels,mask,p.groups)
            else:
                cert=previous[arm]["ceilings"][group]
            assert r.verify_ceiling(comp,p.labels,mask,p.groups,cert)
            for k in cert.values():
                assert all(key!="gate" and key in comp for key in k["mixture"])
                assert all(type(n)==int and n>0 for n in k["mixture"].values())
                assert sum(k["mixture"].values())==r.SCALE
            public["ceilings"][group]=cert
        report[arm]=public
    return report,bank


def historical(p,y,primary,seq):
    fit=p.history
    keys=p.groups[fit]
    all_rows=np.where(fit)[0]
    forecast={k:np.empty(len(keys)) for k in m.TARGETS}
    fitted=m.contrasts(m.paid(y,primary,seq,fit))
    filled=np.zeros(len(y),int)
    for group in np.unique(keys):
        test=keys==group
        s=m.sorted_ids(m.fractions(y[~test],keys[~test]))
        ix=all_rows[test]
        act=m.direct(p.labels[ix],m.selected(p.scores,ix),s)
        payoff=m.contrasts(m.paid(y[test],act,s))
        for k in forecast:
            forecast[k][test]=payoff[k]
        filled[test]+=1
    assert np.all(filled==1)
    norm=NormalDist()
    z=norm.inv_cdf(.95)
    result={}
    for name in m.SETS:
        mask=p.subset(name)
        ids=mask[fit]
        n=len(set(p.groups[mask & ~fit]))
        result[name]={}
        for k,v in forecast.items():
            fold=100*m.group_values(v[ids],keys[ids])
            train=100*m.group_values(fitted[k][ids],keys[ids])
            se=float(train.std(ddof=1))/math.sqrt(n)
            result[name][k]=dict(train=float(train.mean()),cv=float(fold.mean()),zero=0.,
                                 sd=float(train.std(ddof=1)),se=se,
                                 mde90=(z+norm.inv_cdf(.9))*se,
                                 power_one=norm.cdf(1./se-z) if se else None)
    return result


def prepare(p,history,previous=None):
    y=history["em"]
    seq,picks,aux,beta,best=m.train(p,y)
    mus=m.fractions(y,p.groups[p.history])
    pred=historical(p,y,picks,seq)
    actions={str(k):{name:m.digest(v[~p.history]) for name,v in {**picks[k],**aux[k]}.items()}
             for k in m.WIDTHS}
    side,routes=cost_side(p,seq,previous)
    # Confirm that the four-call controls share the exact original priority.
    for arm,data in routes.items():
        for tag in m.TAGS:
            v=data["policies"]["raw4_"+tag]
            assert np.array_equal(v.argmax(1),picks[4][arm+":"+tag])
        assert np.array_equal(data["policies"]["A"].argmax(1),picks[10]["plurality"])
    z=dict(metadata=p.metadata(), systems=list(m.stage.SYSTEMS), order=seq.tolist(),history_em=list(map(str,mus)),
           forecast=pred,priorities=best,slopes=beta,actions=actions,routing=side,
           digests={k:m.digest(v) for k,v in history.items()})
    return z,(seq,picks,aux,routes)


def locked():
    assert __debug__
    before=m.sha(m.LOCK)
    lock=json.loads(m.LOCK.read_bytes())
    assert lock["job"].isdigit() and lock["pins"]==m.pins()
    p=m.open_scores()
    history=m.history(p)
    z,parts=prepare(p,history,lock["report"]["routing"])
    assert z==lock["report"] and before==m.sha(m.LOCK)
    assert lock["pins"]==m.pins()
    return before,p,history,parts,lock["report"]


def main():
    directory=m.enroll.private()
    paths=m.pins()
    assert not m.LOCK.exists()
    p=m.open_scores()
    assert paths==m.pins()
    y=m.history(p)
    z,_=prepare(p,y)
    assert paths==m.pins()
    save(directory/m.LOCK.name,dict(job=os.environ["SLURM_JOB_ID"],pins=paths,report=z))
    print("PASS",z["metadata"],z["forecast"]["full"],flush=True)


if __name__=="__main__":
    main()
