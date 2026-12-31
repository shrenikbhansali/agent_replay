"""Open SQuAD assessment after exact replay. Keep paired article contrasts."""
import json
from pathlib import Path
import os
import numpy as np
from scipy.stats import t
from rank2 import span_panel as m, span_fit as fit, span_route as r
from rank2.decision import save


class Intervals:
    def __init__(self,groups,draws=m.DRAWS):
        self.groups=groups
        n=len(np.unique(groups))
        assert n>=2
        self.n=n
        self.c,self.u=t.ppf([.975,.95],n-1)
        self.w=np.random.default_rng(m.SEED).exponential(size=(draws,n))
        self.w/=self.w.sum(1)[:,None]

    def summarize(self,values,full=True):
        X=np.column_stack(list(values.values()))
        assert np.isfinite(X).all() and len(X)==len(self.groups)
        g=100*m.group_values(X,self.groups)
        mu=g.mean(0)
        se=g.std(0,ddof=1)/np.sqrt(self.n)
        out={}
        for i,k in enumerate(values):
            out[k]=dict(point=float(mu[i]),se=float(se[i]),lower=float(mu[i]-self.c*se[i]),
                        upper=float(mu[i]+self.c*se[i]),low05=float(mu[i]-self.u*se[i]))
        if full:
            ix=list(values)
            pooled=100*X.mean(0)
            delete=(self.n*mu[None,:]-g)/(self.n-1)
            for start in range(0,len(ix),96):
                end=min(start+96,len(ix))
                boot=self.w@g[:,start:end]
                limits=np.quantile(boot,[.025,.975],axis=0)
                for i in range(start,end):
                    out[ix[i]].update(weighted=limits[:,i-start].tolist(),pooled=float(pooled[i]),
                                      delete=[float(delete[:,i].min()),float(delete[:,i].max())])
        return out


def decisions(primary):
    outcome={}
    allowed=True
    for name,keys in (("level",("eq10","eb10")),("interaction",("ieq","ieb")),("admission",("de",))):
        point=all(primary[k]["low05"]>0 for k in keys)
        passed=point and allowed
        strong=passed and all(primary[k]["point"]>=1 and primary[k]["delete"][0]>0 for k in keys)
        outcome[name]=dict(tested=allowed,positive=point,passed=passed,substantial=strong)
        allowed=passed
    return outcome


def movement(y,labels,picks,seq,mask):
    """Common denominator for grade gains and losses per hundred questions."""
    x=np.arange(len(y))
    out={}
    oracle_s=y[:,seq[:4]].max(1)
    oracle_a=y.max(1)
    out["new_coverage"]=oracle_a-oracle_s
    for key,left,right in (("eq10",(10,"q"),(10,"e")),("eb10",(10,"b"),(10,"e")),
                           ("dq",(4,"q"),(10,"q")),("de",(4,"e"),(10,"e")),("db",(4,"b"),(10,"b"))):
        def winners(which):
            k,arm=which
            return np.stack([picks[k][arm+":"+tag][mask] for tag in m.TAGS],1)
        a,b=winners(left),winners(right)
        i=x[:,None]
        before=y[i,a]
        after=y[i,b]
        change=labels[i,a]!=labels[i,b]
        good=after>before
        bad=after<before
        assert not np.any((good|bad) & ~change)
        stats=dict(switch=a!=b, label_change=change,corrected=good,damaged=bad,
                   same_grade_change=change & (after==before))
        if left[0]==4:
            covered=(oracle_s>0)[:,None]
            stats.update(new=good & ~covered,repair=good & covered)
        for name,indicator in stats.items():
            out[key+"/"+name]=indicator.mean(1)
    return out


def grade_panel(p,values,subset,metric,seq,picks,aux,which,draws=m.DRAWS):
    # values is already restricted to this subset of assessment rows.
    t=Intervals(p.groups[which],draws)
    paid=m.paid(values,picks,seq,which,aux)
    stats={str(width)+"/"+key:v for width,x in paid.items() for key,v in x.items()}
    main=m.contrasts(paid)
    stats.update(main)
    for suffix in ["_offset","_ties","_best","_random"]+[":"+tag for tag in m.TAGS]:
        stats.update({k+suffix:v for k,v in m.contrasts(paid,suffix).items()})
    for k in m.WIDTHS:
        d=paid[k]
        for rival in ("h","plurality","e_offset","e_best","e_ties","oracle"):
            stats[f"{k}/e-{rival}"]=d["e"]-d[rival]
        stats[f"{k}/plurality-h"]=d["plurality"]-d["h"]
    if metric=="em":
        moves=movement(values,p.labels[which],picks,seq,which)
        for k in ("eq10","eb10","dq","db","de"):
            assert np.max(abs(main[k]-(moves[k+"/corrected"]-moves[k+"/damaged"])))<1.e-12
        stats.update({"events/"+k:v for k,v in moves.items()})
    report=t.summarize(stats)
    return dict(n=int(which.sum()),groups=t.n,metric=metric,subset=subset,
                primary={k:report[k] for k in m.TARGETS},all=report)


def routing_field(ev,probabilities,labels,grades,which,groups,ceilings):
    """Grade a gate and every fixed competitor. Never resample a chosen winner as fixed."""
    use=np.flatnonzero(which)
    t0=Intervals(groups[which],128)
    y=grades
    assert y.shape==labels[which].shape
    def value(prob):
        return np.einsum("ij,ij->i",y,prob[which])
    choices={k:value(p) for k,p in probabilities.items()}
    gate=choices["gate"]
    i=np.arange(len(use))[:,None]
    admissible=ev["eligible"][use]
    assert np.array_equal(admissible,ev["classes"][use]>=3)
    old=y[i,ev["first"][use]]
    endpoint=y[i,ev["chosen"][use]]
    assert np.max(abs(endpoint.mean(1)-gate))<1.e-12
    fixed=tuple(r.FIXED)
    cond=tuple(r.CONDITIONED)
    competitive=tuple(k for k in fit.candidates(probabilities) if k not in ("gate","review","admit","keep"))
    extra=tuple(k for k in competitive if k not in fixed and k not in cond)
    assert len(fixed)==729 and len(cond)==8 and len(extra)==14
    ordered=tuple(k for k in probabilities if k.startswith("pair_"))
    assert len(ordered)==64
    controls=dict(branch=fixed,allocation=fixed+cond,operational=competitive,
                  order_optimized=ordered,all=competitive+ordered)
    rivals=tuple(dict.fromkeys(competitive+ordered))
    diffs=t0.summarize({k:gate-choices[k] for k in rivals},False)
    result={}
    for name,keys in controls.items():
        tight=min(keys,key=lambda k:diffs[k]["low05"])
        worst=min(keys,key=lambda k:diffs[k]["point"])
        bound=diffs[tight]["low05"]
        result[name]=dict(count=len(keys),lower_limit=bound,passes=bound>0,half_point=bound>.5,
                          smallest_lower=tight,smallest_point=worst,contrast=diffs[worst],
                          limiting_contrast=diffs[tight])
    assert result["order_optimized"]["contrast"]["point"]<=result["branch"]["contrast"]["point"]+1.e-10
    if ceilings is not None:
        for name,spec,kind in (("branch","registered","branch"),("operational","registered","all"),
                               ("all","extended","all")):
            assert result[name]["contrast"]["point"]<=100*ceilings[spec][kind]["upper"]+1.e-8
    extra_rows={k:v for k,v in choices.items() if k not in fixed and k not in ordered}
    rates={"admit":ev["admit"][use], "review":~ev["admit"][use]}
    rows={"eligible":admissible}
    for k,v in rates.items():
        acted=admissible[:,None]&v
        for z,x in (("rate",acted),("repair",acted&(endpoint>old)),
                    ("damage",acted&(endpoint<old)),("net",acted*(endpoint-old))):
            rows[k+"/"+z]=x.mean(1)
    witness=ev["review"][use]
    challenger=ev["new"][use]
    lab=labels[which]
    diff=lab[i,witness]!=lab[i,challenger]
    rows["different"]=diff.mean(1)
    rows["any_difference"]=diff.any(1)
    effects={"gate_"+k:gate-z for k,z in extra_rows.items() if k!="gate"}
    assert np.max(abs(rows["review/net"]+rows["admit/net"]-(gate-old.mean(1))))<1.e-12
    conditional={}
    for label,mask in [("eligible",admissible),("any_disagreement",diff.any(1))]:
        g=groups[which][mask]
        if len(set(g))>=2:
            subset=Intervals(g,128)
            conditional[label]=dict(n=int(mask.sum()),groups=subset.n,
                 estimates=subset.summarize({k:choices[k][mask] for k in ("gate","review","admit","A")},False))
    return dict(n=len(y),groups=t0.n,families=result,events=t0.summarize(rows,False),
                policies=t0.summarize(extra_rows,False),effects=t0.summarize(effects,False),
                conditional=conditional)


def analyze(p,y,parts,forecast,draws=m.DRAWS):
    seq,picks,aux,routes=parts
    summaries={}
    for subset in m.SETS:
        eligible=p.subset(subset)
        which=(~p.history)&eligible
        ix=eligible[~p.history]
        z={}
        for metric in m.GRADES:
            observed=y[metric][ix]
            panel=grade_panel(p,observed,subset,metric,seq,picks,aux,which,draws)
            if metric=="em":
                panel["prediction"]={}
                for key,val in panel["primary"].items():
                    pr=forecast["forecast"][subset][key]
                    panel["prediction"][key]=dict(estimate=val["point"],prior=pr,
                        errors={n:val["point"]-pr[n] for n in ("train","cv","zero")})
            panel["route"]={}
            for a in m.ARMS:
                bank=routes[a]
                cert=forecast["routing"][a]["ceilings"] if subset=="full" else None
                route=routing_field(bank["events"],bank["policies"],p.labels,observed,which,p.groups,cert)
                assert abs(route["policies"]["A"]["point"]-panel["all"]["10/plurality"]["point"])<1.e-9
                assert abs(route["policies"]["raw4"]["point"]-panel["all"]["4/"+a]["point"])<1.e-9
                panel["route"][a]=route
            z[metric]=panel
        summaries[subset]=z
    return summaries


def main():
    directory=m.enroll.private()
    paths=m.pins()
    before,p,_,parts,forecast=fit.locked()
    assert paths==m.pins()
    # First assessment reference access follows exact lock reproduction.
    y=m.grade.grades(p.responses(False))
    m.validate_grades(p.labels[~p.history],y)
    report=analyze(p,y,parts,forecast)
    main=report["full"]["em"]
    result=dict(job=os.environ["SLURM_JOB_ID"],pins=paths,forecast=before,seed=m.SEED,draws=m.DRAWS,
                digests={k:m.digest(v) for k,v in y.items()},panels=report,tests=decisions(main["primary"]))
    assert paths==m.pins() and before==m.sha(m.LOCK)
    save(directory/m.ASSESS.name,result)
    print("PASS",result["tests"],main["primary"])


if __name__=="__main__":
    main()
