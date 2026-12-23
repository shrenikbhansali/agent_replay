"""New successful transitions from earlier policies under identical offers."""
import sys,os
from pathlib import Path
import numpy as np
import dialog942 as data
import cxstats as st
import cxpanel as p

def extract(z):
    a,b,c,d=np.array(z["grades"],float).T
    assert all(len(x)==305 for x in (a,b,c,d))
    N=a+b+c+d
    denom=np.where(N>0,N,1.)
    same=a+d
    paired=((a+b)*(a+c)+(c+d)*(b+d))/denom
    delta=same-paired
    assert np.allclose(2*(a*d-b*c)/denom,delta)
    fail=((a+b)*(a+c)*(1-a)+(a+b)*(b+d)*(1-b)+(c+d)*(a+c)*(1-c)+(c+d)*(b+d)*(1-d))/denom
    assert abs(delta.sum()-z["removed"])<1e-5 and abs(fail.sum()-z["failed_credit"])<1e-5
    assert z["accepted"]==int(N.sum()) and z["covered"]==int((N>0).sum())
    assert abs(paired.sum()-z["diagonal_i"])<1e-5
    both=(a+b>0)&(a+c>0)&(c+d>0)&(b+d>0)
    measures=dict(HH=a,HA=b,AH=c,AA=d,average=N/4,match=same/2,cross=(N-same)/2,
        match_advantage=same-N/2,HH_HA=a-b,AA_AH=d-c,any=(N>0),all=(N==4),both=both,
        changed=(abs(delta)>1e-8),reduce=(delta>1e-8),increase=(delta< -1e-8))
    assert sum(z["patterns"].values())==305
    ratios=dict(share=same,share_i=paired,lost=delta,failed_credit=fail,
                margin_menu_H=a+b,margin_demo_H=a+c,moved=abs(delta),either=both*N)
    return measures,ratios,N

def ratio(a,b,o):
    assert a.shape==b.shape and np.all(b.sum(1)>0)
    x,y=(o.w@(z.mean(0)@o.group) for z in (a,b))
    assert y.min()>0
    return (100*a.sum()/b.sum(),100*a.sum(1)/b.sum(1),100*x/y)

def report(v):
    x,y,z=v
    return dict(mean=st.rounded(x),by_fit=st.rounded(y),lo=st.rounded(np.quantile(z,.025)),hi=st.rounded(np.quantile(z,.975)))
def main(tag,ms,ss,aa):
    b=data.verified();xs=b["wave2"]
    clusters=[x["dialogue"] for x in xs]
    assert len(xs)==305 and len(set(clusters))==130
    mask=np.ones(len(xs),bool);boot=st.Paired(clusters,mask,seed=10102026)
    arms=aa.split(",");fits=[];cost={};counts={}
    assert len(set(arms))==len(arms)
    source={str(f.relative_to(st.ROOT)):st.sha(f) for f in (Path(__file__),Path(st.__file__),Path(p.__file__),
         data.OUT/"checked.json",st.ROOT/"notes/1010_pre.md")}
    collected={a:[] for a in arms}
    for m in ms.split(","):
        for s in ss.split(","):
            assert [m,s] not in fits
            fits.append([m,s]);key=m+"_"+s;cost[key]={};counts[key]={};sig=None
            for a in arms:
                z=st.check(1010,m,s,a,source)
                assert (z["model"],z["seed"],z["arm"])==(m,s,a)
                if sig is None:sig=z["details"]
                assert sig==z["details"]
                t=z["table"];v,r,n=extract(t)
                assert t["observed"]==1220
                collected[a].append(({k:np.asarray(x,float) for k,x in v.items()},r,n))
                counts[key][a]={n:v for n,v in t.items() if n not in ("grades","inputs","outputs")}
                cost[key][a]={**{k:t[k] for k in ("inputs","outputs")},**{k:z[k] for k in ("seconds","peak")}}
    vals={};ratios={};out={}
    for a in arms:
        vals[a]=p.combine([y[0] for y in collected[a]])
        nr=p.combine([y[1] for y in collected[a]])
        denom=np.stack([y[2] for y in collected[a]])
        ratios[a]={k:ratio(x,denom,boot) for k,x in nr.items()}
    for a,l in (("I","T"),("T","B"),("I","B"),("U","T"),("U","I"),("U","B"),("Switch","T"),("Switch","I")):
        if a not in arms or l not in arms:continue
        vals[a+"-"+l]={k:y-vals[l][k] for k,y in vals[a].items()}
        ratios[a+"-"+l]={k:tuple(h-g for h,g in zip(v,ratios[l][k])) for k,v in ratios[a].items()}
    for a,x in vals.items():
        out[a]=dict(call=p.batch(clusters,mask,x,seed=10102026),success={k:report(v) for k,v in ratios[a].items()})
        print(a,{k:out[a]["call"]["levels"][k]["mean"] for k in ("match","cross","all","any")},out[a]["success"]["lost"]["mean"],flush=True)
    st.export(st.RESULTS/"1010"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=source,fits=fits,arms=arms,
      report=out,cost=cost,counts=counts))
if __name__=="__main__":main(*sys.argv[1:])
