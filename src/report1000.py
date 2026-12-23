"""Decompose post-verification agreement without treating four outcomes as independent."""
import sys,os
from pathlib import Path
import numpy as np
import dialog942 as data
import cxstats as st
import cxpanel as p

def extract(z):
    a,b,c,d=np.array(z["grades"],float).T
    assert all(len(x)==733 for x in (a,b,c,d))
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
    assert sum(z["patterns"].values())==733
    ratios=dict(share=same,share_i=paired,lost=delta,failed_credit=fail,
                margin_menu_H=a+b,margin_demo_H=a+c,moved=abs(delta),either=both*N)
    return measures,ratios,N

def main(tag,ms,ss):
    b=data.verified()
    xs=b["wave1"];clusters=[x["dialogue"] for x in xs]
    assert len(set(clusters))==320
    fits=[];meta={};variables=[];ratios=[];denom=[]
    pins={str(f.relative_to(st.ROOT)):st.sha(f) for f in (Path(__file__),Path(st.__file__),Path(p.__file__),
                     data.OUT/"checked.json",st.ROOT/"notes/1000_pre.md")}
    for m in ms.split(","):
        for s in ss.split(","):
            assert [m,s] not in fits
            fits.append([m,s])
            z=st.check(1000,m,s,"Grid",pins)
            assert z["model"]==m and z["seed"]==s
            v,r,n=extract(z["tables"]["Four"])
            by={}
            for mode,t in z["tables"].items():
                by[mode]={k:x for k,x in t.items() if k!="grades"}
                if mode!="Four":
                    assert t["accepted"]==t["covered"] and abs(t["removed"])<1e-7
                    v["accept_"+mode]=np.array(t["grades"]).sum(1)
            meta[m+"_"+s]=dict(previous=z["old"],tables=by,seconds=z["seconds"],peak=z["peak"])
            variables.append(v);ratios.append(r);denom.append(n)
            print(m,s,by["Four"]["by_view"],by["Four"]["share"],by["Four"]["share_i"],z["old"],flush=True)
    mask=np.ones(len(xs),bool)
    estimates=p.batch(clusters,mask,p.combine(variables),seed=10002026)
    boot=st.Paired(clusters,mask,seed=10002026)
    numerator=p.combine(ratios)
    den=np.stack(denom)
    ratio={k:boot.ratio(a,den) for k,a in numerator.items()}
    for name,q in ratio.items():
        q["by_fit"]=st.rounded(100*numerator[name].sum(1)/den.sum(1))
    print({k:v["mean"] for k,v in ratio.items()},flush=True)
    st.export(st.RESULTS/"1000"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,fits=fits,meta=meta,
        call_weighted=estimates,success_weighted=ratio))
if __name__=="__main__":main(*sys.argv[1:])
