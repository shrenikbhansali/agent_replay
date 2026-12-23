"""Fixed AA migration exposure across training and direct versus compositional WMS tests."""
import sys,os,sqlite3,itertools
from pathlib import Path
from fractions import Fraction as F
import report1079 as prev
import migrate1086 as task
from report1079 import b,c,p,d,read,sha,hx,st
HERE=Path(__file__).resolve()
def audit(m,s,rule,arms,src):
    original,log,h,raw=prev.artifacts(1067,m,s,"Strong_"+rule,src)
    result={"Prior":original}
    evidence={};same={};support={}
    for a in arms:
        label=rule+"_"+a
        method,k,perm=task.split(label)
        z,r,after,new=prev.artifacts(1086,m,s,label,src)
        assert r["sig"]==task.context(m,s,label)[-1]
        info=z["details"];bill=z["cost"]
        assert info["base"]==original["details"] and info["reference"]==log["steps"]
        assert info["rendered"]==4*info["eligible"] and info["method"]==k
        assert info["order"]==r["steps"] and info["crossed"]==task.plan(k,info["eligible"])
        n=bill["steps"];idx=list(range(n))
        if perm=="Reverse":idx.reverse()
        elif perm=="Rotate":idx=idx[n//2:]+idx[:n//2]
        elif perm!="Identity":idx.sort(key=lambda i:hx(["1079",perm,i]))
        assert idx==info["permutation"] and info["active"]==bill["nonzero"]>=info["distinct"]
        assert n==original["cost"]["steps"] and abs(bill["mass"]-original["cost"]["mass"])<1e-8
        assert info["moved"]>=info["eligible"]>=2
        for t in ("ranking","variants","reference","evidence","physical","units","moved","eligible"):
            assert same.setdefault(t,info[t])==info[t]
        for t in ("n","steps","inp","out"):assert same.setdefault(t,bill[t])==bill[t]
        assert same.setdefault("compute",z["padded"])==z["padded"]
        a0,a1,a2,a3=map(F,info["client"])
        assert a0+a1+a2+a3==F(info["units"])
        if k!="Original":
            assert a0+a1==a0+a2==a1+a3==F(info["units"])/2
            assert same.setdefault("tokens",info["tokens"])==info["tokens"]
        if k not in ("Full","Original"):
            for t in ("active","distinct"):assert support.setdefault(t,info[t])==info[t]
        evidence[a]=dict(adapter=after,details=info,cost=bill,padded=z["padded"],training=z["train"],seconds=z["seconds"],
                         original_adapter=after==h,original_outputs=raw==new)
        result[a]=z
    return result,dict(reference=log["steps"],cost=original["cost"],padded=original["padded"],checks=evidence)
def main(tag,mm,ss,rule,aa):
    agents,seeds,arms=[t.split(",") for t in (mm,ss,aa)]
    assert all(t and len(set(t))==len(t) for t in (agents,seeds,arms))
    groups,ref=d.checked()
    src={**b.pins(),**c.pins([HERE,prev.HERE,task.HERE,task.DOC,task.order.HERE,task.order.DOC,task.old.HERE,task.old.DOC])}
    fits=[];checks={};bins={}
    pairs=[]
    for a in arms:
        method,k,perm=task.split(rule+"_"+a)
        compare="Local"+("_"+perm if perm!="Identity" else "")
        if a!=compare and compare in arms:pairs.append((a,compare))
        if perm=="Identity":pairs.append((a,"Prior"))
    pairs.extend((a,b0) for a,b0 in [("Mix","Cross"),("Full","Mix"),("Local","Original"),("Mix","Original")] if a in arms and b0 in arms)
    for m,s in itertools.product(agents,seeds):
        label=m+"_"+s;fits.append([m,s])
        tables,checks[label]=audit(m,s,rule,arms,src)
        b.evaluate(tables,bins,pairs)
        print(label,[(a,t["details"].get("client")) for a,t in tables.items()],flush=True)
    report=b.summaries(groups,bins)
    st.export(st.RESULTS/"1086"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,
           fits=fits,checks=checks,arms=arms,rule=rule,report=report))
if __name__=="__main__":main(*sys.argv[1:])
