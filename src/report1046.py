"""How well does response surprisal predict the outcome of an actual alternate presentation?"""
import sys,os,sqlite3,itertools
from pathlib import Path
import numpy as np
import rank1047 as rank
from rank1047 import meter,c,lit,hx
import report1030 as prior
from report1030 import st,p,data
def auc(x,y):
    x=np.array(x);y=np.array(y,int)
    assert x.shape==y.shape and np.isin(y,[0,1]).all()
    if min(y)==max(y):return None
    delta=x[y==1,None]-x[None,y==0]
    return st.rounded(np.mean((delta>0)+0.5*(delta==0)))
def corr(x,y):
    return st.rounded(np.corrcoef(x,y)[0,1]) if np.std(x)>0 and np.std(y)>0 else None
def audit(m,s,src):
    z=st.check(1046,m,s,"NLL",src)
    tables=st.check(1000,m,s,"Grid",src)["tables"]["Four"]
    true=np.asarray(tables["grades"]).reshape(-1)
    assert len(true)==733*4 and np.isin(true,[0,1]).all()
    rows=z["pairs"];details=z["details"]
    assert len(rows)*2==details["exchange"]["moved"] and len(rows)*4==details["bills"]["n"]
    assert z["model"]==m and z["seed"]==s and z["arm"]=="NLL"
    reps=[q for t in rows for q in t["records"]]
    indices=[q["idx"] for q in reps]
    assert all(i%4 in (0,3) for i in indices)
    assert len(indices)==len(set(i//4 for i in indices)) and true[indices].all()
    alt=np.array([i^1 for i in indices])
    fail=1-true[alt];pair=fail.reshape(-1,2).sum(1)
    features={t:np.array([q["after"][t]-q["before"][t] for q in reps],float)
                for t in ("nll","method","field","other","wrong")}
    features["names"]=features["method"]+features["field"]
    features["shown"]=np.array([q["relevant"] for q in reps])
    scores={k:dict(auc=auc(y,fail),mean=st.rounded(y.mean()),pair_corr=corr(y.reshape(-1,2).sum(1),pair))
                                                 for k,y in features.items()}
    pre=np.array([q["before"]["inexact"] for q in reps])
    post=np.array([q["after"]["inexact"] for q in reps])
    report=dict(n=len(reps),pairs=len(rows),alt_fail=int(fail.sum()),
            counts=np.bincount(pair.astype(int),minlength=3).tolist(),
            discrepancies_observed=int(pre.sum()),discrepancies_traded=int((post!=fail).sum()),
            unresolved=sum(q["unresolved"] for q in reps),
            signals=scores,seconds=z["seconds"],padded=z["padded"],bills=details["bills"])
    picks={a:rank.rank(s,rows,a) for a in rank.ARMS}
    assert not set(picks["Hard"])&set(picks["Easy"])
    for a,b in (("Hard","Easy"),("WithinHard","WithinEasy")):assert len(picks[a])==len(picks[b])
    for a,which in picks.items():
        chosen=np.array(which,dtype=int)
        n=len(chosen)
        summary=dict(n=n,actual_fail=int(pair[chosen].sum()),with_hard=len(set(which)&set(picks["Hard"])),
                     mean_step=st.rounded(np.mean([rows[i]["step"] for i in which])) if n else None,
                     distinct_steps=len(set(rows[i]["step"] for i in which)),pairs=which,
                     total_nll=st.rounded(sum(rows[i]["delta"]["nll"] for i in which)))
        report.setdefault("choices",{})[a]=summary
    print(m,s,len(rows),"failure",sum(fail),scores["nll"],[report["choices"][a]["actual_fail"] for a in ("Hard","Random","Easy")])
    return z,report

def pins():
    return c.pins([Path(__file__),Path(meter.__file__),meter.DOC,Path(lit.__file__),lit.DOC,
                   Path(rank.__file__),rank.DOC,Path(st.__file__),Path(p.__file__),data.OUT/"checked.json"])
def main(tag,ms,ss):
    src=pins();models,seeds=ms.split(","),ss.split(",")
    fits=list(itertools.product(models,seeds))
    assert len(set(fits))==len(fits)>0
    by={m+"_"+s:audit(m,s,src)[1] for m,s in fits}
    st.export(st.RESULTS/"1046"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,by=by))
if __name__=="__main__":main(*sys.argv[1:])

