"""Disentangle geographic correspondence from presentation-specific errors in 1128."""
from pathlib import Path
import sys,os
import numpy as np
import report1128 as r
from report1128 import c,d,read,sha,hx,st,SEED,TEACHERS,ROOT
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1136_pre.md"
def analyze(masks,values,labels,reps=10000):
    n=values.shape[1];m=values.shape[0]
    assert values.shape==(m,n,32) and len(labels)==n
    rng=np.random.default_rng(11362026)
    order=np.arange(n)
    blocks={str(e):order[np.asarray(labels)==e] for e in sorted(set(labels))}
    perms=np.empty((reps,n),int)
    D=np.zeros((n,n))
    for ids in blocks.values():
        D[np.ix_(ids,ids)]=1/len(ids)
        perms[:,ids]=ids[np.argsort(rng.random((reps,len(ids))),axis=1)]
    assert np.allclose(D.sum(0),1) and np.all(np.sort(perms[:10],axis=1)==order)
    within=np.einsum("ij,mjk->mik",D,values,optimize=True)
    def desc(actual,expected,y):
        observed,mean,delta=actual.mean(),expected.mean(),actual-expected
        qt=np.quantile(y,[.025,.975])
        return dict(observed=float(observed),expected=float(mean),excess=float(delta.mean()),
                    by_fit=delta.tolist(),quantiles=qt.tolist(),monte_carlo=float(y.mean()),
                    tail=float((1+np.sum(np.abs(y-mean)>=np.abs(observed-mean)-1e-9))/(1+len(y))))
    out={};allz=[]
    for k,sign in (("M",1),("O",-1)):
        mask=masks[k].reshape(n,32).astype(float)
        assert 0<mask.sum() and np.isin(mask,[0,1]).all()
        w=sign*100*mask/mask.sum()
        actual=(values*w).sum((1,2));expected=(within*w).sum((1,2))
        matrix=w@values.mean(0).T
        assert np.isclose(matrix.trace(),actual.mean())
        assert np.isclose((matrix*D).sum(),expected.mean())
        y=matrix[order[None,:],perms].sum(1)
        out[k]=desc(actual,expected,y)
        out[k]["supported"]=int(((D@mask<1.-1e-9)*mask).sum())
        out[k]["count"]=int(mask.sum())
        out[k]["blocks"]={}
        for name,ids in blocks.items():
            n0=mask[ids].sum()
            out[k]["blocks"][name]=dict(n=int(n0),
              actual=float((values[:,ids]*w[ids]).sum((1,2)).mean()*mask.sum()/n0) if n0 else None,
              expected=float((within[:,ids]*w[ids]).sum((1,2)).mean()*mask.sum()/n0) if n0 else None)
        allz.append((actual,expected,y))
    out["balanced"]=desc(*(np.mean(a,0) for a in zip(*allz)))
    return out
def main(tag):
    assert tag in ("primary","stress")
    source=c.P/"1128"/(tag+".json")
    z=read(source)
    assert z["policy"]==dict(primary="Random",stress="Prefer")[tag]
    assert len(z["students"])==5
    pins=c.pins([HERE,DOC,source,r.HERE,r.f.HERE,Path(st.__file__)])
    assert all(sha(ROOT/k)==v for k,v in z["pins"].items())
    pins.update(z["pins"])
    def read_one(study,m,a):
        return r.matrices(st.check(study,m,SEED,a,pins)["panels"])
    tb={key:read_one(1115,m,"Coin") for key,m in TEACHERS.items()}
    masks=r.strata(tb)["behavior"]
    data=[{k:read_one(1128,m,z["policy"]+k) for k in TEACHERS} for m in z["students"]]
    task,_=d.checked()
    edits=[u["edit"] for u in task["Dual"]]
    assert len(edits)==200 and len(set(edits))==4
    info=z["conditions"]["behavior"]
    report={}
    for metric in ("other_pixel","pixel"):
        v=np.stack([x["M"][metric]-x["O"][metric] for x in data]).reshape(len(data),200,32)
        report[metric]={key:analyze(masks,v,labels) for key,labels in (("edit",edits),("all",[0]*200))}
        for item in report[metric].values():
            for k in ("M","O","balanced"):
                spec=info["results"][metric][k]
                if k!="balanced":
                    spec=spec["own_minus_other"]
                    assert item[k]["count"]==info["counts"][k]["calls"]
                assert np.isclose(spec["mean"],item[k]["observed"])
        print(metric,report[metric]["edit"]["balanced"],flush=True)
    st.export(c.P/"1136"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,source=z["job"],
              students=z["students"],policy=z["policy"],edits=hx(edits),reps=10000,report=report))
def test():
    y=np.zeros((5,20,32));y[:,:10,:]=1;y[:,10:,:]=-1
    masks={"M":y[0]==1,"O":y[0]==-1}
    a=analyze(masks,y,[1]*10+[0]*10,1000)
    assert a["M"]["supported"]==0 and abs(a["balanced"]["excess"])<1e-6
    b=analyze(masks,y,[1]*20,1000)
    assert b["M"]["supported"]==320 and np.isclose(b["balanced"]["excess"],100)
    assert b["balanced"]["tail"]<.01
    print("1136 passed")
if __name__=="__main__":{"main":main,"test":test}[sys.argv[1]](*sys.argv[2:])
