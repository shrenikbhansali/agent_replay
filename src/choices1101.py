"""Exact descriptive finite-population analysis of all ways to keep one example at each of five ties."""
import sys,os,sqlite3,itertools
from pathlib import Path
import numpy as np
import cxstats as st
from cxstats import ROOT,RESULTS
import branch1103 as f
from branch1103 import t,c,hx,read,sha
import report1101 as rep
HERE=Path(__file__).resolve()
LOCK="16932ae79884c49fc1765bf85bb86e164038a8dfb953f04aa2273d188181fd5f"
B=np.array(list(itertools.product((0,1),repeat=5)),int)
N=B.sum(1)
K=np.arange(32)
A=1<<np.arange(4,-1,-1)
assert np.array_equal(B@A,K)
J,H=np.nonzero(np.triu(N[:,None]==N[None,:],k=1))
assert len(J)==110 and np.array_equal(np.bincount(N[J]),[0,10,45,45,10])
terms=np.prod(np.where(B[:,None,:],B[None,:,:]*2-1,1),axis=2)
assert np.array_equal(terms@terms.T,32*np.eye(32))
def tag(j):return format(int(j),"05b")
def stats(y):
    return dict(n=len(y),mean=float(y.mean()),sd=float(y.std()),low=float(y.min()),high=float(y.max()),
         quantiles=np.quantile(y,[.1,.25,.5,.75,.9]).tolist())
def analyze(y):
    assert y.shape==(32,)
    co=terms@y/32
    assert np.allclose(co@terms,y)
    by=np.bincount(N,weights=co**2)
    assert np.isclose(sum(by[1:]),y.var())
    level=np.bincount(N,weights=y)/np.bincount(N)
    shape=dict(variance=float(y.var()),by_order=by[1:].tolist(),count_variance=float(level[N].var()))
    if y.var()>0:
        shape.update(fraction_by_order=(by[1:]/y.var()).tolist(),count_fraction=float(level[N].var()/y.var()))
    pairs={};changes=[];trials=[]
    for i,(u,bit) in enumerate(zip(t.TIES,A,strict=True)):
        low=K[B[:,i]==0];high=low+bit
        d=y[high]-y[low]
        assert np.isclose(d.mean(),2*co[bit])
        weighted=float(np.mean([d[N[low]==q].mean() for q in range(5)]))
        pairs[str(u)]=dict(**stats(d),increase=int(sum(d>0)),decrease=int(sum(d<0)),tied=int(sum(d==0)),
            values=d.tolist(),base=[tag(j) for j in low],shapley=weighted,abs_mean=float(np.abs(d).mean()))
        changes.extend(d)
        trials.extend([[tag(a),tag(b),float(r)] for a,b,r in zip(low,high,d)])
    assert np.isclose(sum(v["shapley"] for v in pairs.values()),y[-1]-y[0])
    d=np.array(changes)
    return dict(scores=y.tolist(),uniform=stats(y),by_count=[stats(y[N==q]) for q in range(6)],
            count=level.tolist(),shape=shape,edits=pairs,all_changes=stats(d),abs_changes=stats(np.abs(d)),
            at_least_ten=int(sum(np.abs(d)>=10)),largest=max(trials,key=lambda t:abs(t[2])),
            best=[tag(j) for j in K[y==y.max()]],worst=[tag(j) for j in K[y==y.min()]])
def sign(x):
    return np.sign(np.where(np.abs(x)<1e-12,0.,x))
def match(y,z):
    sy=sign(y[J]-y[H])
    sx=sign(z[...,J]-z[...,H])
    return sy*sx
def count(score):
    return dict(win=int(np.sum(score>0)),loss=int(np.sum(score<0)),tie=int(np.sum(score==0)),
            concordance=float((1+score.mean())/2))
def rank(y,coef,forecast):
    r=np.array(forecast,float)
    assert np.allclose(r,B@coef)
    scores=match(y,r)
    by={}
    for q in range(1,5):
        idx=K[N==q];pick=idx[sign(r[idx]-r[idx].max())==0]
        best=float(y[idx].max());pred=float(y[pick].mean())
        by[str(q)]=dict(**count(scores[N[J]==q]),uniform=float(y[idx].mean()),best=best,
                 chosen=[tag(i) for i in pick],value=pred,regret=best-pred)
    permutations=np.array(list(itertools.permutations(coef)),float)@B.T
    null=match(y,permutations).sum(-1).astype(int)
    assert len(null)==120 and null[0]==scores.sum()
    return dict(**count(scores),by_count=by,coefficients=coef,at_least=int(sum(null>=null[0])),
                permutations=120,mean_regret=float(np.mean([v["regret"] for v in by.values()]))),null
def test():
    x=analyze(N.astype(float))
    assert x["shape"]["count_fraction"]==1 and np.isclose(x["shape"]["fraction_by_order"][0],1)
    assert x["edits"]["75"]["mean"]==x["edits"]["87"]["shapley"]==1
    y=B@2.**np.arange(5)
    z,n=rank(y,(2.**np.arange(5)).tolist(),y)
    assert z["win"]==110 and z["at_least"]==1 and z["mean_regret"]==0
    z,n=rank(y,[1]*5,N)
    assert z["tie"]==110 and z["at_least"]==120 and z["concordance"]==.5
    assert analyze(np.zeros(32))["uniform"]["mean"]==0.
    assert np.isclose(analyze(terms[3])["shape"]["fraction_by_order"][1],1.)
    print("synthetic enumeration, ordering and interaction checks passed",flush=True)
def main(name="grid",out="choices"):
    test()
    pf=RESULTS/"1103/locked.json"
    assert sha(pf)==LOCK
    frozen=read(pf)
    assert all(sha(ROOT/key)==sig for key,sig in frozen["pins"].items())
    src=RESULTS/"1101"/(name+".json")
    u=read(src);aa=u["arms"]
    assert len(aa)==32 and aa==["Last",*t.MODES[5:],"First"]
    assert u["fits"]==[["gr8","Original"],["phi14","Original"]]
    assert all(sha(ROOT/k)==h for k,h in u["pins"].items())
    pins=c.pins([pf,HERE,t.DOC,f.DOC,t.HERE,f.HERE,rep.HERE,src,ROOT/"notes/1101_grid_pre.md",Path(st.__file__)])
    data={};testdata={};pooled={};nulls={}
    metrics=("pixel_all","pixel_all16","pixel_X","pixel_M","pixel_AB","pixel_BA","valid","other_pixel_X","copy_X")
    for j,(m,order) in enumerate(u["fits"]):
        d={}
        for feat in metrics:
            def score(a):return u["report"][a]["levels"][feat]["by_fit"][j]
            y=np.array([score(a) for a in aa],dtype=float)
            d[feat]=x=analyze(y)
            assert abs(x["uniform"]["mean"]-score("Random"))<1e-5
            for i in t.TIES:assert abs(x["edits"][str(i)]["mean"]-score("Effect"+str(i)))<1e-5
        data[m]=d
        pred=frozen["values"][m]
        assert pred["order"]==order and u["audits"][m+"_"+order]["fixed"]["initial"]==pred["initial"]
        for a in aa:
            assert u["audits"][m+"_"+order]["arms"][a]["locations"]==pred["design"]["pairs"]
        y=np.asarray(d["pixel_all"]["scores"])
        testdata[m]={}
        for key,vals in pred["coefficients"].items():
            result,perms=rank(y,vals,pred["forecasts"][key])
            nulls.setdefault(key,[]).append(perms);testdata[m][key]=result
        print(m,round(d["pixel_all"]["uniform"]["mean"],2),d["pixel_all"]["largest"],testdata[m]["X"]["concordance"])
    for key,(v,w) in nulls.items():
        permutation=np.add.outer(v,w).ravel()
        tot={k:sum(x[key][k] for x in testdata.values()) for k in ("win","loss","tie")}
        assert sum(tot.values())==220
        pooled[key]=dict(**tot,concordance=float((1+permutation[0]/220)/2),
              at_least=int(np.sum(permutation>=permutation[0])),permutations=len(permutation),
              mean_regret=float(np.mean([x[key]["mean_regret"] for x in testdata.values()])))
    win=pooled["X"]["concordance"]
    margin=win-max(pooled[w]["concordance"] for w in ("Rate","Recent"))
    st.export(RESULTS/"1103"/(out+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,
        grid=data,results=testdata,pooled=pooled,primary=dict(concordance=win,advantage=margin,
            passed=bool(win>=.65 and margin>=.05)),tags=[tag(i) for i in K],positions=list(t.TIES)))
if __name__=="__main__":
    if sys.argv[1:]==["test"]:test()
    else:main(*sys.argv[1:])
