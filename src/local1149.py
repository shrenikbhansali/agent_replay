"""Locality of a single exchange by numeric orientation, edit and user request template."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import os,sys
import numpy as np
import report1107 as r
from report1107 import c,st,maps,read,sha,ROOT,SEED,hx
d=maps.d
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1149_pre.md"
FIELDS=("pixel","other_pixel","copy","valid","geo","display")
VARIANTS=("orientation","mixed","positive","edit","template")
def orient(v):
    a,b=v[:2];assert a!=b
    return "ascending" if a<b else "descending"
def field(item,name):
    if name=="edit":return item["edit"]
    if name=="template":
        form=d.choose(item["key"],"wrap",d.OUTSIDE)
        assert item["user"].startswith(form.split("{}")[0])
        return str(d.OUTSIDE.index(form))
    a,b=item["area"][:2]
    if name=="mixed" and a*b>=0:return None
    if name=="positive" and min(a,b)<=0:return None
    return orient(item["area"])
def pairs(labels,steps):
    return [(i,j) for i,j in combinations(range(len(labels)),2) if labels[i]!=labels[j]
         and labels[i]!=None and labels[j]!=None and (steps is None or steps[i]==steps[j])]
def weights(labels,steps,keys,ix,by_step):
    counts=Counter(steps[i] for i,j in ix) if by_step else {}
    w=np.zeros((len(keys),len(labels)))
    for i,j in ix:
        mass=.5/(len(counts)*counts[steps[i]] if by_step else len(ix))
        for a,b in ((i,j),(j,i)):
            k=keys.index(labels[a])
            w[k,a]+=mass;w[k,b]-=mass
    assert np.allclose(w.sum(0),0) and np.allclose(w.sum(1),0)
    assert np.isclose(np.maximum(0,w).sum(),1)
    return w
def bootstrap(z,blocks):
    # z is learners by test units by agreement/conflict by outcome.
    means=z.sum(1)*100.
    assert np.isfinite(means).all()
    rng=np.random.default_rng(11492026)
    samples=np.zeros((10000,*z.shape[2:]))
    for mask in blocks:
        n=int(mask.sum())
        w=rng.multinomial(n,np.full(n,1/n),size=10000)
        row=z[:,mask].mean(0)
        samples+=(w@row.reshape(n,-1)).reshape(samples.shape)*100
    assert np.all(np.sum(blocks,0)==1)
    lo,hi=np.quantile(samples,[.025,.975],axis=0)
    out={}
    for g,h in enumerate(("M","X")):
        for j,k in enumerate(FIELDS):
            x=means[:,g,j]
            out[k+"_"+h]=dict(mean=st.rounded(x.mean()),by_fit=st.rounded(x),
                     lo=st.rounded(lo[g,j]),hi=st.rounded(hi[g,j]))
    return out
def analyze(train,test,steps,values,name):
    assert values.shape[1:]==(len(train),len(test),2,2,len(FIELDS))
    labels=[field(x,name) for x in train]
    obs=[field(x,name) for x in test]
    keep=np.array([k is not None for k in obs])
    yy=values[:,:,keep]
    obs=np.array([k for k in obs if k is not None]);ix=pairs(labels,steps)
    info=dict(pairs=len(ix),steps=len({steps[i] for i,j in ix}) if steps is not None else None,
         eligible=len({k for i,j in ix for k in (i,j)}),regions=int(keep.sum()),
         train=dict(Counter(x for x in labels if x is not None)),test=dict(Counter(obs)))
    if not ix or not keep.any():return info
    world=name not in ("edit","template")
    keys=["ascending","descending"] if world else sorted(set(obs))
    if world:
        # Align each region to the underlying longitude-first coordinates of that world.
        ix0=np.arange(len(obs));j=(obs=="descending").astype(int)
        yy=np.stack([yy[:,:,ix0,j],yy[:,:,ix0,1-j]],axis=3)
    else:yy=yy.mean(3)
    blocks=[np.ones(len(obs),bool)] if world else [obs==k for k in keys]
    for equiv in (False,True) if steps is not None else (False,):
        w=weights(labels,steps,keys,ix,equiv)
        # Differences per region, with weights chosen so each treatment pair contributes equally.
        z=np.zeros((values.shape[0],len(obs),2,len(FIELDS)))
        detail={}
        for g,k in enumerate(keys):
            mass=np.maximum(0,w[g]).sum()
            if not mass:continue
            sel=blocks[0] if world else blocks[g]
            block=yy[:,:,:,g] if world else yy
            y=np.einsum("t,mtrij->mrij",w[g],block[:,:,sel])
            z[:,sel]+=y/sel.sum()
            detail[k]=dict(weight=float(mass),levels=bootstrap(y/(mass*sel.sum()),[np.ones(int(sel.sum()),bool)]))
        info["step" if equiv else "pair"]=dict(levels=bootstrap(z,blocks),components=detail)
    return info

def panel(m,report,task,pins,mode):
    rows=report["results"][m]["records"];items=[];values=[]
    for j in range(1,39 if mode=="census" else 5):
        arm="P%02d"%j
        body=st.check(1107,m,SEED,arm,pins)
        proof=read(c.dest(1107,m,SEED,arm)/"checked.json")
        for fit in body["fits"]:
            rec=rows[len(values)]
            assert rec["job"]==proof["gpu"] and all(rec[k]==fit[k] for k in ("outputs","case","trained","steps"))
            z=fit["panel"];case=fit["case"]
            assert z["outputs"]==rec["outputs"] and rec["metrics"]==r.metric(z)
            item=task["practice"][case["index"]]
            assert all(item[k]==case[k] for k in ("area","old","new","key","edit"))
            x=np.stack([np.asarray(z["grades"][k],float).reshape(200,2,4) for k in FIELDS],axis=-1)
            a=np.stack([x[:,:,[0,3]].mean(2),x[:,:,[1,2]].mean(2)],axis=2)
            for key in ("pixel","valid","geo","copy","other_pixel","display"):
                field0=key+"_X"
                if field0 in rec["metrics"]:
                    assert np.isclose(a[:,:,1,FIELDS.index(key)].mean()*100,rec["metrics"][field0])
            items.append((item,case["step"]));values.append(a)
    assert len(values)==len(rows)
    return items,np.stack(values)
def main():
    task,_=d.checked()
    files=[c.P/"1107"/(name+".json") for name in ("granite","sample")]
    pins=c.pins([HERE,DOC,r.HERE,d.SCRIPT,d.OUT,Path(st.__file__),Path(maps.__file__),*files])
    z,other=map(read,files)
    assert z["results"]["gr8"]["records"][:24]==other["results"]["gr8"]["records"]
    out={}
    for name,report in zip(("census","sample"),(z,other),strict=True):
        assert report["mode"]==name
        for v,h in report["pins"].items():assert sha(ROOT/v)==h
        pins.update(report["pins"])
        ms=report["models"];assert len(ms)==(1 if name=="census" else 7)
        inputs,arr=zip(*(panel(m,report,task,pins,name) for m in ms))
        assert all(x==inputs[0] for x in inputs)
        train,updates=zip(*inputs[0])
        steps=updates if name=="census" else None
        results={field0:analyze(train,task["Dual"],steps,np.stack(arr),field0) for field0 in VARIANTS}
        if steps is not None:
            assert results["orientation"]["pairs"]==149 and results["orientation"]["steps"]==49
        out[name]=dict(models=ms,report=results)
        print(name,{k:x["pairs"] for k,x in results.items()},flush=True)
    st.export(c.P/"1149/analysis.json",dict(job=os.environ["SLURM_JOB_ID"],pins=pins,panels=out))
def test():
    train=[dict(area=[-2,2],edit="a"),dict(area=[1,-3],edit="b"),dict(area=[1,3],edit="a"),
           dict(area=[3,1],edit="c"),dict(area=[-4,3],edit="a")]
    test=train+train[1:];steps=[1,1,2,2,2]
    raw=np.random.default_rng(1149).integers(2,size=(2,len(train),len(test),2,2,len(FIELDS))).astype(float)
    for name in ("edit","orientation","positive","mixed"):
        r0=analyze(train,test,steps,raw,name)
        vals=[]
        labels=[field(x,name) for x in train]
        for i,j in pairs(labels,steps):
            for a,b in ((i,j),(j,i)):
                vv=[]
                for k,v in enumerate(test):
                    for world in (0,1):
                        item=dict(v,area=v["area"][::(1 if not world else -1)])
                        if field(item,name)==labels[a]:
                            vv.append(raw[:,a,k,world]-raw[:,b,k,world])
                vals.append(np.mean(vv,axis=0))
        x=np.mean(vals,axis=0)*100
        for j,side in enumerate(("M","X")):
            for k,label in enumerate(FIELDS):assert np.allclose(x[:,j,k],r0["pair"]["levels"][label+"_"+side]["by_fit"],atol=1e-5)
    print("synthetic enumeration passed")
if __name__=="__main__":{"main":main,"test":test}[sys.argv[1]]()
