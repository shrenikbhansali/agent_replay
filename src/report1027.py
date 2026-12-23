"""Matched comparisons within an evidence budget and against full first-round replay."""
import os,sys,sqlite3,itertools
from pathlib import Path
import numpy as np
import budget1027 as u
import report974 as ref
from report974 import st,p,data
def group(a):
    if a=="B":return 974
    if a=="Switch":return 1012
    return 1001 if "_" not in a else 1027

def metrics(z,a):
    cols=["D"]+[prefix+k for k in "XC" for prefix in ("","valid","aligned","method")]
    raw=ref.metrics(z) if group(a)!=1027 else z["grades"]
    data={k:np.array(raw[k],float) for k in cols}
    assert all(t.shape==(730,) and np.isin(t,[0,1]).all() for t in data.values())
    return dict(**data,XC=data["X"]*data["C"],XCD=data["X"]*data["C"]*data["D"],
         gap=data["C"]-data["X"],binding=data["alignedX"]-data["X"])

def match(a,k,z,v):
    if a=="B" or k=="B":return
    if group(a)!=1027 or group(k)!=1027:return
    d,q=z["details"],v["details"]
    assert d["eval_hash"]==q["eval_hash"] and d["version"]==q["version"]
    n,t,mode,_=u.design(a);m,w,mode2,_=u.design(k)
    if mode!=mode2 or n!=m:return
    assert all(q[key]==d[key] for key in ("targets","common","collect"))
    assert z["padded"]==v["padded"]
    for g,x in z["cost"].items():
        if g!="nonzero":assert np.isclose(x,v["cost"][g])
    if {t,w}<={"T","Switch","I"}:
        for r in d["weighted"]:assert np.isclose(d["weighted"][r],q["weighted"][r])
        if "I" not in (t,w):assert z["cost"]["nonzero"]==v["cost"]["nonzero"]
        x,y=(np.asarray(o["assignment"]["mass"]).reshape(2,2) for o in (d,q))
        assert all(np.allclose(x.sum(j),y.sum(j)) for j in (0,1))
def comparisons(arms):
    pairs=[]
    for a in arms:
        if a=="B":continue
        pairs.extend((a,k) for k in ("B","T","Switch","I","U","OneT","OneMenu") if k!=a)
        if group(a)!=1027:continue
        n,t,m,_=u.design(a)
        refs=["T","Switch","I","U","OneT","OneMenu","OneU"]
        for other in refs:
            if other==t or other=="OneU" or (t=="T" and other!="OneT"):continue
            pairs.append((a,f"{n}_{other}"))
        for budget in (192,384,732,1464,2932):
            if budget>n:pairs.append((a,f"{budget}_{t}"))
    return [x for x in dict.fromkeys(pairs) if x[0] in arms and x[1] in arms]
def main(tag,ms,ss,aa):
    models,seeds,arms=[t.split(",") for t in (ms,ss,aa)]
    assert all(len(set(x))==len(x)>0 for x in (models,seeds,arms))
    src=u.c.pins([Path(__file__),Path(u.__file__),u.DOC,Path(ref.__file__),Path(p.__file__),Path(st.__file__),
                 Path(u.r.__file__),Path(u.swap.__file__),Path(u.f.__file__),data.OUT/"checked.json"])
    fits=[];bins={};bills={};metas={}
    xs=u.p.benchmark(seeds[0])["dev_eval"]
    for m,s in itertools.product(models,seeds):
        fits.append([m,s])
        teacher=st.check(1000,m,s,"Grid",src)
        trace=teacher["tables"]
        b=u.p.benchmark(s)
        assert [x["key"] for x in xs]==[x["key"] for x in b["dev_eval"]]
        order=sorted(range(733),key=lambda i:u.hx(["944order",int(s),"shared",b["wave1"][i]["key"]]))
        obs={};y={};bills[m+"_"+s]={}
        for a in arms:
            z=obs[a]=st.check(group(a),m,s,a,src)
            y[a]=metrics(z,a)
            if a=="B":continue
            d=z["details"];b0=z["cost"];collect=d["collect"];mode=collect["mode"]
            if group(a)==1027:
                budget,policy,code,n=u.design(a)
                assert code==mode and budget==collect["observed"] and collect["offers"]==n
                assert collect["requests"]==u.hx(order[:n]) and collect["grades"]==[trace[mode]["grades"][i] for i in order[:n]]
                assert metas.setdefault((m,s),d["eval_hash"])==d["eval_hash"]
            else:assert collect==trace[mode]
            assert b0["n"]==4*collect["covered"] and np.isclose(b0["mass"],collect["accepted"])
            bills[m+"_"+s][a]=dict(**b0,padded=z["padded"],training_s=z["prep_train_s"],seconds=z["seconds"],
                collection={k:v for k,v in collect.items() if k!="grades"},weighted=d["weighted"],
                assignment=d["assignment"],inputs=d["common"],targets=d["targets"])
        for a,k in itertools.combinations(arms,2):match(a,k,obs[a],obs[k])
        for a,k in comparisons(arms):y[a+"-"+k]={q:v-y[k][q] for q,v in y[a].items()}
        for a,v in y.items():bins.setdefault(a,[]).append(v)
    clusters=[x["dialogue"] for x in xs]
    assert len(clusters)==730 and len(set(clusters))==320
    report={}
    for name,v in bins.items():
        t0=report[name]=p.batch(clusters,np.ones(len(clusters),bool),p.combine(v),seed=10272026)
        print(name,{k:round(t0["levels"][k]["mean"],2) for k in ("X","C","D","XC")},flush=True)
    st.export(st.RESULTS/"1027"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,
                  report=report,bills=bills))
if __name__=="__main__":main(*sys.argv[1:])
