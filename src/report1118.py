"""Two-wave crossed interventions on learner weights and the next approved archive."""
import os,sys,sqlite3,itertools
from pathlib import Path
import numpy as np
import cross1118 as f
from cross1118 import SEED,ARMS,st,c,l,q,hx,read,sha,ROOT,maps,wave
import report1066 as b
from report1066 import p
import report1101 as prior
HERE=Path(__file__).resolve()
def metrics(body):
    row=prior.features(body)
    valid=b.features(body["panels"]["Single"],"Single")
    single={"single":row.pop("single"),**{k:valid[k] for k in ("wrong_geo_X","copy_X","other_pixel_X","valid","pixel_X","pixel_M","blank_X","geo_X")}}
    assert all(v.shape==(100,) for v in single.values())
    assert all(v.shape==(200,) for v in row.values())
    return row,single
def cell(m,a,z,src,choices,fixed,starts,fits):
    w,r=f.label(a)
    rows,meta=choices[r]
    body=b.load(1118,m,SEED,a,src)
    cert=read(c.dest(1118,m,SEED,a)/"checked.json")
    d=c.folder(1118,m,SEED,a,cert["gpu"]);file=d/"sealed.json"
    seal=read(file)
    assert cert["sealed"]==sha(file) and seal["hashes"]==maps.assets(d)
    assert seal["job"]==cert["gpu"] and seal["sig"]==f.context(m,SEED,a)[4]
    src.update(seal["sig"]["files"]);src.update(seal["hashes"])
    assert body["details"]==seal["details"]==meta and body["cost"]==meta["cost"]
    assert z["initial"][w]==body["initial"]==seal["initial"]==starts.setdefault(w,seal["initial"])
    assert body["steps"]==seal["steps"]==hx(rows)==fits.setdefault(r,hx(rows))
    l.checkbill(seal["bill"],rows)
    assert body["padded"]==seal["bill"]["padded"]==fixed.setdefault("padded",body["padded"])
    for key in ("skipped","empty","batches","physical","prompts","unweighted","tests"):
        assert fixed.setdefault(key,meta[key])==meta[key]
    return metrics(body),dict(steps=body["steps"],gpu=cert["gpu"],cpu=cert["cpu"],train=body["train"],
              seconds=body["seconds"],observed=meta["observed"],retained=meta["retained"],
              normalized=meta["normalized"],adapter=sha(d/"adapter.safetensors"))
def sub(a,b0):
    assert a.keys()==b0.keys()
    return {k:v-b0[k] for k,v in a.items()}
def prod(a,b0,r=.5,s=.5):
    assert a.keys()==b0.keys()
    return {k:r*v+s*b0[k] for k,v in a.items()}
def decomposition(d,arms):
    for a in arms:
        d[a+"_change"]=sub(d[a+"_"+a],d["before_"+a])
    for x,y in (("One","Min"),("Coin","Min"),("Coin","One")):
        if x not in arms or y not in arms:continue
        key=x+"-"+y+"_"
        u,v,t,s=d[x+"_"+x],d[x+"_"+y],d[y+"_"+x],d[y+"_"+y]
        d[key+"initial"]=sub(d["before_"+x],d["before_"+y])
        d[key+"total"]=sub(u,s)
        d[key+"weight_low"]=sub(v,s)
        d[key+"weight_high"]=sub(u,t)
        d[key+"log_low"]=sub(t,s)
        d[key+"log_high"]=sub(u,v)
        d[key+"weights"]=prod(d[key+"weight_low"],d[key+"weight_high"])
        d[key+"log"]=prod(d[key+"log_low"],d[key+"log_high"])
        d[key+"interaction"]=sub(d[key+"log_high"],d[key+"log_low"])
        d[key+"change"]=sub(d[key+"total"],d[key+"initial"])
        for metric in u:
            assert np.allclose(d[key+"total"][metric],d[key+"weights"][metric]+d[key+"log"][metric])
            assert np.allclose(d[key+"interaction"][metric],d[key+"weight_high"][metric]-d[key+"weight_low"][metric])
            assert np.allclose(d[key+"change"][metric],d[x+"_change"][metric]-d[y+"_change"][metric])
    return d

def main(tag,mm,order="Min,One"):
    models=mm.split(",");arms=order.split(",")
    assert len(models)==len(set(models)) and arms in [list(ARMS[:2]),list(ARMS)]
    src=c.pins([HERE,prior.HERE,f.HERE,f.DOC,wave.HERE,wave.DOC,wave.origin.REFERENCE,
                    Path(st.__file__),Path(b.__file__),Path(p.__file__)])
    tabs=({},{});records={}
    for m in models:
        task,ref,files,z,pins=wave.history(m)
        tk=q.r.CachedSize(c.get_tokenizer(m))
        src.update(pins)
        assert wave.history(m,tk)[3]==z
        choices,_=f.prepare(tk,task,z)
        starts={};fits={};fixed={};info={};cols={}
        for w in arms:
            study,name=wave.origin.ARMS[w]
            before=b.load(study,m,SEED,name,src)
            cols["before_"+w]=metrics(before)
        for w,y in itertools.product(arms,repeat=2):
            a=w+"_"+y
            cols[a],info[a]=cell(m,a,z,src,choices,fixed,starts,fits)
            assert choices[y][1]["tests"]==before["details"]["tests"]
        assert len(set(starts.values()))==len(arms)
        for index,t0 in enumerate(tabs):
            table=decomposition({k:v[index] for k,v in cols.items()},arms)
            for k,v in table.items():t0.setdefault(k,[]).append(v)
        records[m]=dict(starts=starts,logs=fits,fixed=fixed,arms=info)
        print(m,[(name,round(100*col[0]["pixel_all"].mean(),2)) for name,col in cols.items()],flush=True)
    output=[]
    for name,t0 in zip(["Dual","Single"],tabs,strict=True):
        ids=[x["key"] for x in task[name]]
        output.append({k:p.batch(ids,np.ones(len(ids),bool),p.combine(v),seed=11182026) for k,v in t0.items()})
    st.export(c.P/"1118"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,students=models,arms=arms,
              checks=records,report=output[0],single=output[1]))
def test():
    example={}
    for j,a in enumerate(ARMS):
        example["before_"+a]=dict(y=np.array([2*j,4*j],float))
        for h,b0 in enumerate(ARMS):
            example[a+"_"+b0]=dict(y=np.array([j,3*h+j*h],float))
    m=decomposition(example,list(ARMS))
    for a,y in (("weights",[1,.5]),("log",[0,3.5]),("total",[1,4]),("interaction",[0,1]),("change",[-1,0])):
        assert np.array_equal(m["One-Min_"+a]["y"],y)
    print("passed")
if __name__=="__main__":{"main":main,"test":test}[sys.argv[1]](*sys.argv[2:])
