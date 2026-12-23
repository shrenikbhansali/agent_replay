"""Train on the learner's higher or lower likelihood verified prompt pair under fixed approvals."""
import os,time,sys,sqlite3
from pathlib import Path
import score1110 as r
from score1110 import t,c,br,q,rule,ap,hx,l,color,read,put,sha,ROOT
from single1106 import f,geo,lang
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1111_pre.md"
def label(a):
    k,p=a.split("_")
    assert k in ("G","D") and p in ("High","Low")
    return rule.DOMAIN[k],p
def setup(m,s,a):
    study,p=label(a)
    z,data,w,sig,texts=t.setup(m,s,a[0]+"_Min")
    scores,src=r.history(m)
    assert sig["study"]==study and s==rule.SEEDS[study]
    sig["arm"]=a;sig["files"].update(src);sig["files"].update(c.pins([HERE,DOC,r.HERE,r.DOC]))
    return z,data,w,sig,texts,scores
def direct(u,z,texts,s,a,scores):
    study,p=label(a);k=a[0]
    assert study==z["domain"] and scores["info"][k]["schedule"]==hx(u)
    plan=z["groups"][z["task"]]
    values=scores["decisions"][k]["assignment"][p]
    assert values==t.assignment(z,t.SOURCE,values)
    literal,order=t.check_text(z,texts[t.SOURCE],values)
    assert literal==scores["info"][k]["literal"]
    change={**plan,"preferred":values,"assignment":{**plan["assignment"],t.SOURCE:values}}
    history={**z,"groups":{**z["groups"],z["task"]:change}}
    rows,meta=rule.prepare(u,history,s,t.SOURCE)
    assert meta["failed"]==0 and meta["paired"] and meta["conversion"]==sum(values)
    identities=[]
    for other in ("Min","Max","Coin","Imitate")+(("One",) if k=="G" else ()):
        _,info=t.alternate(z,texts,other)
        if order==info["observed_prompts"]:
            old,h=t.direct(u,z,texts,s,other)
            assert rows==old
            identities.append(other)
    assert sum(values)==scores["decisions"][k]["n"]-scores["decisions"][k][p.lower()+"_agree"]
    return rows,dict(**meta,teacher=t.SOURCE,literal=literal,observed_prompts=order,crossings=sum(values),
            policy=p,identities=identities,updated=[i for i,x in zip(plan["kept"],values,strict=True) if x])
def prep(tk,z,s,a,data,texts,scores):
    units,tests,common=t.bank(tk,z,s,data)
    rows,info=direct(units,z,texts,s,a,scores)
    return rows,tests,{**info,**common}
def run(m,s,a):
    import torch
    study,policy=label(a)
    tic=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    z,data,w,sig,texts,scores=setup(m,s,a)
    assert not c.dest(1111,m,s,a).exists()
    out=c.folder(1111,m,s,a,job);out.mkdir(exist_ok=False)
    eng=br.init(m,s,out,w);start=color.initial(eng)
    assert start==scores["initial"][a[0]]
    rows,tests,meta=prep(q.r.CachedSize(eng.tok),z,s,a,data,texts,scores)
    print(m,s,a,l.summarize(rows),meta["crossings"],start,flush=True)
    t1=time.monotonic();bill=l.train(eng,rows);ap.core.save(eng,out/"adapter.safetensors")
    t2=time.monotonic();raw={}
    ev,cap=(tests,geo.CAP) if study==1095 else (tests[0],lang.CAP)
    for k,vec in ev.items():
        raw[k]=l.generate(eng,vec,cap=cap)
        print(k,len(vec),round(time.monotonic()-tic,2),flush=True)
    put(out/"generations.json",raw)
    assert setup(m,s,a)[3]==sig
    put(out/"sealed.json",dict(job=job,sig=sig,hashes=f.assets(out),steps=hx(rows),initial=start,
          details=meta,bill=bill,seconds=time.monotonic()-tic,train=t2-t1,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    study,policy=label(a)
    z,data,w,sig,texts,scores=setup(m,s,a)
    out=c.folder(1111,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["job"]==job and seal["sig"]==sig and seal["hashes"]==f.assets(out)
    assert seal['initial']==scores['initial'][a[0]]
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,tests,meta=prep(tk,z,s,a,data,texts,scores)
    assert seal["details"]==meta and seal["steps"]==hx(rows)
    l.checkbill(seal["bill"],rows)
    body=dict(cost=l.summarize(rows),padded=seal["bill"]["padded"],
       **{k:seal[k] for k in ("details","steps","initial","seconds","train","peak")})
    raw=read(out/"generations.json")
    if study==1095:
        panels,images=geo.maps.collect(tk,*data,tests,raw)
        geo.receipt.register(out,1111,job,m,s,a,dict(**body,panels=panels),images)
    else:
        ev,info=tests
        result=dict(**body,model=m,seed=s,arm=a,grades=f.assess_dialogue(tk,raw,data[0],info),
            inputs={k:sum(map(len,v)) for k,v in ev.items()},outputs={k:sum(map(len,v)) for k,v in raw.items()})
        c.certify(out,c.dest(1111,m,s,a),result,job)
def pre(m):
    tk=q.r.CachedSize(c.get_tokenizer(m))
    for k in "GD":
        s=rule.SEEDS[rule.DOMAIN[k]]
        z,data,w,sig,texts,scores=setup(m,s,k+"_High")
        u,tests,common=t.bank(tk,z,s,data);fixed={}
        for a in ("High","Low","Coin","Min","Max"):
            if a in ("High","Low"):rows,meta=direct(u,z,texts,s,k+"_"+a,scores)
            else:rows,meta=t.direct(u,z,texts,s,a)
            for field in ("hist","targets","physical","literal","answers","full_order","n"):
                assert fixed.setdefault(field,meta[field])==meta[field]
            assert fixed.setdefault("cost",l.summarize(rows))==l.summarize(rows)
            print("passed",m,k,a,meta["conversion"],meta.get("identities",[]),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
