"""Retain one approved demonstration for every distinct answer key without paired constraints."""
import sys,time,sqlite3,os
from pathlib import Path
import independent1112 as score
from independent1112 import t,c,br,q,l,full,color,ROOT,hx,read,sha,ap,put,rule
from single1106 import f,geo,lang
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1113_pre.md"
def label(a):
    k,policy=a.split("_")
    assert k in ("G","D") and policy in score.POLICIES
    return rule.DOMAIN[k],policy
def setup(m,s,a):
    study,pol=label(a)
    z,data,w,sig,texts=t.setup(m,s,a[0]+"_Min")
    scores,pins=score.history(m)
    assert s==rule.SEEDS[study] and study==z["domain"]
    sig["arm"]=a;sig["files"].update(pins);sig["files"].update(c.pins([HERE,DOC,score.HERE,score.DOC]))
    return z,data,w,sig,texts,scores
def assigned(z,texts,packed,info,choices,policy):
    idx,bundle,tests,common=packed
    scheme=score.patterns(z,texts,idx)
    assert all(info[k]==v for k,v in scheme.items()) and info["schedule"]==hx(bundle)
    table=texts[t.SOURCE]
    weights=choices[policy]["weights"]
    raw=[];tokens=[];first=0;agree=0
    for i,vals in zip(idx,weights,strict=True):
        assert len(vals)==4 and set(vals)<={0,1}
        for cur in range(2):
            j=4*i+2*cur
            keys=[x for x in dict.fromkeys(table[j:j+2]) if x]
            actual=[table[j+p] for p in range(2) if vals[2*cur+p]]
            assert actual==keys
            raw.extend(actual)
            tokens.extend([z["design"]["targets"][j]]*len(actual))
        first+=vals[0]+vals[2]
        agree+=vals[0]+vals[3]
    n=scheme["stats"][5]
    assert len(raw)==n and all(raw)
    assert sum(a!=b for a,b in zip(raw,tokens,strict=True))==scheme["stats"][4]+(5 if z["domain"]==1096 else 0)
    assert (first,agree,n)==tuple(choices[policy][k] for k in ("first","agree","count"))
    skipped=[j//4 for j in range(0,len(idx),4) if not any(map(any,weights[j:j+4]))]
    rows,bills=full.batches(bundle,weights,dict(skipped=skipped,original=n))
    return rows,dict(**common,**bills,literal=hx(raw),canonical=hx(tokens),covered=n,first=first,agree=agree,
        assignment=hx(weights),skipped=skipped,policy=policy,active_tokens=sum(len(p) for b in rows for _,p,y,w in b if w))
def frompack(z,texts,packed,a,scores):
    info=scores["info"][a[0]];dec=scores["decisions"][a[0]]
    both={}
    for p in score.POLICIES:
        both[p]=assigned(z,texts,packed,info,dec,p)
    rows,meta=both[label(a)[1]]
    for x,v in both.values():
        for k in ("physical","answers","targets","cost","literal","canonical","n","unique","full_order","mass","skipped"):
            assert v[k]==meta[k],k
        assert all(l.summarize([b])==l.summarize([y]) for b,y in zip(rows,x,strict=True))
    return rows,packed[2],meta
def prep(tk,z,s,a,data,texts,scores):
    return frompack(z,texts,full.units(tk,z,s,data),a,scores)
def run(m,s,a):
    import torch
    study,policy=label(a)
    tic=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    z,data,w,sig,texts,scores=setup(m,s,a)
    assert not c.dest(1113,m,s,a).exists()
    out=c.folder(1113,m,s,a,job);out.mkdir(exist_ok=False)
    eng=br.init(m,s,out,w);start=color.initial(eng)
    assert start==scores["initial"][a[0]]
    rows,tests,meta=prep(q.r.CachedSize(eng.tok),z,s,a,data,texts,scores)
    print(m,s,a,l.summarize(rows),meta["agree"],start,flush=True)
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
    out=c.folder(1113,m,s,a,job);seal=read(out/"sealed.json")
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
        geo.receipt.register(out,1113,job,m,s,a,dict(**body,panels=panels),images)
    else:
        ev,info=tests
        result=dict(**body,model=m,seed=s,arm=a,grades=f.assess_dialogue(tk,raw,data[0],info),
            inputs={k:sum(map(len,v)) for k,v in ev.items()},outputs={k:sum(map(len,v)) for k,v in raw.items()})
        c.certify(out,c.dest(1113,m,s,a),result,job)
def pre(m):
    tk=q.r.CachedSize(c.get_tokenizer(m))
    for k in "GD":
        s=rule.SEEDS[rule.DOMAIN[k]]
        z,data,w,sig,texts,scores=setup(m,s,k+"_High")
        packed=full.units(tk,z,s,data)
        original,_,raw=full.setup(z,k+"_"+t.SOURCE+"_Full",packed)
        seen=set()
        for a in score.POLICIES:
            rows,tests,meta=frompack(z,texts,packed,k+"_"+a,scores)
            assert all(raw[x]==meta[x] for x in ("skipped","physical","answers","full_order","n","unique"))
            assert len(original)==len(rows)
            assert all([(a,b,c1) for a,b,c1,w in xs]==[(a,b,c1) for a,b,c1,w in ys] for xs,ys in zip(rows,original))
            seen.add(meta["assignment"])
            print(m,k,a,meta["agree"],meta["first"],meta["cost"],flush=True)
        assert len(seen)==3
    print("passed",m,flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
