"""Check which single teachers can supply identical literal logs. Compare feasible tie breaking policies."""
from pathlib import Path
import sys,os,time,sqlite3
import learnmatrix1094 as f
import extract1095 as extract
from learnmatrix1094 import c,color,geo,br,lang,l,ap,mat,rule,MODELS,q,ROOT,hx,sha,read,put
import cxstats as st
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1106_pre.md"
SOURCE="ms24"
def label(a):
    dom,policy=a.split("_")
    assert dom in ("D","G") and policy in ("Min","Max","One","Coin","Imitate")
    assert policy!="One" or dom=="G"
    return rule.DOMAIN[dom],policy
def setup(m,s,a):
    study,policy=label(a)
    z,data,w,sig=f.context(m,s,a[0]+"_"+SOURCE)
    assert study==z["domain"]
    texts={}
    files=[HERE,DOC,extract.HERE,extract.DOC]
    for agent in (SOURCE,"olmo7","olmo13"):
        p=st.RESULTS/str(study)/"verified"/(agent+".json")
        assert z["pins"][str(p.relative_to(ROOT))]==sha(p)
        y=read(p)
        assert y["labels"]==z["masks"][agent] and y["design"]==z["design"]
        texts[agent]=y["literal"]
        files.append(p)
    sig["arm"]=a;sig["files"].update(c.pins(files))
    return z,data,w,sig,texts
def assignment(z,agent,preference):
    plan=z["groups"][z["task"]]
    keys=plan["kept"]
    assert len(preference)==len(keys)
    out=[]
    for i,u in zip(keys,preference,strict=True):
        ok=mat.paired.options(z["masks"][agent][i])
        assert u in (0,1) and ok
        out.append(u if u in ok else 1-u)
    return out
def check_text(z,text,values):
    keys=z["groups"][z["task"]]["kept"]
    seq=[];ids=[]
    for i,x in zip(keys,values,strict=True):
        for j in (x,3-x):
            seq.append(text[4*i+j]);ids.append(z["design"]["indices"][4*i+j])
            assert text[4*i+j] and text[4*i+j]==z["design"]["targets"][4*i+j]
    assert len(seq)==2*len(keys)
    return hx(seq),hx(ids)
def alternate(z,texts,policy):
    plan=z["groups"][z["task"]]
    n=plan["n"];maps=z["domain"]==1095
    assert n==(249 if maps else 164)
    same=[0]*n;opp=[1]*n
    im=plan["assignment"]["olmo7"]
    one=assignment(z,"olmo13",same)
    if maps:assert [i for i,u in zip(plan["kept"],one) if u]==[107] and im==same
    else:assert sum(one)==0 and sum(im)==3
    coin=plan["preferred"]
    pref=dict(Min=same,Max=opp,Imitate=im,Coin=coin,One=one)[policy]
    vec=assignment(z,SOURCE,pref)
    if policy=="Coin":assert vec==plan["assignment"][SOURCE]
    if policy in ("One","Min","Imitate"):assert vec==pref
    assert sum(vec)==dict(Min=0,Max=229 if maps else 114,Imitate=sum(im),Coin=103 if maps else 53,One=1)[policy]
    targets,order=check_text(z,texts[SOURCE],vec)
    assert targets==check_text(z,texts["olmo7"],im)[0]
    if policy=="One":assert (targets,order)==check_text(z,texts["olmo13"],one)
    updated={**plan,"preferred":pref,"assignment":{**plan["assignment"],SOURCE:vec}}
    altered={**z,"groups":{**z["groups"],z["task"]:updated}}
    return altered,dict(teacher=SOURCE,literal=targets,observed_prompts=order,crossings=sum(vec),policy=policy,
         updated=[i for i,u in zip(plan["kept"],vec) if u])
def direct(units,z,texts,s,policy):
    changed,details=alternate(z,texts,policy)
    rows,meta=rule.prepare(units,changed,s,SOURCE)
    assert meta["failed"]==0 and meta["paired"] and meta["conversion"]==details["crossings"]
    return rows,{**meta,**details}
def bank(tk,z,s,data):
    return (f.pack_maps if z["domain"]==1095 else f.pack_dialogue)(tk,z,s,data)
def prep(tk,z,s,a,data,texts):
    study,policy=label(a)
    units,tests,meta=bank(tk,z,s,data)
    rows,info=direct(units,z,texts,s,policy)
    return rows,tests,{**info,**meta}
def inspect(k,src):
    study=rule.DOMAIN[k]
    z,path=f.lock(study)
    plan=z["groups"][z["task"]];n=plan["n"];ids=plan["kept"]
    src.update(c.pins([path]));texts={};other={}
    for m in MODELS:
        file=st.RESULTS/str(study)/"verified"/(m+".json")
        u=read(file);assert u["design"]==z["design"] and u["labels"]==z["masks"][m]
        assert z["pins"][str(file.relative_to(ROOT))]==sha(file)
        assert all(sha(ROOT/key)==v for key,v in u["pins"].items())
        src.update(c.pins([file]))
        texts[m]=u["literal"]
        if m in (SOURCE,"olmo7","olmo13"):
            rebuilt=extract.task(m,study)
            assert set(rebuilt)==set(u)
            for key in u:
                if key!="job":assert rebuilt[key]==u[key],(m,study,key)
        summary={}
        for policy,prefer in (("Min",[0]*n),("Max",[1]*n),("Coin",plan["preferred"])):
            vals=assignment(z,m,prefer)
            if policy=="Coin":assert vals==plan["assignment"][m]
            raw=[texts[m][4*i+j] for i,x in zip(ids,vals) for j in (x,3-x)]
            expected=[z["design"]["targets"][4*i+j] for i,x in zip(ids,vals) for j in (x,3-x)]
            assert all(raw)
            summary[policy]=dict(cross=sum(vals),selection=hx(vals),raw=hx(raw),
                canonical=sum(x==y for x,y in zip(raw,expected,strict=True)))
        other[m]=summary
    edges={}
    for i in MODELS:
        edges[i]={}
        for j in MODELS:
            orig=plan["assignment"][j]
            vals=assignment(z,i,orig)
            missing=0;different=0
            for ix,v in zip(ids,orig):
                for b in (v,3-v):
                    supplied=texts[i][4*ix+b];actual=texts[j][4*ix+b]
                    assert actual
                    missing+=int(not supplied);different+=int(bool(supplied) and supplied!=actual)
            diff=sum(x!=y for x,y in zip(orig,vals,strict=True))
            assert diff<=missing<=2*diff
            edges[i][j]=dict(requests=diff,calls=missing,changed_text=different,all_literal=(missing+different==0))
    assert edges[SOURCE]["olmo7"]["all_literal"]
    selections={a:alternate(z,texts,a)[1] for a in ("Imitate","Min","Coin","Max")+(("One",) if k=="G" else ())}
    assert selections["Imitate"]["literal"]==selections["Coin"]["literal"]
    return dict(n=n,edges=edges,choices=other,policies=selections)
def proof(tag="proof"):
    src=c.pins([HERE,DOC,f.HERE,rule.HERE,mat.HERE,extract.HERE,extract.DOC,Path(st.__file__)])
    all0={k:inspect(k,src) for k in ("G","D")}
    st.export(st.RESULTS/"1106"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,domains=all0))
def run(m,s,a):
    import torch
    study,policy=label(a)
    assert policy in ("Max","One") or a=="D_Min"
    tic=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    z,data,w,sig,texts=setup(m,s,a)
    assert not c.dest(1106,m,s,a).exists()
    out=c.folder(1106,m,s,a,job);out.mkdir(exist_ok=False)
    eng=br.init(m,s,out,w);start=color.initial(eng)
    rows,tests,meta=prep(q.r.CachedSize(eng.tok),z,s,a,data,texts)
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
    z,data,w,sig,texts=setup(m,s,a)
    out=c.folder(1106,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["job"]==job and seal["sig"]==sig and seal["hashes"]==f.assets(out)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,tests,meta=prep(tk,z,s,a,data,texts)
    assert seal["details"]==meta and seal["steps"]==hx(rows)
    l.checkbill(seal["bill"],rows)
    body=dict(cost=l.summarize(rows),padded=seal["bill"]["padded"],
       **{k:seal[k] for k in ("details","steps","initial","seconds","train","peak")})
    raw=read(out/"generations.json")
    if study==1095:
        panels,images=geo.maps.collect(tk,*data,tests,raw)
        geo.receipt.register(out,1106,job,m,s,a,dict(**body,panels=panels),images)
    else:
        ev,info=tests
        result=dict(**body,model=m,seed=s,arm=a,grades=f.assess_dialogue(tk,raw,data[0],info),
            inputs={k:sum(map(len,v)) for k,v in ev.items()},outputs={k:sum(map(len,v)) for k,v in raw.items()})
        c.certify(out,c.dest(1106,m,s,a),result,job)
def pre(m,domains="GD"):
    for dom in domains:
        k=rule.DOMAIN[dom];s=rule.SEEDS[k]
        z,data,w,sig,texts=setup(m,s,dom+"_Min")
        tk=q.r.CachedSize(c.get_tokenizer(m))
        units,tests,common=bank(tk,z,s,data)
        stored={}
        for agent in (SOURCE,"olmo7"):
            rows,_=rule.prepare(units,z,s,agent)
            stored[agent]=hx(rows)
        checks={};hashes={}
        for policy in ("Min","Max","Coin","Imitate")+(("One",) if dom=="G" else ()):
            rows,info=direct(units,z,texts,s,policy)
            for key in ("literal","n","hist","targets","physical","full_order","answers"):
                assert checks.setdefault(key,info[key])==info[key]
            assert checks.setdefault("cost",l.summarize(rows))==l.summarize(rows)
            hashes[policy]=hx(rows)
        assert hashes["Coin"]==stored[SOURCE] and hashes["Imitate"]==stored["olmo7"]
        if dom=="G":assert hashes["Min"]==hashes["Imitate"]
        assert len(set(hashes.values()))==4
        print("passed",m,dom,checks["cost"],checks["literal"],flush=True)
if __name__=="__main__":{"pre":pre,"proof":proof,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
