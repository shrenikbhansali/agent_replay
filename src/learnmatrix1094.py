"""Distill the same verified service records under actual, independently filtered teacher prompts."""
import os,sys,time,sqlite3
from pathlib import Path
import policy1094 as rule
import inherit1093 as color
import prior1067 as geo
import exchange1030 as lang
from inherit1093 import c,d,w,stem,q,t,old,br,l,ROOT,ap,put,read,hx,sha
from policy1094 import mat,MODELS
HERE=Path(__file__).resolve()
LOCK={
1094:"9d9c7adfbbec0fd372a0f45420b7beb9b4d0b6df7c98aec964f18d779aeb4a85",
1095:"d8c69f1029b7a549bee24d0ef7f11976ca9d1b3fa9d59fa1722170a7df99143e",
1096:"54b51c1ebbd3c904697ae995912084f6be9245eb1d81bdadd4741519127df764"}
def lock(study):
    f=mat.st.RESULTS/str(study)/"locked.json"
    assert sha(f)==LOCK[study]
    z=read(f)
    assert z["models"]==list(MODELS) and z["domain"]==study and z["salt"]==mat.SALT
    assert all(sha(ROOT/k)==v for k,v in z["pins"].items())
    plan=z["groups"][z["task"]]
    assert plan["n"]==len(plan["kept"])>=4
    assert plan["requests"]==hx([z["design"]["keys"][i] for i in plan["kept"]])
    return z,f
def context(m,s,a):
    study,policy=rule.label(a)
    assert m in MODELS and s==rule.SEEDS[study]
    z,f=lock(study)
    plan=z["groups"][z["task"]]
    assert plan["representatives"].get(policy,policy)==policy
    worker=[HERE,rule.HERE,mat.HERE,mat.doc(study),color.HERE,color.DOC,old.HERE,old.DOC,t.HERE,t.DOC,stem.HERE,stem.DOC,
        mat.paired.HERE,Path(ap.core.__file__),Path(l.__file__),f]
    if study==1094:
        data=w.context(m,"107201","Cold")[0];weights=None;extra=w.files(m)
    elif study==1095:
        data,ref,src,path,extra=geo.history(m,s)
        data=(data,ref);weights=src/"adapter.safetensors"
        worker.extend((geo.HERE,geo.DOC,geo.receipt.HERE,geo.receipt.DOC))
    else:
        b,weights,book,src,sig=lang.context(m,s,"One_Replay")
        data=b,book;extra=sig["files"];worker.extend((Path(lang.__file__),lang.DOC))
    sig=dict(model=m,arm=a,seed=s,job_lock=z["job"],study=study,files={**c.pins(worker),**extra},
            initial=sha(weights) if weights else None)
    return z,data,weights,sig
def selected(z,s):
    plan=z["groups"][z["task"]]
    order=rule.selected(z,s)
    return order,[z["design"]["keys"][i] for i in order],plan
def pack_colors(tk,z,s,data):
    order,ids,plan=selected(z,s)
    idx={i:j for j,i in enumerate(plan["kept"])}
    observations=t.grid(data);records=[]
    for i,key in zip(order,ids):
        group=observations[4*i:4*i+4]
        x,world,k,*_=group[0]
        assert key==hx([x["op"],x["key"],k]) and x["op"]=="Swatch"
        assert [hx(d.prompt(*r)) for r in group]==z["design"]["indices"][4*i:4*i+4]
        assert [hx(d.truth(*r)) for r in group]==z["design"]["targets"][4*i:4*i+4]
        records.append(dict(op=x["op"],idx=4*i,key=key,object=x["key"],
              choice=[plan["assignment"][m][idx[i]] for m in mat.paired.PRIMARY],
              targets=[d.truth(*r) for r in group[::2]],traces=[[d.intended(*r)] for r in group[::2]]))
    rows,bundle,_,common=color.prepare(tk,data,records,s,"Swatch")
    assert [r["key"] for r in rows]==ids
    tests=stem.encode(tk,data,color.PANEL)
    return bundle,tests,dict(design=common["design"],tests=tests[2],prefix=tests[4])
def text_bundle(tk,steps,z,order):
    text=[r for batch in steps for r in batch]
    assert len(text)==4*len(order)
    assert [hx(p) for _,p,y,m in text]==[z["design"]["indices"][4*i+j] for i in order for j in range(4)]
    assert [hx(y) for _,p,y,m in text]==[z["design"]["targets"][4*i+j] for i in order for j in range(4)]
    tok=l.tokenize(tk,steps)
    rows=[(k,x,y) for batch in tok for k,x,y,m in batch]
    assert len(rows)==len(text)
    bundle=[rows[4*i:4*i+4] for i in range(len(order))]
    return bundle
def pack_maps(tk,z,s,data):
    task,ref=data;d0=geo.d
    order,ids,plan=selected(z,s)
    steps=[]
    for j,(i,k) in enumerate(zip(order,ids,strict=True)):
        x=task["practice"][i]
        assert k==x["key"]
        if j%4==0:steps.append([])
        for cur,prev in d0.MAIN:
            steps[-1].append((k+"_"+str(cur)+str(prev),d0.prompt(x,0,cur,prev),d0.form(d0.intended(x,0,cur)),.5))
    bundle=text_bundle(tk,steps,z,order)
    for unit,i in zip(bundle,order):
        for j,(k,pi,y) in enumerate(unit):
            assert geo.maps.valid(tk,y)==d0.intended(task["practice"][i],0,j//2)
    tests,info=geo.maps.encode(tk,task,geo.PANEL)
    return bundle,tests,dict(tests=info)
def pack_dialogue(tk,z,s,data):
    b,book=data
    order,keys,plan=selected(z,s)
    items=[]
    for i,k in zip(order,keys):
        x=b["wave1"][i];assert x["key"]==k
        items.append((x,None,x["call"]))
    steps,targets=lang.r.encode(b,items,book,.5)
    bundle=text_bundle(tk,steps,z,order)
    raw,info,_=lang.r.render(b)
    ev={}
    for key in "XCD":
        views,group=("DL","legacy") if key=="D" else (lang.r.VIEWS,"current")
        texts=raw[group][views.index(key)::len(views)]
        ev[key]=l.inputs(tk,texts)
        assert len(ev[key])==730 and max(map(len,ev[key]))+lang.CAP<=4096
    return bundle,(ev,info),dict(assignment_text=targets,tests={k:hx(v) for k,v in ev.items()},version=hx(info))
def prep(tk,z,s,a,data,pre=False):
    st,policy=rule.label(a)
    bundle,tests,meta={1094:pack_colors,1095:pack_maps,1096:pack_dialogue}[st](tk,z,s,data)
    if pre:rule.preflight(bundle,z,s)
    rows,extra=rule.prepare(bundle,z,s,policy)
    return rows,tests,dict(**extra,**meta)
def assess_dialogue(tk,ev,b,info):
    assert set(ev)==set("XCD")
    result={"D":l.grade(tk,ev["D"],b["dev_eval"],views="D",cap=lang.CAP)["strict"][:,0].tolist()}
    idx={k:lang.v.crosswalk(b["books"][k]) for k in ("2","3")}
    names={k:{a["action"] for a in b["books"][k].values()} for k in idx}
    assert len(names["2"]|names["3"])==46
    for view in "XC":
        rows=[]
        for x,y,item in zip(b["dev_eval"],ev[view],info,strict=True):
            ver=item["version"];book=b["books"][ver];other="2" if ver=="3" else "3"
            pred=l.answer(tk,y,cap=lang.CAP)
            g=dict(zip(lang.v.FIELDS,lang.v.assess(pred,x,book,idx[ver]),strict=True))
            method,object_=lang.parse(pred)
            name,args=lang.r.f.translate(b,x,ver,(method,object_));gold=lang.v.shift(x,book)
            fixed=name==gold["action"] and args is not None and lang.dump(args)==lang.dump(gold["args"])
            assert not g["exact"] or fixed
            distant=method in names[other];wrong=method==b["books"][other][x["action"]]["action"]
            assert not wrong or distant
            assert not distant or not g["well_formed_schema"]
            rows.append((g["exact"],g["well_formed_schema"],fixed,g["method"],g["old_method"],g["keys"],g["value_bag"],
                         distant,wrong,method in names[ver],bool(method and object_ is not None)))
        for label,vec in zip(("","valid","aligned","method","old_method","keys","values","other","other_gold","current","parsed"),zip(*rows),strict=True):
            result[label+view]=list(map(int,vec))
    assert all(len(vals)==730 and set(vals)<={0,1} for vals in result.values())
    return result
def assets(f):return old.assets(f)
def run(m,s,a):
    import torch
    st,policy=rule.label(a)
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    z,data,weights,sig=context(m,s,a)
    assert not c.dest(st,m,s,a).exists()
    out=c.folder(st,m,s,a,job);out.mkdir(exist_ok=False)
    eng=br.init(m,s,out,weights)
    start=color.initial(eng)
    rows,tests,meta=prep(q.r.CachedSize(eng.tok),z,s,a,data)
    print(m,s,a,l.summarize(rows),meta["n"],meta["agreement"],start,flush=True)
    t1=time.monotonic()
    bill=l.train(eng,rows)
    ap.core.save(eng,out/"adapter.safetensors")
    t2=time.monotonic()
    raw={}
    if st==1094:
        seq,ids,design,heads,info=tests
        for name,items in seq.items():
            raw[name]=stem.generate(eng,items,ids[name],heads)
            print(name,len(items),round(time.monotonic()-t0,2),flush=True)
    else:
        ev,cap=(tests,geo.CAP) if st==1095 else (tests[0],lang.CAP)
        for k,vec in ev.items():
            raw[k]=l.generate(eng,vec,cap=cap)
            print(k,len(vec),round(time.monotonic()-t0,2),flush=True)
    put(out/"generations.json",raw)
    assert context(m,s,a)[-1]==sig
    put(out/"sealed.json",dict(job=job,sig=sig,hashes=assets(out),steps=hx(rows),initial=start,
          details=meta,bill=bill,seconds=time.monotonic()-t0,train=t2-t1,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    st,policy=rule.label(a)
    z,data,weights,sig=context(m,s,a)
    out=c.folder(st,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["job"]==job and seal["sig"]==sig and seal["hashes"]==assets(out)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,tests,meta=prep(tk,z,s,a,data)
    assert seal["details"]==meta and seal["steps"]==hx(rows)
    l.checkbill(seal["bill"],rows)
    body=dict(cost=l.summarize(rows),padded=seal["bill"]["padded"],
       **{k:seal[k] for k in ("details","steps","initial","seconds","train","peak")})
    raw=read(out/"generations.json")
    if st==1094:
        panels,services=stem.evaluate(tk,data,tests,raw)
        w.register(out,st,job,m,s,a,dict(**body,panels=panels),services)
    elif st==1095:
        panels,images=geo.maps.collect(tk,*data,tests,raw)
        geo.receipt.register(out,st,job,m,s,a,dict(**body,panels=panels),images)
    else:
        ev,info=tests
        result=dict(**body,model=m,seed=s,arm=a,grades=assess_dialogue(tk,raw,data[0],info),
            inputs={k:sum(map(len,v)) for k,v in ev.items()},outputs={k:sum(map(len,v)) for k,v in raw.items()})
        c.certify(out,c.dest(st,m,s,a),result,job)
def pre(m,domains="SGD"):
    for k in domains:
        st=rule.DOMAIN[k];s=rule.SEEDS[st];a=k+"_o37"
        z,data,weights,sig=context(m,s,a)
        tk=q.r.CachedSize(c.get_tokenizer(m))
        rows,tests,meta=prep(tk,z,s,a,data,pre=True)
        if st==1094:
            d0=c.dest(1078,m,"107801","Stem")
            proof=read(d0/"checked.json");baseline=read(d0/"summary.json")
            assert sha(d0/"summary.json")==proof["summary"]
            for name in color.PANEL:
                assert baseline["design"][name]==meta["tests"][name] and baseline["info"][name]==meta["prefix"][name]
        elif st==1095:
            prior=read(c.dest(1066,m,s,"Matched")/"summary.json")
            assert all(prior["design"][n]==v for n,v in meta["tests"].items())
        else:
            d0=c.dest(1030,m,s,"One_Replay")
            base=read(d0/"summary.json");proof=read(d0/"checked.json")
            assert sha(d0/"summary.json")==proof["summary"]
            assert all(meta["tests"][n]==base["details"]["eval_hash"][n] for n in "XCD")
            assert meta["version"]==base["details"]["version"]
            full=read(c.folder(1030,m,s,"One_Replay",proof["gpu"])/"generations.json")
            tab=assess_dialogue(tk,{k0:full[k0] for k0 in "XCD"},data[0],tests[1])
            assert all(tab[key]==v for key,v in base["grades"].items() if key.endswith(("X","C","D")))
        print("passed",m,k,l.summarize(rows),meta["hist"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
