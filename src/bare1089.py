"""Simplify the headings, reuse token-identical queries and execute each action on the real client."""
import sys,os,sqlite3,time
from pathlib import Path
import ordering1079b as order
from ordering1079b import c,ROOT,br,l,q,ap,read,put,hx,sha,maps,receipt,CAP,old
from maps1066 import d
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1089_pre.md"
VIEWS=("Full","Dictionary","Bare","Earlier","Current","COnly","Code","Rewrite","Plain")
def context(m,s,a):
    assert a in ("I","T","Half")
    task,ref,src,path,sig=old.context(m,s,"Strong_"+a)
    f,z,pins=order.baseline(m,s,a)
    assert z["sig"]==sig and z["hashes"]==maps.assets(f)
    assert sha(src/"adapter.safetensors")==sig["files"][str((src/"adapter.safetensors").relative_to(ROOT))]
    return task,ref,f,dict(model=m,seed=s,arm=a,files={**sig["files"],**pins,**z["hashes"],
       **c.pins([HERE,DOC,order.HERE,order.DOC,old.HERE,old.DOC,Path(l.__file__),Path(ap.core.__file__)])})
def heading(i,name,role):
    txt=d.heading(i)
    label,axis=txt.split(". ",1)
    assert label.startswith("WMS ") and axis.startswith("Each corner is ordered")
    if name=="Dictionary":
        bank={d.heading(j).split(". ",1)[1]:d.heading(j) for j in (0,1)}
        assert len(bank)==2
        return bank[axis]
    if name=="Code":return label+"."
    if name in ("Rewrite","Plain"):
        reverse=axis.index("latitude")<axis.index("longitude")
        words=("latitude","longitude") if reverse else ("longitude","latitude")
        rest="For each point, enter %s first and %s second."%words
        return label+". "+rest if name=="Rewrite" else rest
    if name in ("Bare",role) or (name=="COnly" and i==2):return axis
    return txt
def question(t,name):
    x,w,cur,prev=t
    raw=d.prompt(*t)
    a,b=raw.split("\n\nPrevious client: ")
    prior,b=b.split("\nPrevious export: ")
    middle,now=b.split("\n\nCurrent client: ")
    assert prior==d.heading(prev) and now==d.heading(cur)
    out=a+"\n\nPrevious client: "+heading(prev,name,"Earlier")+"\nPrevious export: "+middle+"\n\nCurrent client: "+heading(cur,name,"Current")
    if name=="Dictionary":assert out==d.prompt(x,w,cur%2,prev%2)
    if name=="Full":assert out==raw
    return out
def build(tk,task,f):
    raw=read(f/"generations.json")
    assert set(raw)==set(old.PANEL)
    info=read(f/"sealed.json")["design"]["evaluations"]
    catalog={};pointers={};bank=[];frozen=[];plans={}
    shapes={k:d.sequence(task,k) for k in old.PANEL}
    for view in VIEWS:
        for k,seq in shapes.items():
            text=[question(t,view) for t in seq]
            indices=[]
            for j,txt in enumerate(text):
                i=catalog.setdefault(txt,len(catalog));indices.append(i)
                if i==len(bank):bank.append(txt)
                assert bank[i]==txt
                if view=="Full":
                    assert i==len(frozen)
                    frozen.append(raw[k][j])
            label=view+"_"+k;pointers[label]=indices
            plans[label]=dict(prompts=hx(text),n=len(text),distinct=len(set(indices)))
            if view=="Full":assert plans[label]["prompts"]==info[k]["prompts"] and len(seq)==len(raw[k])
    assert len(frozen)==3600
    assert min(pointers['Bare_Alias'])>=len(frozen)
    for k in old.PANEL:
        assert max(pointers['Dictionary_'+k])<len(frozen)
        for name in ("Dictionary","Bare","Plain"):
            if k=="Alias":
                assert set(pointers[name+"_Alias"])<=set(pointers[name+"_Dual"])
            else:assert pointers[name+"_"+k]==list(dict.fromkeys(pointers[name+"_"+k]))
    for j,(_,_,cur,prev) in enumerate(shapes["Alias"]):
        assert (cur==2)^(prev==2)
        alt="Current" if cur==2 else "Earlier"
        assert pointers["COnly_Alias"][j]==pointers[alt+"_Alias"][j]
    ids=[]
    for offset in range(0,len(bank),2048):ids+=l.inputs(tk,bank[offset:offset+2048])
    assert len(set(map(tuple,ids)))==len(ids)==len(bank)
    assert max(map(len,ids))+CAP<=4096
    for label,ptr in pointers.items():
        texts=[ids[i] for i in ptr]
        plans[label].update(total=sum(map(len,texts)),inputs=hx(texts),borrowed=sum(i<len(frozen) for i in ptr))
        if label.startswith("Full_"):assert plans[label]["inputs"]==info[label.split("_")[1]]["inputs"]
    rest=ids[len(frozen):]
    desc=dict(catalog=hx(bank),tokens=hx(ids),positions=hx(pointers),original=hx(raw),plans=plans,
               n=len(bank),borrowed=len(frozen),new=len(rest),compute=sum(map(len,rest)))
    return rest,frozen,pointers,desc
def expand(tk,task,ref,raw,pointers):
    pool={};records={}
    for label,ptr in pointers.items():
        view,k=label.split("_")
        seq=d.sequence(task,k);calls=[raw[i] for i in ptr]
        params=[maps.valid(tk,v) for v in calls]
        for (_,_,cur,prev),v in zip(seq,params,strict=True):
            if v is not None:assert pool.setdefault(maps.server.signature(cur,v),[cur,v])==[cur,v]
        records[label]=(seq,calls,params)
    rendered=dict(zip(pool,maps.server.dispatch(list(pool.values())),strict=True))
    out={}
    for label,(seq,calls,params) in records.items():
        scores=[maps.server.scores(x,w,cur,prev,v,rendered,ref) for (x,w,cur,prev),v in zip(seq,params,strict=True)]
        n=4 if label.endswith("_Single") else 8
        assert len(scores)%n==0
        grades={key:[[v[key] for v in scores[j:j+n]] for j in range(0,len(scores),n)] for key in scores[0]}
        out[label]=dict(grades=grades,decoded=d.hx(params),outputs=hx(calls),
              transactions=[maps.server.signature(t[2],v) for t,v in zip(seq,params,strict=True)],
              out=sum(map(len,calls)),cap=sum(len(y)==CAP for y in calls))
    return out,rendered
def assets(folder):return c.pins([folder/t for t in ("environment.json","predictions.json","pointers.json")])
def run(m,s,a):
    import torch
    started=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    task,ref,f,sig=context(m,s,a)
    folder=c.folder(1089,m,s,a,job);folder.mkdir(exist_ok=False)
    assert not c.dest(1089,m,s,a).exists()
    engine=br.init(m,s,folder,f/"adapter.safetensors")
    ids,frozen,pointers,desc=build(q.r.CachedSize(engine.tok),task,f)
    print("eligible",m,s,a,len(ids),desc["compute"],flush=True)
    new=[];t0=time.monotonic()
    for j in range(0,len(ids),1600):
        new+=l.generate(engine,ids[j:j+1600],cap=CAP)
        print("done",len(new),round(time.monotonic()-t0,2),flush=True)
    assert len(new)==len(ids)
    put(folder/"predictions.json",new);put(folder/"pointers.json",pointers)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,design=desc,hashes=assets(folder),seconds=time.monotonic()-started,
          generation=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    task,ref,f,sig=context(m,s,a)
    folder=c.folder(1089,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and sig==z["sig"] and z["hashes"]==assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,frozen,pointers,desc=build(tk,task,f)
    assert desc==z["design"] and pointers==read(folder/"pointers.json")
    new=read(folder/"predictions.json");assert len(new)==len(ids)
    out,rendered=expand(tk,task,ref,frozen+new,pointers)
    prior=read(c.dest(1067,m,s,"Strong_"+a)/"summary.json")
    for k in old.PANEL:
        assert out["Full_"+k]==prior["panels"][k]
        if k!="Alias":
            for name in ("Dictionary","COnly"):assert out[name+"_"+k]==prior["panels"][k]
    receipt.register(folder,1089,job,m,s,a,dict(panels=out,details=desc,seconds=z["seconds"],
       generation=z["generation"],peak=z["peak"]),rendered)
def pre(m,s,a="I"):
    task,ref,f,sig=context(m,s,a)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,frozen,pointers,desc=build(tk,task,f)
    sub={k:v for k,v in pointers.items() if k.startswith(("Full_","Dictionary_"))}
    out,rendered=expand(tk,task,ref,frozen,sub)
    prior=read(c.dest(1067,m,s,"Strong_"+a)/"summary.json")
    assert all(out["Full_"+k]==prior["panels"][k] for k in old.PANEL)
    assert set(rendered)=={v for q0 in out.values() for v in q0["transactions"] if v}
    print("passed",m,s,a,len(ids),len(frozen),desc["compute"],max(map(len,ids)),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
