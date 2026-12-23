"""Do not conflate retaining an old value with retaining its old spelling."""
import os,sys,time,sqlite3,json
from collections import Counter
from pathlib import Path
import numpy as np
import values1005 as d0
import single1002 as cheap
from single1002 import full,base,p,d,r,t,c,br,ap,l,hx,sha,read,put,q,CAP,ROOT
DOC=ROOT/"notes/1006_pre.md"
UPDATES=("Match","Cross","Independent","Original")
PRESENT=("O","S0","S1","X0","X1","F")
METRICS=("exact","both","explicit","hidden","kept_wrong","method","valid","keys","all_edits","all_retained")
def context(m,s,a):
    docs,origin,w,_,sig=base.context(m,s,"B")
    docs2,panels,tasks=d0.checked()
    assert docs==docs2
    files=[Path(__file__),DOC,Path(d0.__file__),d0.MANIFEST,d0.DOC,Path(cheap.__file__),Path(full.__file__)]
    if a not in UPDATES+("B",):
        if a in ("Repeat","Agreement","Conflict"):w,proof=base.get(m,s,a)
        elif a.split("_")[1] in ("Match","Cross","Mix"):w,proof=full.get(m,s,a)
        else:w,proof=cheap.get(m,s,a)
        files.extend([w,*proof])
    return docs,origin,w,panels,tasks,dict(sig,arm=a,files={**sig["files"],**c.pins(files)})

def prompt(x,prev):
    parts=[r.HEAD,r.menu(0)]
    if prev is not None:parts.append("Previous state:\n"+r.form(x["service"],prev,0))
    parts.append("Dialogue:\nSystem: "+x["after"][0]+"\nUser: "+x["after"][1])
    return "\n\n".join(parts)
def insert(x,role,v,last=False):
    assert x and role not in x and isinstance(v,str)
    y={k:x[k] for k in sorted(x)}
    return {**y,role:v} if last else {role:v,**y}
def trainset(tk,accepted,a):
    assert a in UPDATES
    visible=[({k:x[k] for k in ("service","key","before","after","dialogue")},u) for x,u in accepted]
    pairs,census=d0.pairs(visible)
    assert pairs
    steps=[];targets=[];ids=[]
    for j in range(0,len(pairs),2):
        batch=[]
        for ab in pairs[j:j+2]:
            assert d0.counterpart(*ab)
            assert ab[0]["v"]!=ab[1]["v"]
            values=sorted(x["v"] for x in ab)
            for row in ab:
                x=row["x"];current=row["values"];role=row["role"]
                assert current[role]==row["v"] and role not in x["before"] and row["hidden"]
                target=d.form(x["service"],current,"H")
                assert r.parse_text(target)==(d.method(x["service"],"H"),current)
                targets.append(target);ids.append(x["key"])
                if a=="Original":
                    text=prompt(x,dict(sorted(x["before"].items())))
                    # The renderer copies the answer object but never prints it.
                    assert text==d.prompt(dict(x,answers={}))
                    batch.append((x["key"],text,target,1.))
                    continue
                for v in values:
                    text=prompt(x,insert(x["before"],role,v))
                    same=v==row["v"]
                    w=.5 if a=="Independent" else float((a=="Match")==same)
                    batch.append((x["key"]+("_S" if same else "_X"),text,target,w))
        steps.append(batch)
    rows=l.tokenize(tk,steps)
    if a!="Original":
        for batch in rows:
            assert len(batch) in (4,8)
            for i in range(0,len(batch),4):
                sq=batch[i:i+4]
                assert sq[0][2]==sq[1][2] and sq[2][2]==sq[3][2]
                assert sum(w for k,x,y,w in sq[:2])==sum(w for k,x,y,w in sq[2:])==1.
                for n in (1,2):
                    token=lambda suffix:Counter(t for z in sq if z[0].endswith(suffix) for t in z[n])
                    assert token("_S")==token("_X"),("BPE",n,[(z[0],len(z[n])) for z in sq])
    stat=l.summarize(rows)
    assert stat["steps"]==(len(pairs)+1)//2 and stat["mass"]==len(ids)==2*len(pairs)
    assert len(ids)==len(set(ids))==census["paired"]
    assert stat["n"]==len(ids)*(1 if a=="Original" else 2)
    return rows,dict(census=census,targets=hx(targets),order=hx(ids),step_hash=hx(rows),
                     common=hx([[(k,x,y) for k,x,y,w in step] for step in rows]))
def layout(panels,tasks):
    prompts=[];hashes={}
    def add(z):
        key=hx(z)
        if key not in hashes:hashes[key]=len(prompts);prompts.append(z)
        idx=hashes[key];assert prompts[idx]==z
        return idx
    normal=[];design=[]
    for panel in d0.PANELS:
        for x in panels[panel]:
            seq=prompt(x,dict(sorted(x["before"].items())))
            assert seq==r.prompt(x,0,"C",0,0,True)
            normal.append((x,add(seq),panel))
        for row in tasks[panel]:
            x=row["x"];k=row["role"];h=row["keep"]
            assert h!=k and x["before"][h]!=row["replacement"]
            assert not d0.present(row["replacement"],x) and d0.literal(row["v"],x["after"][1])
            ids=[]
            for w in (0,1):
                prev=dict(sorted(x["before"].items()))
                if w:prev[h]=row["replacement"]
                priors=[prev]
                for v in (row["v"],row["wrong"]):
                    priors.extend(insert(prev,k,v,last) for last in (False,True))
                assert len(priors)==5
                ids.append([add(prompt(x,y)) for y in priors+[None]])
            assert len(set(ids[0]+ids[1]))==11 and ids[0][-1]==ids[1][-1]
            design.append((row,ids,panel))
    assert len(normal)==700 and len(design)==420
    return prompts,normal,design

def details(tk,panels,tasks):
    ps,normal,design=layout(panels,tasks)
    ids=l.inputs(tk,ps);assert max(map(len,ids))+CAP<=4096
    info=dict(inputs=hx(ids),prompts=hx(ps),layout=hx([normal,design]),length=max(map(len,ids)),queries=len(ids))
    return ids,normal,design,info
def answer(row,w):
    x=row["x"]
    if w==0:return x
    h=row["keep"];v=row["replacement"]
    return dict(x,before={**x["before"],h:v},answers={**x["answers"],h:[v]})
def metric(t,w,prop):
    x=answer(t,w)
    name,args=prop
    grade=d.grade(x,prop)
    method=bool(grade["method"])
    explicit=method and args.get(t["role"]) in x["answers"][t["role"]]
    hidden=method and args.get(t["keep"]) in x["answers"][t["keep"]]
    fail=method and args.get(t["role"])==t["wrong"]
    both=explicit and hidden
    assert grade["exact"]<=int(both)
    assert not(fail and explicit)
    return list(map(int,[grade["exact"],both,explicit,hidden,fail,method,grade["valid"],grade["keys"],grade["edit"],grade["carry"]]))

def analyze(normal,design,props):
    routine=np.array([[d.grade(x,props[i])[k] for k in ("exact","carry","edit","valid")] for x,i,_ in normal])
    success=[]
    for row,ids,panel in design:
        success.append([[metric(row,w,props[i]) for i in ixs] for w,ixs in enumerate(ids)])
    obs=np.array(success,int)
    assert obs.shape==(420,2,len(PRESENT),len(METRICS))
    for k in ("exact","both","hidden"):
        assert not obs[:,:,PRESENT.index("F"),METRICS.index(k)].min(1).any()
    # The original evaluated prior is the same as O in world zero.
    original={x["key"]:i for i,(x,_,_) in enumerate(normal)}
    assert all(obs[i,0,0,0]==routine[original[row["x"]["key"]],0] for i,(row,_,_) in enumerate(design))
    return dict(routine=routine.tolist(),normal_keys=[x["key"] for x,_,_ in normal],matrix=obs.tolist(),
              keys=[t["x"]["key"] for t,_,_ in design],metrics=METRICS,present=PRESENT)

def prep(tk,docs,origin,panels,tasks,s,a):
    rows=[];info={}
    if a in UPDATES:
        accepted,stat=base.verify_items(tk,docs,origin,s)
        rows,stats=trainset(tk,accepted,a)
        info=dict(**stats,collect=stat)
    ids,normal,design,desc=details(tk,panels,tasks)
    return rows,ids,normal,design,dict(**info,**desc)

def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    docs,origin,w,panels,tasks,sig=context(m,s,a)
    assert not c.dest(1006,m,s,a).exists()
    folder=c.folder(1006,m,s,a,job);folder.mkdir(exist_ok=False)
    eng=br.init(m,s,folder,w)
    rows,ev,_,_,desc=prep(q.r.CachedSize(eng.tok),docs,origin,panels,tasks,s,a)
    print(m,a,l.summarize(rows),len(ev),flush=True)
    if rows:
        bill=l.train(eng,rows);ap.core.save(eng,folder/"adapter.safetensors")
    else:bill=None
    t1=time.monotonic();print("ready",round(t1-t0,2),flush=True)
    put(folder/"generations.json",l.generate(eng,ev,cap=CAP))
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=desc,bill=bill,hashes=base.assets(folder,bool(rows)),
         seconds=time.monotonic()-t0,prep_train_s=t1-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    docs,origin,w,panels,tasks,sig=context(m,s,a)
    folder=c.folder(1006,m,s,a,job);z=read(folder/"sealed.json")
    assert z["sig"]==sig and z["job"]==job and z["hashes"]==base.assets(folder,a in UPDATES)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ev,normal,design,desc=prep(tk,docs,origin,panels,tasks,s,a)
    assert desc==z["details"]
    if rows:l.checkbill(z["bill"],rows)
    else:assert z["bill"] is None
    gens=read(folder/"generations.json")
    assert len(gens)==len(ev)
    result=analyze(normal,design,[r.parse(l.answer(tk,item,cap=CAP)) for item in gens])
    result.update(model=m,seed=s,arm=a,details=desc,cost=l.summarize(rows),
        padded=z["bill"]["padded"] if rows else 0,seconds=z["seconds"],prep_train_s=z["prep_train_s"],
        inputs=sum(map(len,ev)),outputs=sum(map(len,gens)),peak=z["peak"])
    print(m,a,np.array(result["routine"]).mean(0),np.array(result["matrix"])[:,:,:,0].min(1).mean(0),flush=True)
    c.certify(folder,c.dest(1006,m,s,a),result,job)
def get(m,s,a):
    *_,sig=context(m,s,a)
    assert a in UPDATES
    path=c.dest(1006,m,s,a)/"checked.json";z=read(path)
    f=c.folder(1006,m,s,a,z["gpu"]);seal=read(f/"sealed.json")
    assert z["sealed"]==sha(f/"sealed.json") and z["summary"]==sha(path.with_name("summary.json"))
    assert seal["sig"]==sig and seal["hashes"]==base.assets(f,True)
    return f/"adapter.safetensors",[path,f/"sealed.json"]

def pre(m,s="99101"):
    docs,origin,w,panels,tasks,sig=context(m,s,"Cross")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    accepted,stat=base.verify_items(tk,docs,origin,s)
    for a in UPDATES:
        rows,data=trainset(tk,accepted,a)
        print(m,a,data["census"]["paired"],l.summarize(rows),flush=True)
    ids,normal,design,desc=details(tk,panels,tasks)
    for row,ix,panel in design:
        for w0 in (0,1):
            gold=answer(row,w0)
            ans=r.parse_text(d.form(gold["service"],d.teacher(gold),"H"))
            assert metric(row,w0,ans)[:4]==[1]*4 and metric(row,1-w0,ans)[0]==0
            stale=insert(gold["before"],row["role"],row["wrong"])
            assert metric(row,w0,r.parse_text(d.form(gold["service"],stale,"H")))[4]==1
    dummy=analyze(normal,design,[("",None)]*len(ids))
    assert not np.array(dummy["matrix"]).any()
    print(m,"passed",len(ids),desc["length"],flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
