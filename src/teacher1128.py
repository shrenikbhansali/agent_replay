"""Can two tutors transmit distinct errors through the pairings of approved paraphrases alone?"""
from pathlib import Path
import os,sys,time,sqlite3
import read1121 as f
from read1121 import c,l,br,q,st,ROOT,origin,sha,read,hx,put,SEED,maps,color,d,receipt,ORDERS,t
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1128_pre.md"
LOCK=c.P/"1128"/"locked.json"
TEACHERS={"M":"ms24","O":"o332"}
STUDENTS=("o37","gr8","olmo7","olmo13","phi14")
POLICIES=("Random","Prefer")
def make(tables):
    targets=tables["M"]["design"]["targets"]
    keys=tables["M"]["design"]["keys"]
    assert len(targets)==len(keys)*4==512
    ok={};valid={}
    for key,tab in tables.items():
        assert keys==tab["design"]["keys"] and targets==tab["design"]["targets"]
        ok[key]=[[tab["selection"]["Named"+o]["literal"][i]==target for o in ORDERS]
                 for i,target in enumerate(targets)]
        valid[key]=[[a and d0,b and c0] for a,b,c0,d0 in ok[key]]
    available=[i for i in range(512) if all(any(v[i]) for v in valid.values())]
    slots=[]
    for k in range(4):
        cur,prev=divmod(k,2)
        cols=[i for i in available if i%4==k]
        cols.sort(key=lambda i:hx([1128,"record",cur,prev,keys[i//4]]))
        assert len(cols)>=64
        slots.append(cols)
    groups=[list(v) for v in zip(*[x[:64] for x in slots],strict=True)]
    ordered=[i for x in groups for i in x]
    assert len(groups)==64 and len(ordered)==len(set(ordered))==256
    selected={}
    for policy in POLICIES:
        preferred=[1 if policy=="Prefer" else int(hx([1128,"pair",*divmod(i%4,2),keys[i//4]]),16)%2 for i in ordered]
        choices={};counts={}
        for key,matrix in valid.items():
            chosen=[v if matrix[i][v] else 1-v for v,i in zip(preferred,ordered,strict=True)]
            assert all(matrix[i][v] for v,i in zip(chosen,ordered,strict=True))
            choices[key]=[chosen[j:j+4] for j in range(0,256,4)]
            counts[key]=[sum(chosen[j::4]) for j in range(4)]
        mismatch=[]
        for j,(i,pre) in enumerate(zip(ordered,preferred,strict=True)):
            a,b=[choices[key][j//4][j%4] for key in TEACHERS]
            assert (a!=b)==(valid["M"][i][pre]!=valid["O"][i][pre])
            if a!=b:mismatch.append(i)
        assert mismatch
        selected[policy]=dict(preferences=hx(preferred),choices=choices,counts=counts,
            differs=len(mismatch),where=[sum(i%4==k for i in mismatch) for k in range(4)])
    return dict(candidates=list(map(len,slots)),groups=groups,edits=len(set(i//4 for i in ordered)),
          labels=hx([targets[i] for i in ordered]),eligibility=hx(ok),selected=selected)
def history(pins,audit=False):
    tables={}
    fixed={}
    for key,teacher in TEACHERS.items():
        task,ref,tables[key]=t.history(teacher,pins,audit)
        for k,v in dict(wave=hx(task["wave"]),test=hx(task["Dual"])).items():assert fixed.setdefault(k,v)==v
    return task,ref,tables
def lock():
    pins=c.pins([HERE,DOC,t.HERE,t.DOC,f.HERE,origin.HERE,Path(st.__file__)])
    task,ref,tables=history(pins,True)
    plan=make(tables)
    print(plan["candidates"],plan["edits"],[(k,p["counts"],p["differs"],p["where"]) for k,p in plan["selected"].items()],flush=True)
    st.export(LOCK,dict(job=os.environ["SLURM_JOB_ID"],pins=pins,plan=plan))
def context(m,s,a):
    assert m in STUDENTS and s==SEED and a[:-1] in POLICIES and a[-1] in TEACHERS
    pins=maps.files(m)
    lock=read(LOCK);pins.update(c.pins([HERE,DOC,LOCK,origin.base.HERE,f.HERE,t.HERE,origin.HERE,Path(st.__file__)]))
    task,ref,tables=history(pins)
    assert all(sha(ROOT/k)==v for k,v in lock["pins"].items())
    plan=make(tables);assert plan==lock["plan"]
    return task,ref,tables,dict(model=m,seed=s,arm=a,files=pins,plan=plan)
def prompts(tk,task):
    seq=d.sequence(task,"Dual");inputs=[];idx={};checks={};fixed={}
    for o in ORDERS:
        key="Named"+o+"_Dual"
        text=[origin.changed(r,"Named",o) for r in seq]
        ids=l.inputs(tk,text)
        hist=hx([sorted(x) for x in ids])
        assert fixed.setdefault("hist",hist)==hist
        checks[key]=dict(prompts=hx(text),inputs=hx(ids),hist=hist)
        idx[key]=list(range(len(inputs),len(inputs)+len(ids)));inputs.extend(ids)
    assert len(set(map(tuple,inputs)))==len(inputs)==6400 and max(map(len,inputs))+maps.CAP<=4096
    return inputs,idx,checks
def bank(tk,task,tables,plan):
    seq=d.sequence(task,"wave")
    groups=plan["groups"]
    b=[];targets=[];literal=[];semantic=[]
    for group in groups:
        step=[]
        for k,i in enumerate(group):
            r=seq[i]
            assert r[2:]==divmod(k,2) or list(r[2:])==list(divmod(k,2))
            y=d.form(d.intended(*r[:3]));literal.extend([hx(y)]*2);semantic.extend([[i,*r[2:]]]*2)
            for o in ORDERS:
                text=origin.changed(r,"Named",o)
                for tab in tables.values():
                    assert tab["design"]["targets"][i]==hx(y)
                    assert tab["design"]["plans"]["Named"+o]["prompts"][i]==hx(text)
                step.append((str(i)+"_"+o,text,y,1.))
        b.append(step)
    packs=l.tokenize(tk,b);order=[]
    for step,group in zip(packs,groups,strict=True):
        assert len(step)==16
        for k,i in enumerate(group):
            block=step[k*4:k*4+4]
            assert len({tuple(sorted(row[1])) for row in block})==len({tuple(row[2]) for row in block})==1
            out=l.answer(tk,block[0][2],cap=maps.CAP)
            assert out["stopped"] and not out["special"] and hx(out["text"])==tables["M"]["design"]["targets"][i]
            targets.extend([hx(block[0][2])]*2)
            order.extend([[i,x] for x in ("F","R")])
    assert hx(literal[::2])==plan["labels"]
    fixed=dict(n=64,physical=hx(packs),semantic=hx(semantic),order=hx(order),targets=hx(targets),literal=hx(literal))
    return packs,groups,fixed
def assign(bank0,tables,plan,a):
    policy,teacher=a[:-1],a[-1]
    pairs=plan["selected"][policy]["choices"][teacher]
    rows,meta=f.assign((*bank0,pairs),"Mix")
    assert meta["orders"]==pairs and meta["changes"]==sum(plan["selected"][policy]["counts"][teacher])
    used=[]
    for step in rows:
        for key,p,y,w in step:
            i,o=key.split("_");i=int(i)
            if w:
                assert w==1. and tables[teacher]["selection"]["Named"+o]["literal"][i]==tables[teacher]["design"]["targets"][i]
                used.append(key)
    assert len(used)==512 and hx(used)==meta["retained"]
    return rows,meta
def prepare(tk,task,ref,tables,sig):
    info=sig["plan"];a=sig["arm"]
    rows,meta=assign(bank(tk,task,tables,info),tables,info,a)
    ids,ptr,tests=prompts(tk,task)
    return rows,ids,ptr,dict(**meta,tests=tests,eval=hx(ids),ptr=hx(ptr))
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];tic=time.monotonic()
    v=context(m,s,a);sig=v[-1]
    assert not c.dest(1128,m,s,a).exists()
    out=c.folder(1128,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,s,out,None);initial=color.initial(r)
    rows,ids,ptr,info=prepare(q.r.CachedSize(r.tok),*v)
    start=time.monotonic();bill=l.train(r,rows);trained=color.initial(r);finish=time.monotonic()
    assert initial!=trained
    raw=[]
    for j in range(0,len(ids),1600):
        raw.extend(l.generate(r,ids[j:j+1600],cap=maps.CAP))
        print(m,a,len(raw),round(time.monotonic()-tic,2),flush=True)
    assert len(raw)==6400
    put(out/"predictions.json",raw);put(out/"pointers.json",ptr)
    assert context(m,s,a)[-1]==sig
    put(out/"sealed.json",dict(sig=sig,job=job,hashes=origin.base.assets(out),initial=initial,trained=trained,
        steps=hx(rows),details=info,bill=bill,seconds=time.monotonic()-tic,train=finish-start,
        peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    v=context(m,s,a);sig=v[-1]
    out=c.folder(1128,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["sig"]==sig and seal["hashes"]==origin.base.assets(out) and seal["job"]==job
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,ptr,info=prepare(tk,*v)
    assert info==seal["details"] and seal["steps"]==hx(rows) and ptr==read(out/"pointers.json")
    l.checkbill(seal["bill"],rows)
    raw=read(out/"predictions.json")
    assert len(raw)==len(ids)
    panels,images=origin.base.expand(tk,v[0],v[1],raw,ptr)
    body=dict(panels=panels,details=info,padded=seal["bill"]["padded"],
           **{k:seal[k] for k in ("steps","initial","trained","seconds","train")})
    receipt.register(out,1128,job,m,s,a,body,images)
def pre(m):
    task,ref,tables,sig=context(m,SEED,"RandomM")
    tk=q.r.CachedSize(c.get_tokenizer(m));plan=sig["plan"]
    b=bank(tk,task,tables,plan)
    z=set();control={}
    for policy in POLICIES:
        for label in TEACHERS:
            rows,meta=assign(b,tables,plan,policy+label)
            for k in ("cost","fixed"):assert control.setdefault(k,meta[k])==meta[k]
            z.add(hx(rows))
    assert len(z)==4
    print("passed",m,control["cost"],len(prompts(tk,task)[0]),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify,"lock":lock}[sys.argv[1]](*sys.argv[2:])
