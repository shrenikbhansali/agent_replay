"""Hold three-factor marginals fixed when bridging between teachers and within one request."""
import os,sys,sqlite3,time
from collections import Counter
from pathlib import Path
import teacher1128 as u
from teacher1128 import c,l,br,q,st,ROOT,origin,sha,read,hx,put,SEED,maps,color,d,receipt,ORDERS,t,f

HERE=Path(__file__).resolve()
EXTRA=ROOT/"src/parity1138.py"
DOC={n:ROOT/("notes/%d_pre.md"%n) for n in (1137,1138)}
LOCK={n:c.P/str(n)/"locked.json" for n in DOC}
ROLES={1137:("Bridge",),1138:("Named","Text")}
ARMS={1137:("B","F","S"),1138:("E","O","A")}
def ok(tab,i,o,role):
    return tab["selection"][role+o]["literal"][i]==tab["design"]["targets"][i]
def valid(tab,i,v,role):
    return all(ok(tab,i,o,role) for o in ORDERS if int(o[0]!=o[1])==v)
def design(choices,groups):
    counts={};degrees={};all_rows=[]
    for name,assign in choices.items():
        counts[name]=[sum(x[j] for x in assign) for j in range(4)]
        rows=[]
        for cols,group in zip(assign,groups,strict=True):
            data=[]
            for k,i in enumerate(group):
                assert i%4==k
                for code in ORDERS:
                    if int(code[0]!=code[1])==cols[k]:
                        cur,prev=divmod(k,2)
                        data.append([prev,cur,int(code[0]=="R"),int(code[1]=="R")])
            assert len(data)==8 and len(set(map(tuple,data)))==8
            rows.append([sorted(bits[:j]+bits[j+1:] for bits in data) for j in range(4)])
        degrees[name]=hx(rows);all_rows.append(rows)
    assert len(set(degrees.values()))==1 and len(set(map(hx,choices.values())))==len(choices)
    return dict(groups=groups,choices=choices,counts=counts,triples=next(iter(degrees.values())),
                complete=sum(len(set(map(tuple,x[0])))==8 for x in all_rows[0]))
def bridge(tables):
    locked=read(u.LOCK)
    assert u.make(tables)==locked["plan"]
    q0=locked["plan"];gr=q0["groups"]
    m,o=[q0["selected"]["Random"]["choices"][k] for k in "MO"]
    b=[[x if j in (0,3) else y for j,(x,y) in enumerate(zip(v,w,strict=True))] for v,w in zip(m,o,strict=True)]
    def changed(x,y):
        return sum(a!=b0 for v,w in zip(x,y,strict=True) for a,b0 in zip(v,w,strict=True))
    assert changed(m,b)==8 and changed(b,o)==67
    eligible=[]
    for j,(cols,ids) in enumerate(zip(b,gr,strict=True)):
        assert all(valid(z,i,v,"Named") for z in tables.values() for i,v in zip(ids,cols,strict=True))
        if cols==[0,1,1,0] and all(valid(tables["O"],i,1-v,"Named") for i,v in zip(ids,cols,strict=True)):
            eligible.append(j+1)
    assert eligible==[1,10,21,23,30,32,36,42,57,59]
    choices={k:[[1-v for v in vals] if j+1 in idx else vals for j,vals in enumerate(b)]
             for k,idx in (("B",[]),("F",eligible[:1]),("S",eligible))}
    assert changed(b,choices["F"])==4 and changed(b,choices["S"])==40
    spec=design(choices,gr)
    return dict(**spec,eligible=eligible,role="Named",source=hx(q0))
def parity(z,role):
    keys=z["design"]["keys"]
    eligible=[j for j in range(128) if all(ok(z,4*j+k,o,role) for k in range(4) for o in ORDERS)]
    assert len(eligible)==z["choices"][role]["all_edits"]==dict(Named=68,Text=47)[role]
    n=dict(Named=64,Text=46)[role]
    use=sorted(eligible,key=lambda i:hx([1138,role,keys[i]]))[:n]
    groups=[[4*i+j for j in range(4)] for i in use]
    odd=set(sorted(use,key=lambda i:hx([1138,"balance",role,keys[i]]))[:n//2])
    choices={}
    for k,pick in (("E",set()),("O",set(use)),("A",odd)):
        choices[k]=[[int(j in (1,2))^int(i in pick) for j in range(4)] for i in use]
    spec=design(choices,groups)
    assert spec["complete"]==n and all(v==[n,0,0,n] if k=="O" else v==[0,n,n,0] if k=="E" else v==[n//2]*4
        for k,v in spec["counts"].items())
    return dict(**spec,role=role,eligible=len(eligible),source=hx(keys))
def histories(n,pins,redo=False):
    if n==1137:
        task,ref,tables=u.history(pins,redo)
        spec={"Bridge":bridge(tables)}
    else:
        task,ref,table=t.history("o332",pins,redo)
        tables={"O":table}
        spec={role:parity(table,role) for role in ROLES[n]}
    return task,ref,tables,spec
def files(n):
    return c.pins([HERE,DOC[n],u.HERE,u.DOC,u.LOCK,f.HERE,t.HERE,origin.HERE,
                   origin.base.HERE,Path(st.__file__),Path(l.__file__),*([] if n==1137 else [EXTRA])])
def lock(n):
    pins=files(n)
    task,ref,tables,plans=histories(n,pins,True)
    print(n,[(k,x["counts"],x["complete"]) for k,x in plans.items()],flush=True)
    st.export(LOCK[n],dict(plans=plans,job=os.environ["SLURM_JOB_ID"],pins=pins))
def context(n,m,s,a):
    label=a[:-1];arm=a[-1]
    assert label in ROLES[n] and arm in ARMS[n] and s==SEED
    assert m in u.STUDENTS or (label=="Named" and m in ("ms24","o332"))
    pins=maps.files(m);pins.update(files(n));pins.update(c.pins([LOCK[n]]))
    book=read(LOCK[n])
    assert all(sha(ROOT/k)==v for k,v in book["pins"].items())
    task,ref,tables,spec=histories(n,pins)
    assert spec==book["plans"]
    return task,ref,tables,dict(study=n,model=m,seed=s,arm=a,plan=spec[label],files=pins)
def prompts(tk,task,role):
    if role=="Named":return u.prompts(tk,task)
    assert role=="Text"
    seq=d.sequence(task,"Dual");inputs=[];idx={};checks={};fixed={}
    for o in ORDERS:
        key=role+o+"_Dual"
        text=[origin.changed(r,role,o) for r in seq]
        ids=l.inputs(tk,text)
        hist=hx([sorted(x) for x in ids])
        assert fixed.setdefault("hist",hist)==hist
        checks[key]=dict(prompts=hx(text),inputs=hx(ids),hist=hist)
        idx[key]=list(range(len(inputs),len(inputs)+len(ids)));inputs.extend(ids)
    assert len(set(map(tuple,inputs)))==len(inputs)==6400 and max(map(len,inputs))+maps.CAP<=4096
    return inputs,idx,checks
def bank(n,tk,task,tables,plan):
    if n==1137:return u.bank(tk,task,tables,plan)
    return f.bank(tk,task,tables["O"],dict(chosen=plan["groups"],role=plan["role"]))[:3]
def assign(bank0,tables,sig):
    plan=sig["plan"];arm=sig["arm"][-1]
    flags=plan["choices"][arm]
    rows,info=f.assign((*bank0,flags),"Mix")
    assert info["orders"]==flags and info["changes"]==sum(plan["counts"][arm])
    use=[]
    for step in rows:
        for key,prompt,y,w in step:
            if w:
                num,code=key.split("_")
                assert w==1. and ok(tables["O"],int(num),code,plan["role"])
                if arm=="B":assert ok(tables["M"],int(num),code,plan["role"])
                use.append(key)
    assert hx(use)==info["retained"] and len(use)==8*len(plan["groups"])
    return rows,info
def prepare(n,tk,task,ref,tables,sig):
    plan=sig["plan"]
    rows,meta=assign(bank(n,tk,task,tables,plan),tables,sig)
    ids,ptr,tests=prompts(tk,task,plan["role"])
    return rows,ids,ptr,dict(**meta,tests=tests,eval=hx(ids),ptr=hx(ptr))
def run(n,m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];tic=time.monotonic()
    v=context(n,m,s,a);sig=v[-1]
    assert not c.dest(n,m,s,a).exists()
    out=c.folder(n,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,s,out,None);initial=color.initial(r)
    rows,ids,ptr,info=prepare(n,q.r.CachedSize(r.tok),*v)
    start=time.monotonic();bill=l.train(r,rows);trained=color.initial(r);finish=time.monotonic()
    assert initial!=trained
    raw=[]
    for j in range(0,len(ids),1600):
        raw.extend(l.generate(r,ids[j:j+1600],cap=maps.CAP))
        print(m,a,len(raw),round(time.monotonic()-tic,2),flush=True)
    assert len(raw)==6400
    put(out/"predictions.json",raw);put(out/"pointers.json",ptr)
    assert context(n,m,s,a)[-1]==sig
    put(out/"sealed.json",dict(sig=sig,job=job,hashes=origin.base.assets(out),initial=initial,trained=trained,
        steps=hx(rows),details=info,bill=bill,seconds=time.monotonic()-tic,train=finish-start,
        peak=torch.cuda.max_memory_allocated()),True)
def verify(n,job,m,s,a):
    v=context(n,m,s,a);sig=v[-1]
    out=c.folder(n,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["sig"]==sig and seal["hashes"]==origin.base.assets(out) and seal["job"]==job
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,ptr,info=prepare(n,tk,*v)
    assert info==seal["details"] and seal["steps"]==hx(rows) and ptr==read(out/"pointers.json")
    l.checkbill(seal["bill"],rows)
    raw=read(out/"predictions.json")
    assert len(raw)==len(ids)
    panels,images=origin.base.expand(tk,v[0],v[1],raw,ptr)
    body=dict(panels=panels,details=info,padded=seal["bill"]["padded"],
           **{k:seal[k] for k in ("steps","initial","trained","seconds","train")})
    receipt.register(out,n,job,m,s,a,body,images)
def pre(n,m):
    for label in ROLES[n]:
        if label=="Text" and m not in u.STUDENTS:continue
        v=context(n,m,SEED,label+ARMS[n][0])
        task,ref,tables,sig=v;tk=q.r.CachedSize(c.get_tokenizer(m))
        plan=sig["plan"];b=bank(n,tk,task,tables,plan)
        ids,ptr,meta=prompts(tk,task,plan["role"])
        control={};different=set()
        for arm in ARMS[n]:
            rows,info=assign(b,tables,dict(sig,arm=label+arm))
            for k in ("fixed","cost"):assert control.setdefault(k,info[k])==info[k]
            different.add(hx(rows))
        assert len(different)==3
        if n==1137:
            old=st.check(1128,m,SEED,"RandomM",{})
            assert all(old["details"][k]==value for k,value in control.items())
            assert old["details"]["tests"]==meta and old["details"]["eval"]==hx(ids)
        print("passed",n,m,label,control["cost"],len(ids),flush=True)
def cli(n):
    {"lock":lock,"pre":pre,"run":run,"verify":verify}[sys.argv[1]](n,*sys.argv[2:])
if __name__=="__main__":cli(1137)
