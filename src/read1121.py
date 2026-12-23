"""Credit pairs of two true position declarations while holding all semantic trials fixed."""
import os,time,sqlite3,sys
from pathlib import Path
from collections import Counter
import clauses1120 as t
from clauses1120 import c,l,br,q,st,ROOT,origin,sha,read,hx,put,SEED,maps,color,d,receipt,ORDERS
HERE=Path(__file__).resolve()
DOC=t.NEXT
LOCK=c.P/"1120"/"locked.json"
ARMS=("Same","Different","Mix")
FORMS=("Seen","New")

def context(m,s,a):
    assert s==SEED and a in ARMS and m in read(origin.REFERENCE)["students"]
    z=read(LOCK);teacher,role=z["chosen"]
    pins=c.pins([HERE,DOC,LOCK,t.HERE,t.DOC,origin.HERE,origin.REFERENCE,origin.base.HERE,Path(l.__file__)])
    assert all(sha(ROOT/k)==v for k,v in z["pins"].items())
    task,ref,proof=t.history(teacher,pins)
    gate=z["candidates"][teacher][role]
    assert proof["choices"][role]==gate and gate["usable"]
    assert z["passing"][0]==z["chosen"]
    sig=dict(files=pins,model=m,seed=s,arm=a,teacher=teacher,role=role,chosen=gate["groups"])
    return task,ref,proof,sig

def schedule(n):
    assert 16<=n<=64 and n%2==0
    order=sorted(range(n),key=lambda j:hx([1121,j]))
    x=[None]*n
    for j in range(n//2):
        a,b=order[2*j:2*j+2]
        chosen=sorted(range(4),key=lambda k:hx([1121,j,k]))[:2]
        x[a]=[int(k not in chosen) for k in range(4)]
        x[b]=[int(k in chosen) for k in range(4)]
    assert all(sum(step)==2 for step in x)
    assert all(sum(row[k] for row in x)==n//2 for k in range(4))
    return x

def altered(rec,role,order):
    text=origin.changed(rec,role,order)
    for _,client,o in zip(("Previous","Current"),(rec[3],rec[2]),order,strict=True):
        orig=origin.wording(client,role,o)
        label=d.heading(client).split(". ",1)[0]+". " if role=="Named" else ""
        axes=["longitude","latitude"][::1 if client==0 else -1]
        sentences=["The "+axis+" occupies slot "+str(i+1)+"." for i,axis in enumerate(axes)]
        replacement=label+"In each corner the fields are specified as follows. "+" ".join(sentences[::1 if o=="F" else -1])
        assert orig in text
        text=text.replace(orig,replacement,1)
    assert "Position " not in text and text.count(" occupies slot ")==4
    return text

def prompts(tk,task,role):
    seq=d.sequence(task,"Dual")
    texts={"Full_Dual":[d.prompt(*rec) for rec in seq]}
    for name,fn in zip(FORMS,(origin.changed,altered),strict=True):
        for order in ORDERS:texts[name+order+"_Dual"]=[fn(rec,role,order) for rec in seq]
    x=[];idx={};meta={};hist={}
    for key,lines in texts.items():
        assert len(set(lines))==len(lines)==1600
        raw=l.inputs(tk,lines)
        assert max(map(len,raw))+maps.CAP<=4096
        dig=hx([sorted(v) for v in raw])
        if key!="Full_Dual":
            k=key.split("_")[0][:-2]
            assert hist.setdefault(k,dig)==dig
        idx[key]=list(range(len(x),len(x)+len(raw)))
        meta[key]=dict(prompts=hx(lines),inputs=hx(raw),total=sum(map(len,raw)),hist=dig)
        x.extend(raw)
    assert len(x)==len(set(map(tuple,x)))==14400
    return x,idx,meta

def bank(tk,task,proof,sig):
    groups=sig["chosen"];role=sig["role"]
    n=len(groups);records=d.sequence(task,"wave")
    mix=schedule(n)
    build=[];literal=[];protocol=[];targets=[]
    for j,group in enumerate(groups):
        step=[]
        for k,i in enumerate(group):
            x,w,cur,prev=records[i]
            assert (cur,prev)==divmod(k,2)
            y=d.form(d.intended(x,w,cur))
            assert hx(y)==proof["design"]["targets"][i]
            for code in ORDERS:
                txt=origin.changed(records[i],role,code)
                assert proof["design"]["plans"][role+code]["prompts"][i]==hx(txt)
                assert proof["selection"][role+code]["literal"][i]==hx(y)
                step.append((str(i)+"_"+code,txt,y,1.))
            literal.extend([hx(y),hx(y)])
            protocol.extend([[i,cur,prev]]*2)
        build.append(step)
    packs=l.tokenize(tk,build)
    hist=[];seq=[];current=[];prior=[]
    for j,step in enumerate(packs):
        assert len(step)==16
        for k,i in enumerate(groups[j]):
            block=step[k*4:k*4+4]
            assert len({tuple(sorted(row[1])) for row in block})==1
            assert len({tuple(row[2]) for row in block})==1
            out=l.answer(tk,block[0][2],cap=maps.CAP)
            assert out["stopped"] and not out["special"] and hx(out["text"])==proof["design"]["targets"][i]
            assert max(len(v[1])+len(v[2]) for v in block)<=4096
            targets.extend([hx(block[0][2])]*2)
            hist.append(hx(sorted(block[0][1])))
            seq.extend([[i,x] for x in ("F","R")])
            current.append(hx([block[u][1] for u in (0,1)]))
            prior.append(hx([block[u][1] for u in (0,2)]))
    fixed=dict(n=n,physical=hx(packs),request=hx(groups),semantic=hx(protocol),literal=hx(literal),targets=hx(targets),
             order=hx(seq),current=hx(current),prior=hx(prior),hist=hx(hist),schedule=hx(mix),records=len(hist))
    return packs,groups,fixed,mix

def assign(bank0,arm):
    packs,groups,fixed,mix=bank0;n=len(groups)
    assert arm in ARMS
    rows=[];retained=[];flags=[];targets=[];prior=[];protocol=[];current=[]
    for j,step in enumerate(packs):
        row=[];orders=[]
        for k,i in enumerate(groups[j]):
            v=mix[j][k] if arm=="Mix" else int(arm=="Different")
            orders.append(v);active=[]
            for h,code in enumerate(ORDERS):
                key,p,a,w=step[k*4+h];assert key==str(i)+"_"+code
                w=float(int(code[0]!=code[1])==v)
                row.append((key,p,a,w))
                if w:
                    active.append(code);targets.append(hx(a));retained.append(key)
                    protocol.append([i,*divmod(k,2)])
            assert sorted(x[1] for x in active)==[x[0] for x in active]==["F","R"]
            prior.extend([[i,x[0]] for x in active])
            current.extend([[i,x] for x in sorted(v[1] for v in active)])
        rows.append(row);flags.append(orders)
    assert hx(prior)==hx(current)==fixed["order"] and hx(targets)==fixed["targets"]
    assert hx(protocol)==fixed["semantic"] and len(set(retained))==len(retained)==8*n
    cost=l.summarize(rows)
    assert cost["steps"]==n and cost["n"]==16*n and cost["mass"]==cost["nonzero"]==8*n
    return rows,dict(fixed=fixed,cost=cost,retained=hx(retained),orders=flags,changes=sum(map(sum,flags)))

def prepare(tk,task,proof,sig):
    bank0=bank(tk,task,proof,sig)
    rows,info=assign(bank0,sig["arm"])
    ids,ptr,checks=prompts(tk,task,sig["role"])
    return rows,ids,ptr,dict(**info,tests=checks,eval=hx(ids),ptr=hx(ptr))
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];tic=time.monotonic()
    task,ref,proof,sig=context(m,s,a)
    assert not c.dest(1121,m,s,a).exists()
    out=c.folder(1121,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,s,out,None);initial=color.initial(r)
    rows,ids,ptr,info=prepare(q.r.CachedSize(r.tok),task,proof,sig)
    print(m,a,info["cost"],len(ids),initial,flush=True)
    start=time.monotonic();bill=l.train(r,rows);trained=color.initial(r)
    assert initial!=trained
    finish=time.monotonic()
    raw=[]
    for j in range(0,len(ids),1600):
        raw.extend(l.generate(r,ids[j:j+1600],cap=maps.CAP))
        print(m,a,len(raw),round(time.monotonic()-tic,2),flush=True)
    assert len(raw)==len(ids)
    put(out/"predictions.json",raw);put(out/"pointers.json",ptr)
    assert sig==context(m,s,a)[3]
    put(out/"sealed.json",dict(sig=sig,job=job,hashes=origin.base.assets(out),initial=initial,trained=trained,
        steps=hx(rows),details=info,bill=bill,seconds=time.monotonic()-tic,train=finish-start,
        peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    task,ref,proof,sig=context(m,s,a)
    out=c.folder(1121,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["sig"]==sig and seal["hashes"]==origin.base.assets(out) and seal["job"]==job
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,ptr,info=prepare(tk,task,proof,sig)
    assert info==seal["details"] and seal["steps"]==hx(rows)
    assert ptr==read(out/"pointers.json")
    l.checkbill(seal["bill"],rows)
    raw=read(out/"predictions.json")
    assert len(raw)==len(ids)
    panels,images=origin.base.expand(tk,task,ref,raw,ptr)
    body=dict(panels=panels,details=info,padded=seal["bill"]["padded"],
           **{k:seal[k] for k in ("steps","initial","trained","seconds","train")})
    receipt.register(out,1121,job,m,s,a,body,images)

def pre(m,mode="actual"):
    tk=q.r.CachedSize(c.get_tokenizer(m))
    if mode=="actual":
        task,ref,proof,sig=context(m,SEED,"Same")
    elif mode=="synthetic":
        task,ref=origin.d.checked()
        _,info=t.design(tk,task)
        selection={key:dict(literal=info["targets"]) for key in t.NAMES}
        proof=dict(design=info,selection=selection)
        choice=t.decisions(info,selection)
        sig=dict(chosen=choice["Text"]["groups"],role="Text")
        assert len(prompts(tk,task,"Named")[0])==14400
    else:raise ValueError(mode)
    bank0=bank(tk,task,proof,sig)
    sets=set();fixed={};check={}
    for arm in ARMS:
        rows,details=assign(bank0,arm)
        sets.add(hx(rows))
        for key in ("fixed","cost"):assert fixed.setdefault(key,details[key])==details[key]
        counters=[]
        for batch in rows:
            counts=Counter()
            for i,pi,y,w in batch:
                if w:counts.update(pi)
            counters.append(sorted(counts.items()))
        assert check.setdefault("hist",counters)==counters
        assert details["changes"]==dict(Same=0,Mix=2,Different=4)[arm]*len(rows)
    assert len(sets)==3
    ids,ptr,meta=prompts(tk,task,sig["role"])
    assert sorted(i for a in ptr.values() for i in a)==list(range(14400))
    print("passed",m,mode,sig["role"],len(rows),len(ids),fixed["cost"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

