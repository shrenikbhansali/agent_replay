"""Interleave orderings of source records. Keep every approved emitted token."""
import os,sys,time,sqlite3,itertools,json
from pathlib import Path
from collections import Counter
import numpy as np
import mix1043 as base
from mix1043 import p,d,c,br,l,q,ROOT,hx,read,put,sha,CAP,parse,ap
DOC=ROOT/"notes/1044_pre.md"
ARMS=("T","I","Switch","Uniform","Aligned","Cross","Isolate")
def context(m,s,a):
    assert a in ARMS
    sets,w,folder,files=base.verified(m,s)
    return sets,w,folder,dict(model=m,seed=s,arm=a,files={**files,**c.pins([Path(__file__),DOC,ROOT/"notes/1044_token_check.md"])})

def allocations(y,a):
    assert len(y)==4 and all(v in (0,1) for v in y)
    n=sum(y);assert n>0
    assign=[]
    for j,bit in enumerate(y):
        h,u=d.ORDER[j]
        row=[0]*4
        if bit:
            if a=="I":
                for k,t in enumerate(y):row[2*h+k%2]+=t*(12//n)
            elif a=="Switch" and tuple(y)==(1,0,0,1):row[j^1]=12
            elif a=="Uniform":row=[3]*4
            elif a=="Aligned":row=[6,0,0,6]
            elif a=="Cross":row=[0,6,6,0]
            else:
                assert a in ("T","Switch","Isolate")
                row[j]=12
        assert sum(row)==12*bit
        assign.append(row)
    mat=np.asarray(assign,int)
    v=mat.sum(0).reshape(2,2);old=np.array(y,int).reshape(2,2)*12
    if a in ("T","I","Switch","Isolate"):
        assert all(np.array_equal(v.sum(axis),old.sum(axis)) for axis in (0,1))
        for j,line in enumerate(assign):assert all(not t or j//2==k//2 for k,t in enumerate(line))
    if a=="I":assert np.array_equal(v*(12*n),np.outer(old.sum(1),old.sum(0)))
    if a=="Switch":assert sorted(v.flat)==sorted(old.flat)
    if a in ("Cross","Aligned","Uniform"):
        assert np.all(v.sum(0)==n*6) and np.all(v.sum(1)==n*6)
    return assign

def setup(tk,xs,seq,gens,grades,s):
    ids=[i for i,row in enumerate(grades["values"]["exact"]) if sum(row)]
    ids.sort(key=lambda i:hx(["1044order",s,xs[i]["x"]["key"]]))
    assert len(ids)==len(set(ids)) and len(ids)>0
    isolated=l.inputs(tk,[d.data.prompt(xs[i]["x"]) for i in ids])
    items=[];log=[];hist=[];seals=[]
    for z,i in enumerate(ids):
        rec=xs[i];key=rec["x"]["key"];y=grades["values"]["exact"][i]
        prompts=seq[i*4:i*4+4]
        assert len(set(tuple(v) for v in prompts))==4
        counts=[Counter(row) for row in prompts]
        assert counts[0]+counts[3]==counts[1]+counts[2]
        answers={}
        for j,bit in enumerate(y):
            raw=gens[4*i+j]
            prop=parse(l.answer(tk,raw,cap=CAP))
            assert int(d.grade(rec,prop)["exact"])==bit
            if bit:
                assert raw[-1]==tk.eos_token_id and max(map(len,prompts+[isolated[z]]))+len(raw)<=4096
                answers.setdefault(tuple(raw),[]).append(j)
                log.append([key,j,raw])
        assert 1<=len(answers)<=sum(y)
        hist.append([key,[sorted(h.items()) for h in counts],sum(y)])
        seals.append([key,[(j,tuple(tag)) for j,tag in answers.items()]])
        items.append((key,prompts,isolated[z],answers,y))
    n=sum(sum(y) for key,ps,o,a,y in items)
    assert n==len(log)==int(np.sum(grades["values"]["exact"]))
    return items,dict(n=n,distinct=sum(len(t[3]) for t in items),covered=len(ids),targets=hx(log),
                      boundary=sum(any(t!=m[0] for t in m) for _,m,_ in hist),
                      ordered=hx(seals),tokenproof=hx(hist),patterns=dict(Counter("".join(map(str,t[4])) for t in items)))

def trainset(items,a):
    steps=[];base_sig=[];exposure=[];weighted=[];missing=0;changed=0;targets=[];tokenbills=[];paid=0
    for pos in range(0,len(items),4):
        step=[];gold=0
        for key,ps,isolated,answers,y in items[pos:pos+4]:
            mat=allocations(y,a)
            gold+=sum(y)
            raw=np.asarray(mat,int).sum(0).tolist()
            if a!="Isolate":
                baseline=[12*t for t in y] if a in ("T","I","Switch") else [3*sum(y)]*4
                def cost_by_token(credit):
                    terms=Counter()
                    for v,u in zip(ps,credit,strict=True):
                        if u:
                            for key0,count in Counter(v).items():terms[key0]+=count*u
                    return terms
                counts=cost_by_token(raw)
                assert counts==cost_by_token(baseline)
                tokenbills.append(hx(sorted(counts.items())))
                paid+=sum(counts.values())
                exposure.append(raw)
                changed+=int(raw!=[12*t for t in y])
                missing+=sum(w for w,t in zip(raw,y,strict=True) if not t)
            for i,(target,orig) in enumerate(answers.items()):
                w=[sum(mat[j][col] for j in orig) for col in range(4)]
                assert sum(w)==12*len(orig)
                targets.append((key,hx(list(target)),sum(w)))
                if a=="Isolate":rows=[(isolated,sum(w))]
                else:rows=zip(ps,w,strict=True)
                for k,(prompt,mass) in enumerate(rows):
                    name=key+"_"+str(i)+"_"+str(k)
                    step.append((name,prompt,list(target),mass/12))
                    weighted.append([name,mass])
        assert np.isclose(sum(t[3] for t in step),gold)
        base_sig.append(hx([r0[:3] for r0 in step]));steps.append(step)
    stats=l.summarize(steps)
    assert abs(stats["mass"]-sum(sum(row[-1]) for row in items))<1.e-9
    if a in ("T","Switch"):assert stats["nonzero"]==int(round(stats["mass"]))
    return steps,dict(common=hx(base_sig),weights=hx(weighted),credit=hx(targets),changed=changed,missed=missing/12,
                      weighted_token_hash=hx(tokenbills),weighted_input=paid/12 if a!="Isolate" else None,
                      exposure=None if a=="Isolate" else np.sum(exposure,axis=0).tolist(),step_hash=hx(steps))

def prep(tk,sets,folder,m,s,a):
    parent=read(c.dest(1043,m,s,"B")/"summary.json")
    xs=sets["practice"]
    raw=read(folder/"generations.json")["practice"]
    seq,info=base.encode(tk,xs,False)
    assert parent["details"]["practice"]==info
    grades=base.grade(tk,xs,raw,False)
    assert parent["panels"]["practice"]==grades
    items,summary=setup(tk,xs,seq,raw,grades,s)
    steps,details=trainset(items,a)
    panels={};inputs={}
    for k in ("Natural","A"):
        inputs[k],panels[k]=base.encode(tk,sets[k])
        assert panels[k]==parent["details"][k]
    return steps,inputs,dict(**details,practice=info,eval=panels,collect=summary)

def assets(folder):return {**base.assets(folder),**c.pins([folder/"adapter.safetensors"])}
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    sets,w,parent,sig=context(m,s,a)
    assert not c.dest(1044,m,s,a).exists()
    folder=c.folder(1044,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,panels,details=prep(q.r.CachedSize(engine.tok),sets,parent,m,s,a)
    print(m,a,l.summarize(rows),details["changed"],details["exposure"],flush=True)
    bill=l.train(engine,rows)
    ap.core.save(engine,folder/"adapter.safetensors")
    t1=time.monotonic();print("trained",a,round(t1-t0,2),flush=True)
    gens={}
    for k,seq in panels.items():
        gens[k]=l.generate(engine,seq,cap=CAP)
        print(k,len(seq),round(time.monotonic()-t0,2),flush=True)
    put(folder/"generations.json",gens)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,bill=bill,hashes=assets(folder),
           seconds=time.monotonic()-t0,prep_train_s=t1-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    sets,w,parent,sig=context(m,s,a)
    folder=c.folder(1044,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,inputs,details=prep(tk,sets,parent,m,s,a)
    assert details==z["details"]
    l.checkbill(z["bill"],rows)
    out=read(folder/"generations.json")
    assert set(inputs)==set(out)=={"Natural","A"}
    panels={k:base.grade(tk,sets[k],gens) for k,gens in out.items()}
    for k,v in panels.items():print(a,k,np.mean(v["values"]["exact"],axis=0),np.mean(v["values"]["copied"],axis=0),flush=True)
    c.certify(folder,c.dest(1044,m,s,a),dict(model=m,seed=s,arm=a,details=details,panels=panels,
       cost=l.summarize(rows),padded=z["bill"]["padded"],seconds=z["seconds"],peak=z["peak"],prep_train_s=z["prep_train_s"]),job)

def checkset(items,summary,m):
    tracked={};prior=None
    for y in itertools.product((0,1),repeat=4):
        if sum(y):
            for a in ARMS:allocations(y,a)
    for a in ARMS:
        steps,info=trainset(items,a);bill=l.summarize(steps)
        assert abs(bill["mass"]-summary["n"])<1.e-9
        assert len(steps)==(len(items)+3)//4
        if a=="T":prior=info
        assert info["credit"]==prior["credit"]
        if a!="Isolate":
            assert info["common"]==prior["common"]
            side="as_seen" if a in ("T","Switch","I") else "balanced"
            assert tracked.setdefault(side,info["weighted_token_hash"])==info["weighted_token_hash"]
        if a in ("T","Switch","I"):
            arr=np.array(info["exposure"]).reshape(2,2)
            for h in (0,1):
                assert tracked.setdefault(h,arr.sum(h).tolist())==arr.sum(h).tolist()
        if a in ("Aligned","Cross"):assert tracked.setdefault("positive",bill["nonzero"])==bill["nonzero"]
        print(m,a,bill,info["changed"],info["exposure"],summary["boundary"],info["weighted_input"],flush=True)
def test(m,s="99101"):
    sets,_w,_=base.context(m,s,"B")
    tk=q.r.CachedSize(c.get_tokenizer(m));xs=sets["practice"]
    seq,info=base.encode(tk,xs,False)
    answers=[d.data.form(t["x"]["service"],d.data.teacher(t["x"]),"H") for t in xs]
    response=[row+[tk.eos_token_id] for row in tk(answers,add_special_tokens=False).input_ids]
    gens=[row if (i%16)>>j&1 else [tk.eos_token_id] for i,row in enumerate(response) for j in range(4)]
    grades=base.grade(tk,xs,gens,False)
    items,stats=setup(tk,xs,seq,gens,grades,s)
    checkset(items,stats,m)
    print(m,"simulated passed",flush=True)
def pre(m,s="99101"):
    sets,w,folder,_=context(m,s,"T")
    tk=q.r.CachedSize(c.get_tokenizer(m));xs=sets["practice"]
    rows,panels,data=prep(tk,sets,folder,m,s,"T")
    seq,info=base.encode(tk,xs,False)
    gens=read(folder/"generations.json")["practice"]
    items,stats=setup(tk,xs,seq,gens,base.grade(tk,xs,gens,False),s)
    assert stats==data["collect"]
    checkset(items,stats,m)
    print(m,"passed",flush=True)
if __name__=="__main__":{"pre":pre,"test":test,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

