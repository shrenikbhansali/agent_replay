"""Keep each directed map edit intact while changing dependence between the two client identifiers."""
import sys,os,time,sqlite3
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
import bare1089 as bare
from bare1089 import c,ROOT,br,l,q,ap,read,put,hx,sha,maps,receipt,CAP,old,order,d
DOC=ROOT/"notes/1090_pre.md"
HERE=Path(__file__).resolve()
VIEWS=("Full","Current","Earlier","Bare")
RULES={"Paired":[2,0,0,2],"Apart":[0,2,2,0],"Independent":[1,1,1,1],"Intact":[4,0,0,0],"Bare":[0,0,0,4]}
def split(a):
    method,rule=a.split("_")
    assert method in ("T","I") and rule in RULES
    return method,rule
def context(m,s,a):
    method,rule=split(a)
    task,ref,src,path,sig=order.context(m,s,method+"_Identity")
    return task,ref,src,path,dict(arm=a,model=m,seed=s,initial=sig["initial"],
             files={**sig["files"],**c.pins([HERE,DOC,bare.HERE,bare.DOC,order.HERE,order.DOC,Path(l.__file__)])})
def bank(tk,m,s,method,task,ref,src,path):
    baseline,ids,info=old.prep(tk,m,s,"Strong_"+method,task,ref,src,path)
    f,z,pins=order.baseline(m,s,method)
    assert z["design"]==info and z["steps"]==hx(baseline)
    l.checkbill(z["bill"],baseline)
    text=[];groups=[]
    for t in d.sequence(task,"practice"):
        cells=[bare.question(t,v) for v in VIEWS]
        sides=[p.split("\n\nCurrent client: ") for p in cells]
        assert sides[0][0]==sides[1][0] and sides[2][0]==sides[3][0]
        assert sides[0][1]==sides[2][1] and sides[1][1]==sides[3][1]
        groups.append(hx(sides));text.extend(cells)
    tokens=l.inputs(tk,text)
    assert len(set(text))==len(set(map(tuple,tokens)))==len(text)==4096
    assert max(map(len,tokens))+CAP<=4096
    variants={}
    for j in range(0,len(tokens),4):
        cube=tokens[j:j+4]
        assert Counter(cube[0]+cube[3])==Counter(cube[1]+cube[2])
        variants[tuple(cube[0])]=cube
    assert all(tuple(x) in variants for step in baseline for key,x,y,w in step)
    return baseline,ids,variants,dict(base=info,reference=hx(baseline),groups=hx(groups),variants=hx(tokens))
def expand(block,rule):
    lines,ids,variants,meta=block
    weights=RULES[rule]
    assert sum(weights)==4 and min(weights)>=0
    if rule in ("Paired","Apart","Independent"):
        assert weights[0]+weights[1]==weights[0]+weights[2]==2
    steps=[];distinct=set();physical=[];tokens=[];margins=[];yields=[]
    for step in lines:
        rows=[];hist=Counter();out=Counter();prompt=[];labels=[];stat=[]
        for key,x,y,w in step:
            mass=F(w).limit_denominator(12)
            assert float(mass)==w
            amounts=[mass*F(i,4) for i in weights]
            assert sum(amounts)==mass and all((t*48)%1==0 for t in amounts)
            stat.append([int(48*(amounts[0]+amounts[1])),int(48*(amounts[0]+amounts[2]))])
            labels.append((key,hx(x),hx(y),int(mass*48)))
            for txt,t in zip(variants[tuple(x)],amounts,strict=True):
                rows.append((key,txt,y,float(t)))
                prompt.append((key,txt,y))
                if not t:continue
                distinct.add((key,tuple(txt),tuple(y)))
                u=int(48*t)
                hist.update({j:n*u for j,n in Counter(txt).items()})
                out.update({j:n*u for j,n in Counter(y).items()})
        assert len(rows)==len(step)*4
        steps.append(rows);physical.append(hx(prompt));tokens.append(hx([sorted(hist.items()),sorted(out.items())]))
        margins.append(hx(stat));yields.append(hx(labels))
    before=l.summarize(lines);bill=l.summarize(steps)
    multi=sum(w>0 for w in weights)
    assert abs(bill["mass"]-before["mass"])<1e-8 and bill["steps"]==before["steps"]
    assert bill["nonzero"]==before["nonzero"]*multi and bill["n"]==before["n"]*4
    assert len(distinct)%multi==0
    return steps,ids,dict(**meta,physical=hx(physical),tokens=hx(tokens),margins=hx(margins),responses=hx(yields),
        distinct=len(distinct),positive=bill["nonzero"],bill=before,method=rule)
def prep(tk,m,s,a,task,ref,src,path):
    method,rule=split(a)
    return expand(bank(tk,m,s,method,task,ref,src,path),rule)
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    task,ref,src,path,sig=context(m,s,a)
    assert not c.dest(1090,m,s,a).exists()
    folder=c.folder(1090,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,src/"adapter.safetensors")
    tk=q.r.CachedSize(engine.tok)
    rows,ids,meta=prep(tk,m,s,a,task,ref,src,path)
    print(m,s,a,l.summarize(rows),meta["positive"],meta["distinct"],flush=True)
    bill=l.train(engine,rows)
    ap.core.save(engine,folder/"adapter.safetensors")
    t1=time.monotonic();print("fit",round(t1-t0,2),flush=True)
    raw={}
    for k,t in ids.items():
        raw[k]=l.generate(engine,t,cap=CAP)
        print("completed",k,len(t),round(time.monotonic()-t0,1),flush=True)
    put(folder/"generations.json",raw)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,steps=hx(rows),design=meta,bill=bill,hashes=maps.assets(folder),
            seconds=time.monotonic()-t0,train=t1-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    task,ref,src,path,sig=context(m,s,a)
    folder=c.folder(1090,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==maps.assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,meta=prep(tk,m,s,a,task,ref,src,path)
    assert z["steps"]==hx(rows) and z["design"]==meta
    l.checkbill(z["bill"],rows)
    table,rendered=maps.collect(tk,task,ref,ids,read(folder/"generations.json"))
    receipt.register(folder,1090,job,m,s,a,dict(details=meta,panels=table,train=z["train"],seconds=z["seconds"],
        peak=z["peak"],cost=l.summarize(rows),padded=z["bill"]["padded"]),rendered)
def pre(m,s,method="I"):
    task,ref,src,path,sig=context(m,s,method+"_Paired")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    data=bank(tk,m,s,method,task,ref,src,path)
    fixed={};stamp=set()
    for k in RULES:
        rows,ids,info=expand(data,k)
        stamp.add(hx(rows))
        for j in ("physical","groups","responses","variants","reference","bill","base"):
            assert fixed.setdefault(j,info[j])==info[j]
        if k in ("Paired","Apart","Independent"):
            for j in ("margins","tokens"):assert fixed.setdefault(j,info[j])==info[j]
        n=sum(int(v>0) for v in RULES[k])
        for j in ("positive","distinct"):assert fixed.setdefault(j,info[j]//n)*n==info[j]
        bill=l.summarize(rows)
        for j in ("n","steps","inp","out"):assert fixed.setdefault(j,bill[j])==bill[j]
        print(m,s,method,k,bill,info["distinct"],flush=True)
    assert len(stamp)==len(RULES)
    old.tempverify(tk,task,ref)
    print("passed",m,s,method,len(stamp),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
