"""Give the same two prompts and the same response tokens opposite learning roles."""
import os,sys,time,sqlite3,json
from fractions import Fraction
from pathlib import Path
from collections import Counter
import numpy as np
import draft1022 as base
from draft1022 import o,d,q,br,c,l,ap,ROOT,hx,read,put,sha,CAP,parse,dump,accepted,evaluation,testdocs,analyze,assets
DOC=ROOT/"notes/1045_pre.md"
ARMS=("Route","Reverse","Random","Mix","Separate","Opposite","SeparateRandom","Natural","Synthetic")
REF=()
def context(m,s,a):
    assert a in ARMS
    docs,folder,w,sig=base.context(m,s,"Needed")
    return docs,folder,w,dict(model=m,seed=s,arm=a,files={**sig["files"],**c.pins([Path(__file__),DOC])})

def fraction(m,n,arm,key):
    """Return the exact fraction of each token credited to the original observed episode."""
    assert 0<m<n
    p=n-m;b=min(m,p)
    x=(1+Fraction(b,m))/2;y=(1-Fraction(b,p))/2
    if arm in ("Route","Reverse","Random"):costs=[x]*m+[y]*p
    elif arm in ("Separate","SeparateRandom","Opposite"):costs=[Fraction(1)]*m+[Fraction(0)]*p
    elif arm in ("Natural","Synthetic","Mix"):costs=[{"Natural":Fraction(1),"Synthetic":Fraction(0),"Mix":Fraction(1,2)}[arm]]*n
    else:raise ValueError(arm)
    if arm in ("Reverse","Opposite"):costs=[1-t for t in costs]
    if arm in ("Random","SeparateRandom"):
        order=sorted(range(n),key=lambda i:hx(["1045scramble",key,i]))
        costs=[costs[i] for i in order]
    assert all(0<=t<=1 for t in costs)
    if arm in ("Route","Reverse","Random","Mix"):assert sum(costs)==Fraction(n,2)
    if arm in ("Separate","SeparateRandom"):assert sum(costs)==m
    return costs

def prepare(tk,items,s):
    records,basis=base.records(items,s)
    steps=[];methods={};info=[]
    for j in range(0,len(records),4):
        group=[]
        for x,t,v,z,ps in records[j:j+4]:
            key=x["key"]
            m,obj=parse(dict(text=t,stopped=True,special=False))
            assert d.serial(m,obj)==t and m==x["action"] and obj[x["role"]]==v and z!=v
            assert d.prompt(x)!=ps[1] and ps[1]==base.texts((x,t,v,z),s)[1]
            group.extend([(key+"_0",d.prompt(x),t,1.),(key+"_1",ps[1],t,1.)])
            methods[key]=m
            info.append((key,t))
        steps.append(group)
    tokens=l.tokenize(tk,steps)
    lengths={};target=[];inputs=[];joint=[]
    for step,acts in zip(steps,tokens,strict=True):
        for i in range(0,len(step),2):
            name,inp,ans,_=acts[i]
            key=name[:-2]
            assert name==key+"_0" and acts[i+1][0]==key+"_1" and ans==acts[i+1][2]
            assert inp!=acts[i+1][1] and ans[-1]==tk.eos_token_id
            for j in (i,i+1):
                tag,text,t,_=step[j];_,context,y,_=acts[j]
                assert context==l.inputs(tk,[text])[0]
                pref=tk.encode(l.chat(tk,text)+methods[key],add_special_tokens=False)
                assert pref[:len(context)]==context
                route=pref[len(context):]
                assert len(route)>0 and len(route)<len(y)-1
                assert route==y[:len(route)] and c.decoded(tk,route)==methods[key]
                assert c.decoded(tk,y[len(route):-1])==t[len(methods[key]):] and t[len(methods[key]):].startswith(" {")
                assert lengths.setdefault(key,len(route))==len(route)
            target.append((key,ans));inputs.append((key,inp,acts[i+1][1]))
        joint.append(hx([rec[:3] for rec in acts]))
    assert len(target)==len(lengths)==len(records)
    coverage=dict(source=basis,n=len(records),roles=dict(Counter(x["role"] for x,t,v,z,ps in records)),
               actual_same=sum(x["action"]==x["prior"] for x,t,v,z,ps in records),targets=hx(info),drafts=hx(records))
    return tokens,lengths,dict(coverage=coverage,rows=hx(joint),targets=hx(target),prompts=hx(inputs),
                 method_lengths=hx(lengths),method_tokens=sum(lengths.values()),all_tokens=sum(len(y) for k,y in target))

def allocation(tokens,lengths,a):
    rows=[];table={};exposure=[];hist=[];weights=[];totals=np.zeros(4);positive=0
    for step in tokens:
        current=[]
        for i in range(0,len(step),2):
            left,right=step[i:i+2];key=left[0][:-2];n=len(left[2]);m=lengths[key]
            grant=fraction(m,n,a,key)
            opposite=[1-t for t in grant]
            assert left[2]==right[2] and all(x+y==1 for x,y in zip(grant,opposite,strict=True))
            for r0,(row,raw) in enumerate(((left,grant),(right,opposite))):
                name,prompt,response,_=row
                scale=sum(raw)/n
                vals=[float(t/n) for t in raw]
                assert np.isclose(sum(vals),float(scale)) and len(vals)==n
                current.append((name,prompt,response,float(scale)));table[name]=vals
                exposure.append((name,str(scale)))
                totals[2*r0]+=sum(vals[:m]);totals[2*r0+1]+=sum(vals[m:])
                positive+=sum(int(z>0) for z in raw)
            assert np.allclose(np.array(table[left[0]])+np.array(table[right[0]]),1./n)
            assert current[-1][-1]+current[-2][-1]==1.
            hist.append((key,sorted(str(t) for t in grant+opposite)))
            weights.append((key,[str(t) for t in grant]))
        assert abs(sum(r0[3] for r0 in current)-len(step)/2)<1.e-10
        rows.append(current)
    assert np.isclose(sum(totals),len(lengths))
    return rows,table,dict(exposure=hx(exposure),histogram=hx(hist),credit=hx(weights),positive=positive,
                           # Round only secondary summary diagnostics. Exact rational allocations are hashed.
                           partition=np.round(totals,7).tolist(),physical=hx(rows))

def prep(tk,docs,folder,m,s,a):
    items,stats=accepted(tk,docs,folder,m,s)
    tokens,lengths,info=prepare(tk,items,s)
    rows,table,credit=allocation(tokens,lengths,a)
    xs=testdocs(docs);ids,prefixes,data=evaluation(tk,xs)
    return rows,table,xs,ids,prefixes,dict(collect=stats,**info,**credit,**data)
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    docs,origin,w,sig=context(m,s,a)
    assert not c.dest(1045,m,s,a).exists()
    f=c.folder(1045,m,s,a,job);f.mkdir(exist_ok=False)
    engine=br.init(m,s,f,w)
    rows,table,xs,ids,prefixes,details=prep(q.r.CachedSize(engine.tok),docs,origin,m,s,a)
    print(m,a,details["coverage"],l.summarize(rows),len(ids),flush=True)
    bill=None
    if rows:
        bill=l.train(engine,rows,token_weight=lambda row:table[row[0]])
        ap.core.save(engine,f/"adapter.safetensors")
    t1=time.monotonic();print("prepared",len(rows),round(t1-t0,1),flush=True)
    put(f/"generations.json",l.generate(engine,ids,cap=CAP))
    assert context(m,s,a)[-1]==sig
    put(f/"sealed.json",dict(job=job,sig=sig,details=details,hashes=assets(f,a not in REF),bill=bill,
          peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t0,prep_train_s=t1-t0),True)
def verify(job,m,s,a):
    docs,origin,w,sig=context(m,s,a)
    f=c.folder(1045,m,s,a,job)
    z=read(f/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(f,a not in REF)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,table,xs,ids,prefixes,details=prep(tk,docs,origin,m,s,a)
    assert z["details"]==details and bool(rows)==(a not in REF)==bool(z["bill"])
    if rows:l.checkbill(z["bill"],rows)
    gens=read(f/"generations.json")
    scores,total=analyze(tk,xs,gens,prefixes)
    result=dict(model=m,seed=s,arm=a,details=details,scores=scores,totals=total,seconds=z["seconds"],
         peak=z["peak"],prep_train_s=z["prep_train_s"],inputs=sum(map(len,ids)),outputs=sum(map(len,gens)),
         cost=l.summarize(rows),padded=z["bill"]["padded"] if rows else 0)
    print(m,a,total,"overwrite",{k:sum(v["exact"][:444]) for k,v in scores.items()},flush=True)
    c.certify(f,c.dest(1045,m,s,a),result,job)

def pre(m,s="101701"):
    docs,folder,w,sig=context(m,s,"Route")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    items,stats=accepted(tk,docs,folder,m,s)
    tokens,lengths,info=prepare(tk,items,s)
    ids,prefixes,meta=evaluation(tk,testdocs(docs))
    costs={};count={}
    for a in ARMS:
        rows,table,g=allocation(tokens,lengths,a)
        costs[a]=g
        assert len(rows)>1 and len(table)==2*len(lengths)
        v=l.summarize(rows)
        assert np.isclose(v["mass"],len(lengths))
        for k in ("n","out","inp","steps"):assert count.setdefault(k,v[k])==v[k]
        print(m,a,info["coverage"]["n"],g["partition"],g["positive"],flush=True)
    for k in ("Reverse","Random","Mix"):assert costs[k]["exposure"]==costs["Route"]["exposure"]
    for k in ("Reverse","Random"):
        assert costs[k]["histogram"]==costs["Route"]["histogram"]
        assert costs[k]["positive"]==costs["Route"]["positive"]
    assert costs["Separate"]["exposure"]==costs["SeparateRandom"]["exposure"]
    assert costs["Separate"]["histogram"]==costs["SeparateRandom"]["histogram"]
    for a in ("Natural","Synthetic","Separate","Opposite"):assert costs[a]["positive"]==info["all_tokens"]
    print(m,"passed",info["method_tokens"],info["all_tokens"],len(ids),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
