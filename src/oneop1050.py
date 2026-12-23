"""Can the allocation of method credit on just one action alter copying on unrelated operations?"""
import os,sys,time,sqlite3,json
from fractions import Fraction
from pathlib import Path
from collections import Counter
import numpy as np
import credit1045 as credit
from credit1045 import base,o,d,q,br,c,l,ap,ROOT,hx,read,put,sha,CAP,parse,dump,accepted,evaluation,testdocs,analyze,assets
DOC=ROOT/"notes/1050_pre.md"
BOOK="book_tickets";CHECK="check_tickets"
ARMS=dict(Repeat="Route",Change="Reverse",Even="Mix",Random="Random",NullRepeat="Route",NullChange="Reverse")
REF=()
def context(m,s,a):
    assert a in ARMS
    docs,folder,w,sig=credit.context(m,s,"Mix")
    return docs,folder,w,dict(model=m,seed=s,arm=a,files={**sig["files"],**c.pins([Path(__file__),DOC])})
def compatible(name,obj):
    spec=d.t.ontology()[name]["args"]
    mandatory=set(spec.get("all_of",[]));optional=set(spec.get("any_of",[]))
    return bool(obj) and mandatory<=set(obj)<=mandatory|optional and all(type(v)==str and v for v in obj.values())
def contexts(short,v,z,x):
    tag="\n\nPrevious call:\n"
    assert short.count(tag)==1 and x["action"]==BOOK
    left,tail=short.split(tag)
    old,chat=tail.split("\n\nDialogue:\n",1)
    name,obj=parse(dict(text=old,stopped=True,special=False))
    assert name==BOOK and old.startswith(BOOK+" ") and obj[x["role"]]==z and z!=v
    assert compatible(BOOK,obj) and compatible(CHECK,obj)
    current=dict(obj);current[x["role"]]=v
    assert current==x["args"]
    alt=CHECK+old[len(BOOK):]
    assert parse(dict(text=alt,stopped=True,special=False))==(CHECK,obj)
    twin=left+tag+alt+"\n\nDialogue:\n"+chat
    assert short.replace(tag+BOOK+" ",tag+CHECK+" ")==twin and short!=twin
    return short,twin
def prepare(tk,items,s,null=False):
    records,basis=base.records(items,s)
    steps=[];methods={};info=[];active=set();effects=[]
    for j in range(0,len(records),4):
        group=[]
        for x,t,v,z,ps in records[j:j+4]:
            key=x["key"]
            m,obj=parse(dict(text=t,stopped=True,special=False))
            assert d.serial(m,obj)==t and m==x["action"] and obj[x["role"]]==v and z!=v
            assert d.prompt(x)!=ps[1] and ps[1]==base.texts((x,t,v,z),s)[1]
            one,two=d.prompt(x),ps[1]
            if m==BOOK:
                one,two=contexts(ps[1],v,z,x)
                if null:two=one
                active.add(key)
                effects.append([key,x["role"],hx(one),hx(two)])
            group.extend([(key+"_0",one,t,1.),(key+"_1",two,t,1.)])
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
            assert (inp==acts[i+1][1])==(null and key in active) and ans[-1]==tk.eos_token_id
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
    assert 0<len(active)<len(records)
    return tokens,lengths,active,dict(coverage=coverage,intervention=hx(effects),affected=len(active),rows=hx(joint),targets=hx(target),prompts=hx(inputs),
                 method_lengths=hx(lengths),method_tokens=sum(lengths.values()),all_tokens=sum(len(y) for k,y in target))

def allocation(tokens,lengths,active,a):
    rows=[];table={};exposure=[];hist=[];weights=[];totals=np.zeros(4);positive=0
    for step in tokens:
        current=[]
        for i in range(0,len(step),2):
            left,right=step[i:i+2];key=left[0][:-2];n=len(left[2]);m=lengths[key]
            chosen=ARMS[a] if key in active else "Mix"
            grant=credit.fraction(m,n,chosen,key)
            if key not in active:assert all(v==Fraction(1,2) for v in grant)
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
    tokens,lengths,active,info=prepare(tk,items,s,a.startswith("Null"))
    rows,table,credit=allocation(tokens,lengths,active,a)
    xs=testdocs(docs);ids,prefixes,data=evaluation(tk,xs)
    return rows,table,xs,ids,prefixes,dict(collect=stats,**info,**credit,**data)
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    docs,origin,w,sig=context(m,s,a)
    assert not c.dest(1050,m,s,a).exists()
    f=c.folder(1050,m,s,a,job);f.mkdir(exist_ok=False)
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
    f=c.folder(1050,m,s,a,job)
    z=read(f/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(f,a not in REF)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,table,xs,ids,prefixes,details=prep(tk,docs,origin,m,s,a)
    assert z["details"]==details and bool(rows)==(a not in REF)==bool(z["bill"])
    if rows:l.checkbill(z["bill"],rows)
    gens=read(f/"generations.json")
    scores,total=analyze(tk,xs,gens,prefixes)
    operations=sorted(d.t.ontology())
    choices=[]
    for x,seq in zip(xs,gens[:len(xs)],strict=True):
        name,obj=parse(l.answer(tk,seq,cap=CAP))
        choices.append(operations.index(name) if name in operations else -1)
    assert [int(i==operations.index(x["prior"])) for i,x in zip(choices,xs,strict=True)]==scores["Free"]["old_method"]
    result=dict(model=m,seed=s,arm=a,operations=operations,choices=choices,details=details,scores=scores,totals=total,seconds=z["seconds"],
         peak=z["peak"],prep_train_s=z["prep_train_s"],inputs=sum(map(len,ids)),outputs=sum(map(len,gens)),
         cost=l.summarize(rows),padded=z["bill"]["padded"] if rows else 0)
    print(m,a,total,"overwrite",{k:sum(v["exact"][:444]) for k,v in scores.items()},flush=True)
    c.certify(f,c.dest(1050,m,s,a),result,job)

def pre(m,s="101701"):
    docs,folder,w,sig=context(m,s,"Repeat")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    items,stats=accepted(tk,docs,folder,m,s)
    sample,_,ref=credit.prepare(tk,items,s)
    common={}
    for null in (False,True):
        tokens,lengths,active,info=prepare(tk,items,s,null)
        for k in ("coverage","targets","method_lengths","method_tokens","all_tokens"):
            assert info[k]==ref[k]
        for before,after in zip(sample,tokens,strict=True):
            for p0,q0 in zip(before,after,strict=True):
                key=p0[0][:-2]
                assert p0[0]==q0[0] and p0[2:]==q0[2:]
                if key not in active:assert p0==q0
        arms=[a for a in ARMS if a.startswith("Null")==null]
        grants={}
        for a in arms:
            rows,table,g=allocation(tokens,lengths,active,a)
            assert all(t>0 for t in [len(active),len(tokens)])
            assert all(np.isclose(q0[3],.5) for batch in rows for q0 in batch)
            for k in ("exposure","physical"):assert common.setdefault((null,k),g[k])==g[k]
            if a!="Even":
                for k in ("histogram","positive"):assert common.setdefault((null,k),g[k])==g[k]
            grants[a]=table
        left,right=grants[arms[0]],grants[arms[1]]
        assert set(left)==set(right)
        assert {u[:-2] for u in left if left[u]!=right[u]}==active
        print(m,"null",null,"activated",len(active),len(lengths),l.summarize(rows),flush=True)
    print(m,"passed",flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

