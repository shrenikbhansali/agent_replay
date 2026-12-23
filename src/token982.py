"""Matched marginal intervention on response token losses (Study 982)."""
import os,sys,time,sqlite3,itertools
from collections import Counter
from pathlib import Path
import numpy as np
import match974 as r
from match974 import h,q,p,c,v,br,ap,l,read,put,ROOT,hx,sha,CAP,parse,dump
DOC=ROOT/"notes/982_pre.md"
ARMS=("M","K","R","MK","MR","KR","RandomK","RandomMK")

def context(m,s,a):
    assert a in ARMS
    b,d,w,book,ref=r.context(m,s,"Auto_Agreement")
    files={**ref["files"],**c.pins([Path(__file__),DOC])}
    return b,d,w,book,dict(model=m,seed=s,arm=a,files=files)

def spans(text):
    name,args=parse(dict(text=text,stopped=True,special=False))
    assert name and all(isinstance(u,str) for u in args.values())
    value=name+" {";out=[(0,len(name),"M")]
    for j,k in enumerate(sorted(args)):
        if j:value+=","
        left=len(value);value+=dump(k)
        out.append((left+1,len(value)-1,"K"))
        value+=":"+dump(args[k])
    assert value+"}"==text
    return out

def classify(tk,steps,tokens):
    tags={}
    for st,ids in zip(steps,tokens,strict=True):
        # One of each pair suffices for the text spans. Both independently checked below.
        prompts=[l.chat(tk,z) for k,z,y,w in st]
        both=tk([x+t for x,(_,_,t,_) in zip(prompts,st)],return_offsets_mapping=True,add_special_tokens=False)
        for j,(k,prompt,y,w) in enumerate(st):
            key,z,t,weight=ids[j]
            assert k==key and weight==w and z+t[:-1]==both.input_ids[j]
            offsets=both.offset_mapping[j][len(z):]
            intervals=spans(y);start=len(prompts[j])
            annotated=[]
            for a,b in offsets:
                hit={cat for u,v,cat in intervals if a<start+v and b>start+u}
                assert len(hit)<=1
                annotated.append(next(iter(hit),"R"))
            assert len(annotated)+1==len(t) and "M" in annotated
            assert ("K" in annotated)==(len(intervals)>1)
            tags[k]="".join(annotated)+"R"
            if j%2:
                assert tags[k]==tags[st[j-1][0]] and ids[j-1][2]==t
    return tags

def assign(tokens,tags,a):
    # Within each fixed menu, the two possible contexts share every predicted token.
    out=[];table={};counts=Counter();byname=Counter();byform=Counter()
    for st in tokens:
        row=[]
        for j in range(0,len(st),2):
            one,two=st[j:j+2]
            lab=tags[one[0]]
            assert tags[two[0]]==lab and one[2]==two[2]
            n=len(lab);groups=a.removeprefix("Random")
            crossed=[u in groups for u in lab]
            if a.startswith("Random"):
                idx=sorted(range(n),key=lambda t:hx(["982control",one[0],t]))
                pool=set(idx[:sum(crossed)])
                crossed=[t in pool for t in range(n)]
            assert sum(crossed)==sum(v in groups for v in lab)
            matching=one if j%4==0 else two
            assigned=[]
            for k,x,y,_ in (one,two):
                active=[on!=(k==matching[0]) for on in crossed]
                weights=[.5/n if z else 0. for z in active]
                table[k]=weights
                assigned.append(np.asarray(weights))
                w=sum(active)/(2*n)
                row.append((k,x,y,w))
                form=k[-2:]
                assert (form[0]==form[1])==(k==matching[0])
                byform[form]+=w
                for cat,on in zip(lab,active):
                    if on:
                        counts[cat]+=1
                        byname[cat+("_agree" if form[0]==form[1] else "_cross")]+=.5/n
            assert np.array_equal(assigned[0]+assigned[1],np.full(n,.5/n))
            assert abs(row[-1][-1]+row[-2][-1]-.5)<1e-12
        assert abs(sum(t[-1] for t in row)-len(row)/4)<1e-12
        out.append(row)
    n=sum(len(st) for st in tokens)//4
    assert abs(sum(byform.values())-n)<1e-7 and abs(sum(byname.values())-n)<1e-7
    assert sum(counts.values())*2==l.summarize(tokens)["out"]
    assert all(abs(byform[z+"0"]+byform[z+"1"]-n/2)<1e-7 for z in "01")
    stats=dict(counts=dict(counts),mass=dict(byname),form=dict(byform),matched_mass=byform["00"]+byform["11"],
               demonstration_shift=(byform["00"]+byform["10"])/n-.5)
    return out,table,stats

def training(tk,b,d,book,s):
    items,stat=r.select(tk,b,d,s)
    steps,targets=r.encode(b,items,book,0.)
    tokens=l.tokenize(tk,steps)
    tags=classify(tk,steps,tokens)
    expected=r.compare(tokens)
    return tokens,tags,dict(collect=stat,targets=targets,common=expected["common"],dictionary=hx(book),tags=hx(tags))

def prep(tk,b,d,book,s,a):
    tokens,tags,j=training(tk,b,d,book,s)
    rows,mask,stats=assign(tokens,tags,a)
    raw,info,shows=r.render(b)
    ev={k:l.inputs(tk,ps) for k,ps in raw.items()}
    assert max(len(t) for ids in ev.values() for t in ids)+CAP<=4096
    return rows,mask,ev,info,shows,dict(**j,credit=hx(mask),stats=stats,step_hash=hx(rows),
        eval_hash={k:hx(ids) for k,ids in ev.items()},version=hx(info))
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    b,d,w,book,sig=context(m,s,a)
    assert not c.dest(982,m,s,a).exists()
    folder=c.folder(982,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,mask,ev,info,shows,details=prep(q.r.CachedSize(engine.tok),b,d,book,s,a)
    print("collection",a,details,flush=True)
    bill={}
    if rows:
        bill=l.train(engine,rows,token_weight=lambda row:mask[row[0]])
        ap.core.save(engine,folder/"adapter.safetensors")
    t1=time.monotonic()
    print("trained",len(rows),"steps",round(t1-t0,2),flush=True)
    gens={}
    for group,seqs in ev.items():
        gens[group]=l.generate(engine,seqs,cap=CAP)
        print(group,len(seqs),round(time.monotonic()-t0,2),flush=True)
    put(folder/"generations.json",gens)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,bill=bill,hashes=r.assets(folder,bool(rows)),
        seconds=time.monotonic()-t0,prep_train_s=t1-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,d,w,book,sig=context(m,s,a)
    folder=c.folder(982,m,s,a,job)
    z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==r.assets(folder,book is not None)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,mask,ev,info,shows,details=prep(tk,b,d,book,s,a)
    assert details==z["details"]
    if rows:l.checkbill(z["bill"],rows)
    else:assert z["bill"]=={}
    y=read(folder/"generations.json")
    assert set(y)==set(ev)
    g={"legacy":l.grade(tk,y["legacy"],b["dev_eval"],views="DL",cap=CAP),
       "current":r.score(tk,y["current"],b,info,shows)}
    result=dict(model=m,seed=s,arm=a,details=details,cost=l.summarize(rows),
                seconds=z["seconds"],prep_train_s=z["prep_train_s"],padded=z["bill"].get("padded",0),peak=z["peak"])
    for k,views in (("legacy","DL"),("current",r.VIEWS)):
        result[k]=dict(grades={name:y0.tolist() for name,y0 in g[k].items()},views=views,
                 levels=l.report(g[k],b["dev_eval"],views=views),inputs=sum(map(len,ev[k])),outputs=sum(map(len,y[k])))
    result["current"]["info"]=info
    print(a,result["legacy"]["levels"]["all"]["strict"],result["current"]["levels"]["all"]["exact"],flush=True)
    c.certify(folder,c.dest(982,m,s,a),result,job)


def pre(m,s="94301"):
    h.register(m)
    b,d,w,book,sig=context(m,s,"K")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    base,tags,details=training(tk,b,d,book,s)
    # Endpoints yield the same per-token loss constants as 974, including exact zeros.
    for rule in ["","MKR",*ARMS]:
        rows,table,cost=assign(base,tags,rule)
        if rule in ("","MKR"):
            for st,orig in zip(rows,base):
                for row,ref in zip(st,orig):
                    k,x,y,w=row
                    u=ref[3] if not rule else .5-ref[3]
                    assert u==w and table[k]==[u/len(y)]*len(y)
            z=c.dest(974,m,s,"Auto_"+("Agreement" if not rule else "Conflict"))
            if (z/"checked.json").exists():
                assert read(z/"checked.json")["summary"]==sha(z/"summary.json")
                proof=read(z/"summary.json")
                assert all(proof["details"][k]==details[k] for k in ("common","collect","targets","dictionary"))
                assert proof["details"]["step_hash"]==hx(rows)
        print(m,rule or "empty",round(cost["matched_mass"],5),round(cost["demonstration_shift"],5),cost["counts"],flush=True)
    print(m,"passed",flush=True)
if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
