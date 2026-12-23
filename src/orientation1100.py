"""Holding every semantic cell fixed, change whether the documents agree about presentation order."""
import sys,os,time,re,sqlite3
from collections import Counter
from pathlib import Path
import minority1097 as rare
import mention1098 as mention
from minority1097 import train,c,d,q,br,t,w,old,stem,ROOT,ap,l,hx,put,read,sha
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1100_pre.md"
FAMILIES=("use","assign")
PANEL=("familiar","forms")
WAYS=mention.WAYS
ARMS=("Same","Different","Mix","Soft","Change2","Change8","Change16","Change32","Revert2","Revert8","Revert16","Revert32")
def context(m,s,a):
    assert a in ARMS
    f,data,sig=rare.context(m,s,"L0")
    sig["arm"]=a
    sig["files"].update(c.pins([HERE,DOC,mention.HERE,mention.DOC]))
    return f,data,sig
def rendered(family,role,profile,direction):
    assert family in FAMILIES and role in mention.ROLES and profile in (0,1) and direction in "FB"
    channels=["red","green","blue"][::(1-2*profile)]
    slots=["first","middle","last"]
    earlier=role=="Earlier";bits=[]
    for j,(v,slot) in enumerate(zip(channels,slots,strict=True)):
        if family=="use":
            part=(f"the {slot} entry was for {v}" if earlier else f"the {slot} entry must contain {v}")
        else:
            part=(f"{v} was assigned to index {j+1}" if earlier else f"assign {v} to index {j+1}")
        bits.append((j,v,part))
    if direction=="B":bits.reverse()
    text=", ".join(v[-1] for v in bits[:2])+", and "+bits[2][-1]+"."
    if family=="use":text=("In that format, " if earlier else "In this format, ")+text
    else:text="Indexing starts at 1. "+text[0].upper()+text[1:]
    assert [v for _,v,_ in sorted(bits)]==channels
    assert re.findall(r"\b(?:red|blue|green)\b",text.lower())==[v for _,v,_ in bits]
    return text
def documents():
    out={k:{r:{a:[rendered(k,r,i,a) for i in (0,1)] for a in "FB"} for r in mention.ROLES} for k in FAMILIES}
    def flat(doc):return {t0 for r in doc.values() for g in r.values() for v in g.values() for t0 in v}
    assert len(flat(out))==16 and not flat(out)&flat(mention.documents())
    return out
def phrasing(row,table,way):
    x,world,edit,cur,prev,word=row
    old=table["Earlier"][way[0]][prev];new=table["Current"][way[1]][cur]
    assert x["op"]=="Swatch" and word==0
    raw=d.prompt(*row)
    a,b=d.WORDS["Swatch"][0]
    assert raw.count(a[prev])==raw.count(b[cur])==1
    revised=raw.replace(a[prev],old).replace(b[cur],new)
    assert revised.replace(old,a[prev]).replace(new,b[cur])==raw
    if edit==0:assert revised==mention.prompt(row,old,new)
    return revised
def select(data,s):
    candidates={}
    for v in sorted(data,key=lambda r:hx(["1100 keep",r["key"]])):candidates.setdefault(v["object"],v)
    assert len(candidates)==243
    chosen=list(candidates.values())[:128]
    families={r["key"]:FAMILIES[j%2] for j,r in enumerate(chosen)}
    groups={k:[r for r in chosen if families[r["key"]]==k] for k in FAMILIES}
    for k,group in groups.items():
        assert len(group)==64
        group.sort(key=lambda r:hx(["1100 order",s,r["key"]]))
    selected=[(r,families[r["key"]]) for pair in zip(*groups.values(),strict=True) for r in pair]
    assert len(set(r["object"] for r,k in selected))==128
    return selected
def fraction(records,a):
    if a in ("Same","Different","Soft"):return [dict(Same=0.,Different=1.,Soft=.5)[a]]*128
    n=64 if a=="Mix" else int(a[6:])
    assert 0<n<=64 and n%2==0
    flip=set()
    for k in FAMILIES:
        line=sorted([r["key"] for r,family in records if k==family],key=lambda t0:hx(["1100 assign",t0]))
        flip.update(line[:n//2])
    assert len(flip)==n
    return [float((r["key"] in flip)^a.startswith("Revert")) for r,k in records]
def bank(tk,f,data,s):
    docs=documents();records=select(data,s);grid=t.grid(f)
    prompts=[];labels=[];ids=[];cells=[]
    for r,k in records:
        seq=grid[r["idx"]:r["idx"]+4]
        assert [v[3:5] for v in seq]==list(d.PROFILES)
        for j,row in enumerate(seq):
            assert r["object"]==row[0]["key"] and (r["choice"]==[0,1] and r["literal"])
            response=d.truth(*row);target=r["targets"][row[3]]
            assert target==response and response.startswith('Swatch {"')
            assert d.intended(*row)==r["traces"][row[3]][0]
            cells.append(row);labels.append(response[len('Swatch {"'):])
            for way in WAYS:
                prompts.append(phrasing(row,docs[k],way))
                ids.append(hx([r["key"],j,way]))
    inputs=l.inputs(tk,prompts)
    assert len(set(prompts))==len(set(map(tuple,inputs)))==len(set(ids))==2048
    target=tk(labels,add_special_tokens=False).input_ids
    head=stem.headers(tk)["Swatch"]
    bundle=[]
    for i,(row,tok) in enumerate(zip(cells,target,strict=True)):
        y=tok+[tk.eos_token_id]
        assert len(head+y)<mention.CAP and w.valid(tk,"Swatch",head+y)==f["records"][d.intended(*row)]["parameters"]
        options=[(ids[j],inputs[j]+head,y) for j in range(4*i,4*i+4)]
        a,b,g,h=[v[1] for v in options]
        assert max(map(len,(a,b,g,h)))+len(y)<4096
        assert Counter(a+h)==Counter(b+g)
        bundle.append(options)
    return (records,bundle,dict(selected=hx(records),physical=hx(bundle),documents=docs,targets=hx(target),
             prompts=w.describe(prompts,inputs),cells=hx(cells),ids=hx(ids),calls=hx([d.intended(*r) for r in cells])))
def allocate(mat,a):
    records,bundle,info=mat
    policy=fraction(records,a);steps=[];checks=[]
    for i,opts in enumerate(bundle):
        if i%4==0:steps.append([])
        x=policy[i//4];wt=[1-x,x,x,1-x]
        assert all(wt[h]+wt[j]==1 for h,j in [(0,2),(1,3),(0,1),(2,3)])
        rows=[(*v,w0) for v,w0 in zip(opts,wt,strict=True)]
        steps[-1].extend(rows)
        checks.append((old.fingerprint(rows,True),[hx(y) for key,u,y,w0 in rows for _ in range(int(2*w0))]))
    cost=l.summarize(steps)
    assert cost["n"]==2048 and cost["mass"]==1024 and cost["steps"]==128 and cost["nonzero"]==(2048 if a=="Soft" else 1024)
    assert sum(policy[::2])==sum(policy[1::2])
    return steps,dict(**info,hist=hx(checks),mixed=sum(policy),policy=hx(policy))
def tests(tk,f):
    part=mention.units(f)
    seq,ids,design,heads,extra=mention.encode(tk,f)
    docs=documents();old=[];items=[]
    for fam in FAMILIES:
        for way in WAYS:
            for row in seq["forms"][:320]:
                items.append(row);old.append(phrasing(row,docs[fam],way))
    assert len(set(old))==len(old)==2560
    key="familiar";seq[key]=items;ids[key]=l.inputs(tk,old)
    assert len(set(map(tuple,ids[key])))==2560 and max(map(len,ids[key]))+mention.CAP<=4096
    prefix,lines=stem.plan(tk,items,ids[key],heads)
    intended=[d.intended(*row) for row in items]
    assert intended==intended[:320]*8 and hx(intended[:320]*24)==design["forms"]["targets"]
    design[key]=dict(**w.describe(old,ids[key]),targets=hx(intended),groups=[x["key"] for i,x in part],
           positions=[i for i,x in part],docs=docs,prefixed=hx(lines),prefix=hx(prefix))
    return seq,ids,design,heads,extra
def prep(tk,f,data,s,a):
    mat=bank(tk,f,data,s)
    rows,info=allocate(mat,a);ref,other=allocate(mat,"Same")
    assert info["hist"]==other["hist"]
    assert all(l.summarize(rows)[k]==v for k,v in l.summarize(ref).items() if k!="nonzero")
    pack=tests(tk,f)
    return rows,dict(**info,tests=pack[2]),pack
def assets(f):return train.assets(f)
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    f,data,sig=context(m,s,a);assert not c.dest(1100,m,s,a).exists()
    out=c.folder(1100,m,s,a,job);out.mkdir(exist_ok=False)
    eng=br.init(m,s,out,None)
    start=train.initial(eng)
    rows,info,tests=prep(q.r.CachedSize(eng.tok),f,data,s,a)
    print(m,s,a,l.summarize(rows),info["mixed"],start,flush=True)
    t1=time.monotonic();bill=l.train(eng,rows)
    ap.core.save(eng,out/"adapter.safetensors");t2=time.monotonic()
    seq,ids,design,heads,extra=tests;raw={}
    for n in PANEL:
        raw[n]=stem.generate(eng,seq[n],ids[n],heads)
        print(n,len(raw[n]),round(time.monotonic()-t0,2),flush=True)
    put(out/"generations.json",raw)
    assert context(m,s,a)[-1]==sig
    put(out/"sealed.json",dict(job=job,sig=sig,hashes=assets(out),steps=hx(rows),initial=start,details=info,bill=bill,
            seconds=time.monotonic()-t0,train=t2-t1,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    f,data,sig=context(m,s,a)
    out=c.folder(1100,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["job"]==job and seal["sig"]==sig and seal["hashes"]==assets(out)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,info,tests=prep(tk,f,data,s,a)
    assert seal["details"]==info and seal["steps"]==hx(rows)
    l.checkbill(seal["bill"],rows)
    panels,services=stem.evaluate(tk,f,tests,read(out/"generations.json"))
    body=dict(cost=l.summarize(rows),padded=seal["bill"]["padded"],panels=panels,
        **{k:seal[k] for k in ("details","steps","initial","seconds","train","peak")})
    w.register(out,1100,job,m,s,a,body,services)
def pre(m,s="107301"):
    f,data,sig=context(m,s,"Same")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    mat=bank(tk,f,data,s)
    same={}
    for a in ARMS:
        rows,info=allocate(mat,a)
        for k in ("selected","hist","physical","targets","cells","calls"):assert same.setdefault(k,info[k])==info[k]
    rows,info,pack=prep(tk,f,data,s,"Mix")
    head=pack[3]["Swatch"]
    texts=[d.truth(*v)[len('Swatch {"'):] for v in pack[0]["forms"][:320]]
    good=[head+y+[tk.eos_token_id] for y in tk(texts,add_special_tokens=False).input_ids]
    raw={"forms":good*24,"familiar":good*8}
    panels,services=stem.evaluate(tk,f,pack,raw)
    assert all(all(panels[n]["Direct"]["grades"]["approved"]) for n in PANEL)
    print("passed",m,l.summarize(rows),info["hist"],len(services),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
