"""Edit only sentence order in the second log of the one-attempt experiment."""
from pathlib import Path
import sys,os,time,re
import learn1142 as base
from learn1142 import p,v,c,d,q,maps,st,l,ROOT,MODELS,ORDERS,sha,read,hx,SEED
from send1141 import f,br,origin,put,color,receipt
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1151_pre.md"
REF=c.P/"1142/once.json"
FLIPS={"Once":0,"Old":2,"New":1,"Both":3}
N=1151
def context(n,m,s,a):
    rule,t,h=a.split("_")
    assert n==N and rule in FLIPS and rule!="Once" and (t,m) in v.ADJ and h in "EO" and s==SEED
    orig="Once_"+t+"_"+h
    task,ref,pair,manifest,sig=base.context(1142,m,s,orig)
    pins=sig["files"]
    pins.update(c.pins([HERE,DOC,REF]))
    report=read(REF)
    data=st.check(1142,m,s,orig,pins)
    for k,z in pins.items():
        if k in report["pins"]:assert z==report["pins"][k],k
    earlier=report["checks"][m];mark=earlier["arms"][t][h]
    assert mark["gpu"]==read(c.dest(1142,m,s,orig)/"checked.json")["gpu"]
    assert mark["steps"]==data["steps"] and mark["cost"]==data["details"]["cost"]
    assert earlier["common"]["device"]==sig["device"] and data["initial"]==sig["initial"]
    assert mark["answers"]==data["details"]["answers"] and sig["bin"]==8
    sig.update(arm=a,study=N,control=mark,common=earlier["common"])
    return task,ref,pair,manifest,sig

ORDER=re.compile(r"(Position [12] gives (?:longitude|latitude)\.) (Position [12] gives (?:longitude|latitude)\.)")
def change(text,mask):
    count=[]
    def edit(match):
        bit=2>>len(count)
        count.append(bit)
        return match[2]+" "+match[1] if mask&bit else match[0]
    result=ORDER.sub(edit,text)
    assert count==[2,1] and (text==result)==(mask==0)
    return result

def bank(tk,task,design,stream,rule,original):
    old,physical,indices=original
    seq=d.sequence(task,"practice")
    mask=FLIPS[rule];edits=[]
    for ix,(i,j) in enumerate(indices):
        assert stream["order"][ix]==i and stream["attempt"][i]==j
        k=4*i+j//4
        before=ORDERS[j%4];after=ORDERS[(j%4)^mask]
        assert p.odd(j^mask)==(p.odd(j)^(mask in (1,2)))
        raw=origin.changed(seq[k],"Named",before)
        new=change(raw,mask)
        assert new==origin.changed(seq[k],"Named",after) and change(new,mask)==raw
        for a,b in ((raw,before),(new,after)):
            assert hx(a)==design["forms"][b]["prompts"][k]
        y=d.form(d.intended(*seq[k][:3]))
        assert hx(y)==design["targets"][k]
        edits.append([(str(k)+"_"+after,new,y,1.)])
    tokens=l.tokenize(tk,edits)
    assert len(old)==len(tokens)==len(indices)==256
    for left,right in zip(old,tokens,strict=True):
        assert len(left)==len(right)==1
        _,x,y,w=left[0];_,x2,y2,w2=right[0]
        assert y==y2 and w==w2 and sorted(x)==sorted(x2)
        assert x!=x2
    return original,tokens,hx(tokens)

def assign(m,a,pair,manifest,sig,book):
    rule,t,h=a.split("_")
    orig,tokens,physical=book
    rows,info=base.assign(m,"Once_"+t+"_"+h,pair,manifest,orig)
    assert hx(rows)==sig["control"]["steps"] and info["answers"]==sig["control"]["answers"]
    assert info["physical"]==sig["common"]["physical"]!=physical
    assert info["retained"]==sig["control"]["retained"]
    steps=[];kept=[];miss=0
    for pos,block in enumerate(rows):
        assert len(block)==8
        sub=[]
        for z,(key,inp,y,w) in enumerate(block):
            k=pos*8+z
            j,b,r,_=tokens[k][0]
            assert sorted(b)==sorted(inp) and r==y
            i,old=key.split("_");ii,new=j.split("_")
            assert i==ii and ORDERS.index(old)^FLIPS[rule]==ORDERS.index(new)
            if w:
                assert w==1 and pair[h]["selection"][old]["canonical"][int(i)]==pair[h]["design"]["targets"][int(i)]
                yes=pair[h]["selection"][new]["canonical"][int(i)]
                if yes:assert yes==pair[h]["design"]["targets"][int(i)]
                else:miss+=1
                kept.append([j,w])
            sub.append((j,b,r,w))
        steps.append(sub)
    assert len(steps)==32 and l.summarize(steps)==sig["control"]["cost"]==info["cost"]
    assert hx(steps)!=sig["control"]["steps"] and len(kept)==info["cost"]["nonzero"]
    info.update(physical=physical,retained=hx(kept),would_fail=miss)
    return steps,info
def prepare(tk,task,ref,pair,manifest,sig):
    a=sig["arm"]
    args=(pair["E"]["design"],manifest["stream"])
    book=bank(tk,task,*args,a.split("_")[0],base.bank(tk,task,True,*args))
    steps,info=assign(sig["model"],a,pair,manifest,sig,book)
    ids,ptr,meta=f.prompts(tk,task,"Named")
    assert hx(ids)==sig["common"]["evaluation"] and hx(ptr)==sig["common"]["indices"]
    return steps,ids,ptr,dict(**info,eval=hx(ids),ptr=hx(ptr),tests=meta)
def run(n,m,s,a):
    import torch
    time0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    v0=context(n,m,s,a);sig=v0[-1]
    assert not c.dest(n,m,s,a).exists()
    out=c.folder(n,m,s,a,job);out.mkdir(exist_ok=False)
    engine=br.init(m,s,out,None);initial=color.initial(engine)
    assert initial==sig["initial"] and read(out/"environment.json")["device"]==sig["device"]
    rows,ids,ptr,info=prepare(q.r.CachedSize(engine.tok),*v0)
    start=time.monotonic();bill=l.train(engine,rows);trained=color.initial(engine);finish=time.monotonic()
    assert trained!=initial and bill["padded"]==sig["common"]["padded"]
    raw=[]
    for j in range(0,len(ids),1600):
        raw.extend(l.generate(engine,ids[j:j+1600],cap=maps.CAP))
        print(m,a,len(raw),round(time.monotonic()-time0,2),flush=True)
    assert len(raw)==6400
    put(out/"predictions.json",raw);put(out/"pointers.json",ptr)
    assert context(n,m,s,a)[-1]==sig
    put(out/"sealed.json",dict(sig=sig,job=job,hashes=origin.base.assets(out),initial=initial,trained=trained,
        steps=hx(rows),details=info,bill=bill,seconds=time.monotonic()-time0,train=finish-start,
        peak=torch.cuda.max_memory_allocated()),True)
def verify(n,job,m,s,a):
    v0=context(n,m,s,a);sig=v0[-1]
    out=c.folder(n,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["sig"]==sig and seal["hashes"]==origin.base.assets(out) and seal["job"]==job
    assert seal["initial"]==sig["initial"] and read(out/"environment.json")["device"]==sig["device"]
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,ptr,info=prepare(tk,*v0)
    assert info==seal["details"] and seal["steps"]==hx(rows) and ptr==read(out/"pointers.json")
    l.checkbill(seal["bill"],rows)
    assert seal["bill"]["padded"]==sig["common"]["padded"]
    raw=read(out/"predictions.json")
    assert len(raw)==len(ids)==6400
    panels,images=origin.base.expand(tk,v0[0],v0[1],raw,ptr)
    body=dict(panels=panels,details=info,padded=seal["bill"]["padded"],
           **{k:seal[k] for k in ("steps","initial","trained","seconds","train")})
    receipt.register(out,n,job,m,s,a,body,images)

def pre(n,m):
    tk=q.r.CachedSize(c.get_tokenizer(m))
    for t,j in v.ADJ:
        if j!=m:continue
        for h in "EO":
            task,ref,pair,manifest,sig=context(n,m,SEED,"Old_"+t+"_"+h)
            args=(pair["E"]["design"],manifest["stream"])
            base0=base.bank(tk,task,True,*args)
            for rule in ("Old","New","Both"):
                a=rule+"_"+t+"_"+h
                bank0=bank(tk,task,*args,rule,base0)
                steps,info=assign(m,a,pair,manifest,sig,bank0)
                print(m,a,info["cost"]["nonzero"],info["would_fail"],flush=True)
    print("passed",m)
if __name__=="__main__":
    {"pre":pre,"run":run,"verify":verify}[sys.argv[1]](N,*sys.argv[2:])
