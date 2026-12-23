"""Training without labeled edit values. Reuse an earlier policy only on an identical schedule."""
import os,time,sqlite3,sys,tempfile,json,itertools
from pathlib import Path
import header1078 as stem
import credit1073 as old
import repeat1080 as prior
from credit1073 import w,c,q,l,d,e,put,sha,read,hx,ROOT,ap,br,CAP
from cxpanel import st
DOC=ROOT/"notes/1083_pre.md"
HERE=Path(__file__).resolve()
BASE=ROOT/"results/program/1082/stem.json"
RULES=("Change","Valid","Sample")
ARMS=("Replay","Split","Half")
def split(a):
    rule,mode=a.split("_");assert rule in RULES and mode in ARMS
    return rule,mode
def context(m,s,a):
    rule,mode=split(a)
    fixture,f,z,trail,sig=prior.context(m,s,mode)
    return fixture,f,z,trail,dict(model=m,seed=s,arm=a,files={**sig["files"],**c.pins([HERE,DOC,BASE])})
def proposals(tk,log):
    visible=[]
    for op,prompt,digest,y in log:
        row=old.visible(tk,(op,prompt,digest,y))
        prior_call=json.loads(row["block"].split("\nEarlier call: ")[1].split(" ",1)[1])
        proposal=w.valid(tk,op,y) if y else None
        ok=proposal is not None
        if ok and prior_call[e.FIELD[op]]!=proposal[e.FIELD[op]]:
            back=dict(proposal);back[e.FIELD[op]]=prior_call[e.FIELD[op]]
            assert e.valid(op,back)
        else:back=None
        visible.append((op,digest,row["key"],ok,back))
    return visible
def select(rows,s,outcomes):
    valid=[int(y[3]) for y in rows]
    accept=[int(y[4] is not None and z==y[1]) for y,z in zip(rows,outcomes,strict=True)]
    sample=[0]*len(rows)
    for op in ("Window","Swatch"):
        n=sum(flag for flag,r in zip(accept,rows) if r[0]==op)
        order=sorted((j for j,x in enumerate(rows) if x[0]==op and valid[j]),key=lambda j:hx(["1083",s,rows[j][2]]))
        assert n<=len(order)
        for j in order[:n]:sample[j]=1
    assert sum(sample)==sum(accept)
    return dict(Change=accept,Valid=valid,Sample=sample)
def audit(tk,m,s,fixture,folder,dest,trail):
    log,seq,ids,design=old.collect(tk,fixture,folder,dest,trail,gate="valid")
    observed=read(dest/"summary.json")
    heads=stem.headers(tk);assert heads==observed["heads"]
    queried=proposals(tk,log)
    dispatch=[w.action(t,r[4]) for t,r in zip(seq["practice"],queried,strict=True)]
    actual=w.invoke(fixture,dispatch)
    answers=[actual[e.key(*t)]["sha"] if t[-1] is not None else None for t in dispatch]
    bits=select(queried,s,answers)
    check=read(BASE)["practice"][m]["all"]["Change"]
    assert hx(bits["Change"])==check["admission"] and sum(a is not None for a in answers)==check["calls"]
    assert bits["Valid"]==observed["panels"]["practice"]["Direct"]["grades"]["valid"]
    assert design==observed["design"]
    return log,ids,heads,bits,dict(queries=sum(z is not None for z in answers),distinct=len(actual),receipt=hx(actual),
        digests=hx(answers),accepts={k:hx(v) for k,v in bits.items()})
def condition(tk,m,s,group,fixture,folder,dest,trail,raw):
    log,ids,heads,bits,stats=raw
    chosen=bits[group]
    selected=[(op,text,digest,y if use else None) for (op,text,digest,y),use in zip(log,chosen,strict=True)]
    assert all((r[-1] is not None)==bool(use) for r,use in zip(selected,chosen))
    base=old.bank(tk,selected,s)
    exposed={hx([digest,text]):(ids["practice"][j]+heads[op],y[len(heads[op]):])
              for j,(op,text,digest,y) in enumerate(selected) if y}
    mapping={hx([digest,text]):heads[op] for op,text,digest,y in selected}
    z=read(folder/"sealed.json")
    panels=("test","word")
    seq=w.sequences(fixture)
    pack=({n:seq[n] for n in panels},{n:ids[n] for n in panels},{n:z["design"][n] for n in panels},heads,{n:z["info"][n] for n in panels})
    return base,mapping,exposed,pack
def checked(material,ref,raw,dest,s,a):
    group,mode=split(a)
    rows,meta=prior.allocate(material,s,mode)
    before,reference=prior.allocate(ref,s,mode)
    flags=raw[3][group];truth=read(dest/"summary.json")["panels"]["practice"]["Direct"]["grades"]["approved"]
    added=sum(x and not y for x,y in zip(flags,truth,strict=True))
    lost=sum(y and not x for x,y in zip(flags,truth,strict=True))
    equal=flags==truth
    assert equal==(rows==before)==(hx(rows)==hx(before))==(meta==reference)
    assert sum(flags)==meta["entries"]==len(material[2])
    audit=dict(**raw[-1],rule=group,ids=hx(flags),wrong=added,lost=lost,original=hx(before))
    return rows,dict(**meta,gate=audit,same=equal)
def prep(tk,m,s,a,fixture,folder,dest,trail):
    group,mode=split(a)
    raw=audit(tk,m,s,fixture,folder,dest,trail)
    material=condition(tk,m,s,group,fixture,folder,dest,trail,raw)
    ref=prior.evidence(tk,s,fixture,folder,dest,trail)
    rows,meta=checked(material,ref,raw,dest,s,a)
    assert not meta["same"]
    return rows,material[3],meta
def assets(f):return old.assets(f)
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    fixture,folder,dest,trail,sig=context(m,s,a)
    assert not c.dest(1083,m,s,a).exists()
    f=c.folder(1083,m,s,a,job);f.mkdir(exist_ok=False)
    eng=br.init(m,s,f,None)
    rows,pack,meta=prep(q.r.CachedSize(eng.tok),m,s,a,fixture,folder,dest,trail)
    assert not meta["same"]
    print(m,s,a,l.summarize(rows),meta["eligible"],meta["changed"],flush=True)
    bill=l.train(eng,rows)
    ap.core.save(eng,f/"adapter.safetensors");t1=time.monotonic()
    seq,ids,design,heads,info=pack
    out={}
    for name,items in seq.items():
        out[name]=stem.generate(eng,items,ids[name],heads)
        print(m,a,name,len(items),round(time.monotonic()-t0,2),flush=True)
    put(f/"generations.json",out)
    assert context(m,s,a)[-1]==sig
    put(f/"sealed.json",dict(job=job,sig=sig,steps=hx(rows),details=meta,bill=bill,hashes=assets(f),
        seconds=time.monotonic()-t0,train=t1-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    fixture,folder,dest,trail,sig=context(m,s,a)
    f=c.folder(1083,m,s,a,job);z=read(f/"sealed.json")
    assert z["sig"]==sig and z["job"]==job and z["hashes"]==assets(f)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,pack,meta=prep(tk,m,s,a,fixture,folder,dest,trail)
    assert z["steps"]==hx(rows) and z["details"]==meta
    l.checkbill(z["bill"],rows)
    panels,records=stem.evaluate(tk,fixture,pack,read(f/"generations.json"))
    body=dict(details=meta,panels=panels,train=z["train"],seconds=z["seconds"],peak=z["peak"],
        cost=l.summarize(rows),padded=z["bill"]["padded"])
    w.register(f,1083,job,m,s,a,body,records)
def pre(m,s="107301"):
    fixture,folder,dest,trail,sig=context(m,s,"Change_Replay")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    raw=audit(tk,m,s,fixture,folder,dest,trail)
    ref=prior.evidence(tk,s,fixture,folder,dest,trail)
    arms={}
    for group in RULES:
        material=condition(tk,m,s,group,fixture,folder,dest,trail,raw)
        for mode in ARMS:
            name=group+"_"+mode
            rows,meta=checked(material,ref,raw,dest,s,name)
            print(m,s,name,meta["entries"],meta["gate"]["wrong"],meta["gate"]["lost"],meta["same"],flush=True)
            arms[name]=dict(details=meta,steps=hx(rows),cost=l.summarize(rows))
    assert set(arms)=={x+"_"+y for x,y in itertools.product(RULES,ARMS)}
    assert all(arms["Sample_"+mode]["cost"]["mass"]==arms["Change_"+mode]["cost"]["mass"] for mode in ARMS)
    pack=material[3]
    trial=read(folder/"generations.json")
    panels,records=stem.evaluate(tk,fixture,pack,{n:trial[n] for n in pack[0]})
    assert all(panels[k]==read(dest/"summary.json")["panels"][k] for k in panels)
    with tempfile.TemporaryDirectory(dir=ROOT/"runs") as tmp:w.receipt(Path(tmp),dict(panels=panels),records)
    st.export(st.RESULTS/"1083"/"inputs"/(m+"_"+s+".json"),dict(job=os.environ["SLURM_JOB_ID"],
                model=m,seed=s,pins=sig["files"],arms=arms))
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
