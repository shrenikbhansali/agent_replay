"""When a fallback succeeds, credit either its input or the original trigger. No generated labels."""
import os,sys,time,sqlite3
from pathlib import Path
from collections import Counter
import readback1053 as audit
from readback1053 import f,p,q,c,l,br,ap,live,lit,ROOT,sha,read,put,hx,CAP,parse
DOC=ROOT/"notes/1061_pre.md"
GATES=("Retry","Filter","Convert","Direct")
CREDITS=("Actual","Original","Half")
def split(a):
    mode,parent,gate,credit=a.split("_")
    assert mode in ("Fixed","Stream") and parent in ("Replay","Block") and gate in GATES
    assert credit in CREDITS and (gate!="Direct" or credit=="Actual")
    return mode,parent,gate,credit
def context(m,s,a):
    mode,parent,gate,credit=split(a)
    branch="Break_"+parent
    b,weights,book,origin,sig=audit.context(m,s,branch)
    files=[Path(__file__),DOC,Path(audit.__file__),audit.DOC]
    origin2=None
    if mode=="Fixed":
        dst=c.dest(1053,m,s,branch);proof=read(dst/"checked.json")
        origin2=c.folder(1053,m,s,branch,proof["gpu"])
        z=read(origin2/"sealed.json")
        assert z["sig"]==sig and z["job"]==proof["gpu"] and z["hashes"]==f.assets(origin2)
        assert proof["sealed"]==sha(origin2/"sealed.json") and proof["summary"]==sha(dst/"summary.json")
        files+=[origin2/"generations.json",origin2/"sealed.json",dst/"checked.json",dst/"summary.json"]
    assert weights[-1]==origin/"round4.safetensors"
    return b,weights[-1],book,origin,origin2,dict(model=m,seed=s,arm=a,files={**sig["files"],**c.pins(files)})
def groups(xs):
    bucket={}
    for i,service in enumerate(sorted(p.data.SERVICES)):
        ds={x["dialogue"] for x in xs if x["service"]==service}
        assert len(ds)==13 and not ds&bucket.keys(),(service,len(ds))
        for j,key in enumerate(sorted(ds,key=lambda t:hx(["1061",t]))):
            bucket[key]=(3*i+j)%5
    assert len(bucket)==130 and set(Counter(bucket.values()).values())=={26}
    ids=[[i for i,x in enumerate(xs) if bucket[x["dialogue"]]==t] for t in range(5)]
    assert sorted(sum(ids,[]))==list(range(305))
    return ids
def setup(tk,b,book,origin,origin2,s,a):
    mode,parent,gate,credit=split(a)
    xs=live.partition(b)[4];pos=live.layout(b,xs,s,"Break",4)
    variants,mismatch,offers=audit.prompts(tk,b,book,xs,pos)
    assert all(mismatch) and offers==variants["X"]
    maps=audit.refs(b,book)
    base={k:variants[k] for k in "XFC"}
    ev,info=lit.panel(tk,b)
    frozen=None
    if mode=="Fixed":
        generated=read(origin2/"generations.json")[-1]
        trace=read(origin2/"sealed.json")["design"][-1]
        actual=read(origin/"generations.json")["records"][-1]
        assert hx(actual)==trace["original"] and hx(offers)==trace["previous"]
        assert all(hx(base[k])==trace["designs"][k]["ids"] for k in base)
        frozen={"X":actual,"F":generated["F"],"C":generated["C"]}
        assert all(len(u)==305 for u in frozen.values())
    units=groups(xs) if mode=="Stream" else [list(range(305))]
    meta=dict(panels={k:hx(t) for k,t in ev.items()},variants={k:hx(t) for k,t in base.items()},
              units=units,requests=hx([x["key"] for x in xs]),layout=hx(pos),version=hx(info))
    return (xs,pos,base,maps,frozen,units),ev,info,meta

def legal(tk,y,menu):
    # Gate given only proposed output and the active signatures. No request or annotation.
    name,args=parse(l.answer(tk,y,cap=CAP))
    if name not in menu or args is None:return False
    item=menu[name]
    fields=item["fields"]
    req={fields[k] for k in item["required"]}
    return req<=args.keys()<=set(fields.values()) and all(isinstance(u,str) for u in args.values())
def firstview(gate):
    return {"Retry":"X","Filter":"F","Convert":"C","Direct":"X"}[gate]
def eligible(tk,pos,maps,gate,unit,ys):
    assert len(unit)==len(ys)
    return [i for i,y in zip(unit,ys,strict=True) if gate=="Retry" and not legal(tk,y,maps[pos[i]["menu"]])]
def collect(tk,task,gate,unit,engine=None):
    xs,pos,base,maps,frozen,units=task
    def invoke(view,index):
        if frozen is not None:
            assert engine is None
            return [frozen[view][i] for i in index]
        assert engine is not None
        return l.generate(engine,[base[view][i] for i in index],cap=CAP) if index else []
    first=invoke(firstview(gate),unit)
    select=eligible(tk,pos,maps,gate,unit,first)
    return dict(first=first,indices=select,second=invoke("F",select))

def learn(tk,task,book,s,gate,credit,unit,samples):
    xs,pos,base,maps,frozen,units=task
    first=firstview(gate);lst=samples["first"]
    idx=eligible(tk,pos,maps,gate,unit,lst)
    assert samples["indices"]==idx
    if frozen is not None:assert samples==collect(tk,task,gate,unit)
    retries=dict(zip(idx,samples["second"],strict=True))
    allread=[];approved=[]
    for i,y in zip(unit,lst,strict=True):
        x,z=xs[i],pos[i];cur=z["menu"]
        def measure(tok):
            assert tok and len(tok)<=CAP and all(type(t)==int and t>=0 for t in tok)
            a,b,c0,m,opp=audit.mark(l.answer(tk,tok,cap=CAP),x,cur,book,maps)
            assert b==legal(tk,tok,maps[cur]) and a<=b
            return dict(exact=a,valid=b,repair=c0,method=m,old=opp,legal_wrong=b-a)
        one=measure(y)
        view=first
        ans=y
        if i in retries:
            assert not one["valid"]
            view="F";ans=retries[i]
        final=measure(ans)
        if gate=="Retry":assert int(i in retries)==1-one["valid"]
        if final["exact"]:
            assert ans[-1]==tk.eos_token_id and len(ans)+max(len(base[k][i]) for k in ("X",view))<=4096
            approved.append((x["key"],i,view,ans))
        cost=[len(base[first][i]),len(y)]
        if i in retries:cost.extend([len(base[view][i]),len(ans)])
        first_record={"first_"+k:v for k,v in one.items()}
        allread.append(dict(**first_record,**final,retry=int(i in retries),attempts=1+int(i in retries),
                  cost=sum(cost),inputs=sum(cost[::2]),outputs=sum(cost[1::2]),
                  rescued=final["exact"]-one["exact"],alterable=final["exact"]*int(view!="X")))
    scores={k:[a[k] for a in allread] for k in allread[0]}
    assert sum(scores["exact"])==len(approved) and sum(scores["retry"])==len(retries)
    # All assignments see both physical inputs attached to the literal same successful answer.
    approved.sort(key=lambda z:hx(["1061order",s,z[0]]))
    assert len({z[0] for z in approved})==len(approved)
    steps=[];moved=0
    for j,(key,i,view,ans) in enumerate(approved):
        if j%4==0:steps.append([])
        w={"Actual":0.0,"Original":1.0,"Half":0.5}[credit]
        if view=="X":w=0.
        moved+=w
        steps[-1].extend([(key,base[k][i],ans,amt) for k,amt in ((view,1-w),("X",w))])
    bill=l.summarize(steps)
    assert bill["mass"]==len(approved) and bill["steps"]==(len(approved)+3)//4
    assert bill["n"]==2*len(approved)
    if credit!="Half":assert bill["nonzero"]==len(approved)
    return steps,dict(scores=scores,train=bill,physical=hx([[r[:3] for r in t] for t in steps]),ordered=hx(approved),
                      accepted=len(approved),first=hx(lst),second=hx(retries),exchanged=moved,train_hash=hx(steps))
def assets(d):return {**f.assets(d),**c.pins([d/"adapter.safetensors"])}
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    mode,parent,gate,credit=split(a)
    b,w,book,d,d2,sig=context(m,s,a)
    assert not c.dest(1061,m,s,a).exists()
    folder=c.folder(1061,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    tk=q.r.CachedSize(engine.tok)
    task,ev,info,meta=setup(tk,b,book,d,d2,s,a)
    history=[];trace=[]
    for part,unit in enumerate(task[-1]):
        answers=collect(tk,task,gate,unit,engine if mode=="Stream" else None)
        steps,row=learn(tk,task,book,s,gate,credit,unit,answers)
        bill=l.train(engine,steps) if steps else None
        history.append(answers);trace.append(dict(info=row,bill=bill))
        print(m,a,part,len(unit),row["accepted"],len(answers["indices"]),row["exchanged"],round(time.monotonic()-t0,2),flush=True)
    ap.core.save(engine,folder/"adapter.safetensors")
    raw={}
    for k,v in ev.items():
        raw[k]=l.generate(engine,v,cap=CAP)
        print(m,a,k,round(time.monotonic()-t0,2),flush=True)
    put(folder/"generations.json",dict(history=history,probes=raw))
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,meta=meta,trace=trace,hashes=assets(folder),
             seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    mode,parent,gate,credit=split(a)
    b,w,book,d,d2,sig=context(m,s,a)
    folder=c.folder(1061,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["hashes"]==assets(folder) and z["sig"]==sig
    tk=q.r.CachedSize(c.get_tokenizer(m))
    task,ev,info,meta=setup(tk,b,book,d,d2,s,a)
    assert z["meta"]==meta
    raw=read(folder/"generations.json");trace=[]
    for unit,out,event in zip(task[-1],raw["history"],z["trace"],strict=True):
        steps,row=learn(tk,task,book,s,gate,credit,unit,out)
        assert event["info"]==row
        if steps:l.checkbill(event["bill"],steps)
        else:assert event["bill"] is None
        trace.append(dict(row,padded=event["bill"]["padded"] if steps else 0))
    generations=raw["probes"]
    assert generations.keys()==ev.keys() and all(len(v)==730 for v in generations.values())
    grades=lit.grade(tk,generations,b,info)
    results=dict(model=m,seed=s,arm=a,meta=meta,grades=grades,trace=trace,peak=z["peak"],seconds=z["seconds"])
    print(m,a,[u["accepted"] for u in trace],sum(grades["X"]),flush=True)
    c.certify(folder,c.dest(1061,m,s,a),results,job)
def pre(m,s="94301",parent="Replay"):
    a="Fixed_"+parent+"_Retry_Actual";b,w,book,d,d2,sig=context(m,s,a)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    task,ev,info,meta=setup(tk,b,book,d,d2,s,a)
    history=read(c.dest(1053,m,s,"Break_"+parent)/"summary.json")["trace"][-1]["scores"]
    units=groups(task[0])
    assert sorted(sum(units,[]))==list(range(305))
    for gate in GATES:
        view=firstview(gate)
        ref=history[view]
        correct=[y if gate!="Retry" or ref["valid"][i] else history["F"]["exact"][i] for i,y in enumerate(ref["exact"])]
        one=list(range(305))
        stats={}
        for unit in [one]+units:
            ans=collect(tk,task,gate,unit)
            ident={}
            for credit in CREDITS:
                steps,row=learn(tk,task,book,s,gate,credit,unit,ans)
                for k in ("physical","ordered","first","second","accepted","scores"):
                    assert ident.setdefault(k,row[k])==row[k]
                assert row["scores"]["exact"]==[correct[i] for i in unit]
                assert row["scores"]["first_exact"]==[ref["exact"][i] for i in unit]
                assert row["scores"]["first_valid"]==[ref["valid"][i] for i in unit]
                if unit==one:stats[credit]=row["exchanged"]
        print(m,s,parent,gate,sum(correct),stats,flush=True)
    a=a.replace("Fixed","Stream")
    b,w,book,d,d2,sig=context(m,s,a)
    assert d2 is None
    dummy,more,_,z=setup(tk,b,book,d,d2,s,a)
    assert z==dict(meta,units=units) and more==ev and dummy[4] is None
    print(m,s,parent,"passed",[len(t) for t in units],flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])

