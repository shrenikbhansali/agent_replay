"""Retain the same teacher tokens once per dialogue. Swap only the order of two worked examples."""
import sys,os,sqlite3,time
from pathlib import Path
from collections import Counter
import numpy as np
import retrieved1104 as h
from retrieved1104 import p,l,q,br,c,ap,v,CAP,ROOT,read,put,hx,sha,parse,dump,MODELS,SEED
import inherit1093 as controls
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1105_pre.md"
POLICIES=("Lead","Trail","Rank","Random","Inverse","Soft","Full")
PANELS=("R","L","D")
def decode(a):
    teacher,policy,start=a.split("_")
    assert teacher in MODELS and policy in POLICIES and start in ("Cold","Warm")
    return teacher,policy,start
def collector(teacher):
    b,wt,sig=h.context(teacher,SEED,h.ARM)
    check=c.dest(1104,teacher,SEED,h.ARM)/"checked.json"
    cert=read(check);f=c.folder(1104,teacher,SEED,h.ARM,cert["gpu"])
    seal=read(f/"sealed.json")
    assert cert["sealed"]==sha(f/"sealed.json") and cert["summary"]==sha(check.with_name("summary.json"))
    assert seal["sig"]==sig and seal["job"]==cert["gpu"] and seal["hashes"]==h.assets(f)
    body=read(check.with_name("summary.json"));assert body["info"]==seal["info"]
    raw=read(f/"generations.json")
    tk=q.r.CachedSize(c.get_tokenizer(teacher))
    assert h.grade(tk,b,body["info"],raw)==body["score"]
    body["canonical"]=[[int(ok and l.answer(tk,raw[2*j+i],cap=CAP)["text"]==x["call"])
        for i,ok in enumerate(body["score"]["bits"][j])] for j,x in enumerate(b["wave1"])]
    return b,body,raw,{**sig["files"],**h.assets(f),**c.pins([check,check.with_name("summary.json"),f/"sealed.json"])}
def context(m,s,a):
    assert 94301<=int(s)<=94309
    teacher,policy,start=decode(a)
    b,data,raw,pins=collector(teacher)
    other,files=h.benchmark(m,SEED)
    assert b==other
    assert all(files.get(k,x)==x for k,x in pins.items())
    more=[HERE,DOC,Path(ap.core.__file__),controls.HERE,controls.DOC]
    wt=None
    if start=="Warm":
        fold,ck=p.verified(m,SEED)
        wt=fold/"parent.safetensors"
        more.extend([ck,wt,fold/"sealed.json"])
    return b,data,raw,wt,dict(model=m,seed=s,arm=a,teacher=teacher,start=start,files={**pins,**files,**c.pins(more)})
def design(b,data,raw,s,policy):
    assert policy in POLICIES
    idx,hits=h.plan(b,"wave1");scores=data["score"]
    assert idx==data["info"]["docs"] and hits==data["info"]["hits"]
    assert len(idx)==733 and len(raw)==1466
    take=[j for j,y in enumerate(scores["bits"]) if any(y)]
    xs=b["wave1"]
    take.sort(key=lambda j:hx(["1105",s,xs[j]["key"]]))
    comp=[];choices=[];teacher_tokens=[];positions=Counter()
    for j in take:
        ok=scores["bits"][j]
        pos=hits[j]
        same,eligible=scores["meta"][j]
        assert eligible==int(bool(same) and pos>=0)
        assert same==int(all(ok) and raw[2*j]==raw[2*j+1])
        which=0 if ok[0] else 1
        w=[float(i==which) for i in range(2)]
        if eligible:
            coin=int(hx(["1105 coin",xs[j]["key"]])[:8],16)%2
            first=dict(Lead=pos,Trail=1-pos,Rank=0,Inverse=1,Random=coin,Soft=.5,Full=0)[policy]
            w=[1.-first,float(first)]
        if policy=="Full":w=list(map(float,ok))
        assert all(not v0 or flag for v0,flag in zip(w,ok,strict=True))
        positions["rank"]+=w[0]
        if pos>=0:
            positions["lead"]+=w[pos];positions["trail"]+=w[1-pos]
        else:positions["outside"]+=sum(w)
        if policy!="Full":assert sum(w)==1
        actual=[]
        for i in range(2):
            if not w[i]:continue
            expect=hx(raw[2*j+i])
            assert expect==scores["tokens"][j][i]
            if policy!="Full":assert raw[2*j+i]==raw[2*j+which]
            actual.extend([expect]*int(w[i]*2))
        teacher_tokens.append(actual)
        comp.append(w);choices.append([j,*w])
    assert len(take)==scores["counts"]["answered"]
    assert sum(map(sum,comp))==(scores["counts"]["approved"] if policy=="Full" else len(take))
    ncanon=sum(w*x for j,pair in zip(take,comp,strict=True) for w,x in zip(pair,data["canonical"][j],strict=True))
    return take,comp,dict(canonical=ncanon,positions=dict(positions),teacher=hx(teacher_tokens),decisions=hx(choices),
                           sequence=hx(take),population=scores["counts"])
def pack(tk,b,data,raw,s):
    take,_,_=design(b,data,raw,s,"Rank")
    docs=data["info"]["docs"];steps=[]
    for j in take:
        x=b["wave1"][j]
        assert x["call"]==x["action"]+" "+dump(x["args"])
        sets=(docs[j],docs[j][::-1])
        steps.append([(x["key"]+"_"+str(i),h.inputtext(b,x,order),x["call"],1.) for i,order in enumerate(sets)])
    pairs=l.tokenize(tk,steps);hist=[];keys=[];targets=[]
    for j,((a,x,y,u),(a2,x2,y2,v0)) in zip(take,pairs,strict=True):
        assert y==y2 and x!=x2 and Counter(x)==Counter(x2)
        hist.append(hx(sorted(x)));keys.append([a,a2]);targets.append(hx(y))
    assert len({i for pair in keys for i in pair})==2*len(take)
    tests={}
    for label in ("R","L"):
        tests[label],info=h.encode(tk,b,"dev_eval",label=="L")
        assert not info["changed"]
    tests["D"]=l.inputs(tk,[p.prompt(b,x,"D") for x in b["dev_eval"]])
    assert max(len(v0) for panel in tests.values() for v0 in panel)+CAP<=4096
    info=dict(hist=hx(hist),physical=hx(pairs),targets=hx(targets),tests=hx(tests),
              keys=hx(keys),n=len(pairs),tokens={k:sum(map(len,v0)) for k,v0 in tests.items()})
    return pairs,tests,info
def assign(b,data,raw,s,policy,packed):
    pairs,tests,common=packed
    take,weights,meta=design(b,data,raw,s,policy)
    assert len(take)==len(pairs)==len(weights)
    rows=[];mass=[];credit=[]
    for j in range(0,len(take),4):
        batch=[]
        for pair,wp in zip(pairs[j:j+4],weights[j:j+4],strict=True):
            batch.extend((a,x,y,v0) for (a,x,y,_),v0 in zip(pair,wp,strict=True))
        rows.append(batch);mass.append(sum(w for a,x,y,w in batch))
        credit.append([hx(y) for a,x,y,w in batch for _ in range(int(2*w))])
    cost=l.summarize(rows)
    assert cost["steps"]==(len(take)+3)//4 and cost["n"]==2*len(take)
    if policy!="Full":
        assert cost["mass"]==len(take)
        assert cost["nonzero"]==len(take)+(meta["population"]["eligible"] if policy=="Soft" else 0)
    else:assert cost["nonzero"]==cost["mass"]==meta["population"]["approved"]
    return rows,tests,dict(**common,**meta,policy=policy,step_mass=mass,labels=hx(credit),cost=cost)
def paired(x,y,soft=False):
    for k in ("hist","physical","targets","tests","keys","n","tokens","teacher","sequence","population","canonical","step_mass","labels"):
        assert x[k]==y[k],k
    for k in x["cost"]:
        if k!="nonzero" or not soft:assert x["cost"][k]==y["cost"][k]
def prepare(tk,b,data,raw,s,a):
    policy=decode(a)[1]
    packed=pack(tk,b,data,raw,s)
    rows,tests,info=assign(b,data,raw,s,policy,packed)
    if policy!="Full":
        rank=assign(b,data,raw,s,"Rank",packed)[-1]
        paired(info,rank,policy=="Soft")
    return rows,tests,info
def assets(f):return c.pins([f/k for k in ("environment.json","generations.json","adapter.safetensors")])
def run(m,s,a):
    import torch
    tic=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    b,data,raw,weight,sig=context(m,s,a)
    assert not c.dest(1105,m,s,a).exists()
    f=c.folder(1105,m,s,a,job);f.mkdir(exist_ok=False)
    r=br.init(m,s,f,weight);start=controls.initial(r)
    rows,tests,info=prepare(q.r.CachedSize(r.tok),b,data,raw,s,a)
    print("training",m,s,a,info["cost"],info["positions"],flush=True)
    tick=time.monotonic();bill=l.train(r,rows);ap.core.save(r,f/"adapter.safetensors")
    train=time.monotonic()-tick
    out={}
    for key in PANELS:
        out[key]=l.generate(r,tests[key],cap=CAP)
        print("decoded",m,key,len(out[key]),round(time.monotonic()-tic,2),flush=True)
    put(f/"generations.json",out)
    assert sig==context(m,s,a)[-1]
    put(f/"sealed.json",dict(job=job,sig=sig,hashes=assets(f),details=info,steps=hx(rows),initial=start,bill=bill,
        seconds=time.monotonic()-tic,train=train,peak=torch.cuda.max_memory_allocated()),True)
def grade(tk,b,out):
    idx,hits=h.plan(b,"dev_eval");a=b["archive"];xs=b["dev_eval"]
    assert set(out)==set(PANELS)
    panels={}
    book=b["books"]["0"]
    for key in PANELS:
        n=1 if key=="D" else 2
        assert len(out[key])==n*len(xs)
        scores=[];calls=[];sizes=[]
        for j,(x,docs) in enumerate(zip(xs,idx,strict=True)):
            mark=[];texts=[];sizes0=[]
            for i,seq in enumerate(out[key][j*n:(j+1)*n]):
                res=l.answer(tk,seq,cap=CAP)
                op,args=parse(res)
                ok=int(args is not None)
                hit=int(op==x["action"])
                correct=int(hit and ok and dump(args)==dump(x["args"]))
                valid=int(op in book and ok and set(book[op]["required"])<=set(args)<=set(book[op]["fields"])
                       and all(isinstance(q0,str) for q0 in args.values()))
                assert correct<=valid
                h0=dict(exact=correct,method=hit,valid=valid,parsed=ok,registered=int(op in book),legal_error=valid-correct)
                if n==2:
                    first0=a[docs[i]];last0=a[docs[1-i]]
                    lead=int(first0["action"]==op);trail=int(last0["action"]==op)
                    assert lead+trail<=1
                    h0.update(lead=lead,trail=trail,chosen=lead+trail,parsed_lead=ok*lead,parsed_trail=ok*trail,
                        valid_lead=valid*lead,valid_trail=valid*trail,valid_wrong_lead=(valid-correct)*lead,
                        candidate=int(hit and bool(lead+trail)))
                mark.append(h0);texts.append([op,hx(args) if ok else None]);sizes0.append(len(seq))
            z={k:[v0[k] for v0 in mark] for k in mark[0]}
            scores.append(z);calls.append(texts);sizes.append(sizes0)
        panels[key]=dict(grades={k:[v0[k] for v0 in scores] for k in scores[0]},calls=calls,sizes=sizes,outputs=hx(out[key]))
    return dict(panels=panels,docs=idx,hits=hits)
def verify(job,m,s,a):
    b,data,raw,wt,sig=context(m,s,a)
    f=c.folder(1105,m,s,a,job);z=read(f/"sealed.json")
    assert z["sig"]==sig and z["job"]==job and z["hashes"]==assets(f)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,tests,info=prepare(tk,b,data,raw,s,a)
    assert info==z["details"] and z["steps"]==hx(rows)
    l.checkbill(z["bill"],rows)
    result=grade(tk,b,read(f/"generations.json"))
    c.certify(f,c.dest(1105,m,s,a),dict(model=m,seed=s,arm=a,details=info,**result,
        padded=z["bill"]["padded"],**{k:z[k] for k in ("steps","initial","train","seconds","peak")}),job)
def pre(m,teacher="gr8",s=SEED,start="Cold"):
    b,data,raw,wt,sig=context(m,s,teacher+"_Lead_"+start)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    bank=pack(tk,b,data,raw,s)
    result={a:assign(b,data,raw,s,a,bank)[-1] for a in POLICIES}
    for a,v0 in result.items():
        if a!="Full":paired(v0,result["Rank"],a=="Soft")
    n=data["score"]["counts"]["eligible"]
    assert n>0 and result["Lead"]["positions"]["lead"]-result["Trail"]["positions"]["lead"]==n
    assert result["Rank"]["positions"]["rank"]-result["Inverse"]["positions"]["rank"]==n
    x=bank[0][0]
    assert len(x)==2 and len(x[0][1])==len(x[1][1])
    proof=[("probe"+str(j),p.prompt(b,x0,"D"),x0["call"],1.) for j,x0 in enumerate(b["dev_eval"])]
    ys=[z[2] for z in l.tokenize(tk,[proof])[0]]
    assert max(map(len,ys))<=CAP
    ref={key:ys if key=="D" else [y for y in ys for _ in range(2)] for key in PANELS}
    verified=grade(tk,b,ref)
    assert all(np.asarray(row["grades"]["exact"]).min()==1 for row in verified["panels"].values())
    assert sum(map(sum,verified["panels"]["R"]["grades"]["lead"]))==590
    print("passed",m,s,teacher,start,result["Lead"]["cost"],result["Rank"]["population"],result["Rank"]["canonical"],
       result["Lead"]["positions"],result["Trail"]["positions"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
