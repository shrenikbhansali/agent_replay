"""Selective query risk. No outcomes enter the action gating functions."""
import sys,os,sqlite3,itertools,json,re
from pathlib import Path
from collections import Counter
import numpy as np
import report1007 as offline
from report1007 import previous,agent,c,l,br,r,p,st,j,prior,t
DOC=st.ROOT/"notes/1026_pre.md";NONE=prior.NONE

def observed(text):
    head,context=text.split("\n\nPrevious state:\n",1)
    line,utterance=context.split("\n\nDialogue:\n",1)
    method,body=line.split(" ",1)
    args=json.loads(body)
    assert args is not None and all(isinstance(v,str) for v in args.values())
    return head,method,args,utterance
def norm(t):
    return " ".join(re.findall(r"\w+",t.casefold()))

def policies(prompt,k,raw,old,twin,twice,legal,convert):
    _,method,args,utterance=observed(prompt)
    assert legal((method,args),1-k)
    stale=old if legal(old,1-k) else NONE
    direct=raw if legal(raw,k) else NONE
    route=convert(stale,k,"Own")
    shared=convert(stale,k,"Shared")
    def gate(ok):return direct if ok else NONE
    before=Counter(map(norm,args.values()))
    after=Counter(map(norm,(direct[1] or {}).values()))
    keep=not (before-after)
    source=" "+norm(utterance)+" "
    ground=all(v and " "+v+" " in source for v in (after-before))
    agree=stale!=NONE and stale[0].split(".")[0]==direct[0].split(".")[0] and (
          sorted(stale[1].values())==sorted((direct[1] or {}).values()))
    out={"Direct":direct,"Ground":gate(ground),"Keep":gate(keep),"Both":gate(ground and keep),
         "Route":route,"Agree":gate(route==direct),"AgreeValues":gate(agree),
         "SharedRoute":shared,"SharedAgree":gate(shared==direct)}
    if twice:
        out["Order"]=gate(direct==twin)
        out["OrderBoth"]=gate(direct==twin and keep and ground)
    assert all(v==NONE or legal(v,k) for v in out.values())
    return out

def measure(executor,selected,pan,z,props,bundle,maps):
    menus=j.public();legal,convert=prior.compiler(menus,maps)
    names=[{row[0]:key.lower() for key,row in j.parse(v).items()} for v in menus]
    count=1 if pan=="Natural" else 4
    _,prompts,groups=bundle
    original=np.array(z["matrix"])
    data={}
    for ir,(idx,x,sets) in enumerate(selected):
        assert z["items"][idx]==x["key"]
        for k in (0,1):
            for pos in range(count):
                ix=groups[idx][k]["X"][pos]
                iy=groups[idx][1-k]["C"][pos]
                assert prompts[ix].replace(menus[k],menus[1-k])==prompts[iy]
                twin=NONE
                if count>1:
                    iz=groups[idx][k]["X"][pos^1]
                    h1,m1,d1,t1=observed(prompts[ix])
                    h2,m2,d2,t2=observed(prompts[iz])
                    assert (h1,m1,d1,t1)==(h2,m2,d2,t2)
                    assert list(d2)==list(d1)[:2][::-1]+list(d1)[2:]
                    twin=props[iz]
                calls=policies(prompts[ix],k,props[ix],props[iy],twin,count>1,legal,convert)
                # Scoring begins here. No previous or current answer accessed by policies.
                w=pos//2
                before=r.world(x,w)[0]
                oldset=executor.query(x["service"],before)
                expected=original[idx,k,z["views"].index("X"),pos,z["metrics"].index("exact")]
                assert expected==r.grade(x,k,w,props[ix],pan=="Natural")["exact"]
                store={}
                for name,call in calls.items():
                    if name not in data:data[name]=np.zeros((len(selected),2,count,7),np.int16)
                    q=repr(call)
                    if q not in store:
                        out=offline.serve(names,call,k,executor,legal)
                        status,book=offline.grade(out,x,w,sets)
                        abstain=out is None
                        same=status==4
                        wrong=status==3 or (status==1 and bool(out[1]))
                        empty=not (same or wrong or abstain)
                        repeat=wrong and out[0]==x["service"] and out[1]==oldset
                        strict=r.grade(x,k,w,call,pan=="Natural")["exact"]
                        store[q]=(same,wrong,empty,abstain,book,repeat,strict)
                    data[name][ir,k,pos]=store[q]
    results={}
    for name,mat in data.items():
        assert (mat[:,:,:,:4].sum(3)==1).all()
        good,bad,empty,abstain,book,repeat,strict=mat.transpose(3,0,1,2)
        assert (book<=good).all() and (repeat<=bad).all()
        level=dict(good=good,wrong=bad,empty=empty,abstain=abstain,book=book,repeat=repeat,state=strict,
                   nonempty=good+bad,u1=good-bad,u3=good-3*bad,u10=good-10*bad)
        for n,v in level.items():results[name+"/"+n]=v.mean((1,2))
        results[name+"/all"]=good.min(2).mean(1)
        results[name+"/all_state"]=strict.min(2).mean(1)
    for k in list(results):
        suffix=k.split("/")[1]
        if k.startswith("Direct/") or suffix not in ("good","wrong","u3","nonempty"):continue
        results["delta_"+k]=results[k]-results["Direct/"+suffix]
    return results

def summary(rows,groups,mask):
    y=p.combine(rows)
    rep=p.batch(groups,mask,y,seed=10262026)
    rep["nonempty_precision"]={}
    for key in sorted(k[:-5] for k in y if k.endswith("/good") and not k.startswith("delta_")):
        n=y[key+"/nonempty"][:,mask].sum();z=y[key+"/good"][:,mask].sum()
        rep["nonempty_precision"][key]=None if n==0 else st.rounded(100*z/n)
    return rep

def main(tag,ms,ss,aa,pan):
    models,seeds,arms=[q.split(",") for q in (ms,ss,aa)]
    assert all(len(set(q))==len(q) and q for q in (models,seeds,arms))
    executor=t.Catalog();bundle=r.checked(pan)
    selected,meta=t.checked(executor,bundle[0],pan)
    assert pan in ("A","Natural")
    paths=[DOC,Path(offline.__file__),Path(__file__),Path(prior.__file__),Path(previous.__file__),Path(j.__file__),t.path(pan),
           Path(st.__file__),Path(p.__file__)]
    src={**t.sources(),**c.pins(paths)}
    records=meta["items"]
    groups=[x["dialogue"] for _,x,_ in selected]
    assert len(groups)==len(set(groups))==len(records)
    link=np.array([x["linked"] for x in records],bool);change=np.array([x["changed"] for x in records],bool)
    service=np.array([x["service"] for x in records])
    masks=dict(linked=link,changed=change,unchanged=link&~change,total=np.ones(len(link),bool))
    if pan=="Natural":
        for s in t.DOMAINS:
            masks[s]=link&(service==s)
            masks[s+"_changed"]=change&(service==s)
    fits=[];bins={};billing={}
    shared=st.check(1004,"ms24","100401","Judge",src)
    billing["Shared"]=shared["cost"]
    for m in models:
        agent.old.register(m)
        reg=st.check(1004,m,"100401","Judge",src)
        billing[m]=reg["cost"]
        maps=dict(Own=reg["pred"]["Sym"],Shared=shared["pred"]["Sym"])
        assert all(j.quality(x)==t0["diagnostic"]["Sym"] for x,t0 in zip(maps.values(),(reg,shared)))
        tk=br.replay.CachedSize(c.get_tokenizer(m))
        for s in seeds:
            fits.append([m,s]);scores={};common=None
            for a in arms:
                pred,z,_,_=prior.proposals(m,s,a,pan,tk,src,bundle)
                key=z["ids"]
                if common is None:common=key
                assert key==common
                y=scores[a]=measure(executor,selected,pan,z,pred,bundle,maps)
                bins.setdefault(a,[]).append(y)
    report={}
    for a,v in bins.items():
        panel=report[a]={k:summary(v,groups,mask) for k,mask in masks.items() if mask.any()}
        print(a,panel["linked"]["nonempty_precision"],flush=True)
    st.export(st.RESULTS/"1026"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
         arms=arms,panel=pan,coverage=meta["stats"],regcost=billing,report=report))
if __name__=="__main__":main(*sys.argv[1:])
