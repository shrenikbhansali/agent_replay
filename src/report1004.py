"""Replay deployment policies using pre-existing sealed calls. Score only after conversion."""
import itertools,os,sys,sqlite3
from pathlib import Path
import numpy as np
import report1002 as previous
import map1004 as j
from report1002 import st,p,r
from map1004 import agent,c,l,br,hx,sha,read
NONE=("",None)

def origin(a,panel):
    d=1002 if previous.single(a) else (998 if "_" in a else 992)
    return d+int(panel!="A"),("" if panel=="A" else panel+"_")+previous.raw(a)
def proposals(m,s,a,panel,tk,sources,bundle):
    study,key=origin(a,panel)
    observed=st.check(study,m,s,key,sources)
    cert=read(c.dest(study,m,s,key)/"checked.json")
    folder=c.folder(study,m,s,key,cert["gpu"]);path=folder/"sealed.json"
    assert sha(path)==cert["sealed"]
    seal=read(path)
    assert seal["job"]==cert["gpu"]
    files=c.pins([folder/"generations.json"])
    assert all(seal["hashes"][f]==v for f,v in files.items())
    sources.update({**files,**c.pins([path])})
    inputs=l.inputs(tk,bundle[1])
    assert hx(inputs)==observed["ids"]
    seqs=read(folder/"generations.json")
    assert len(seqs)==len(inputs)
    return [r.parse(l.answer(tk,x,cap=agent.CAP)) for x in seqs],observed,np.array(list(map(len,inputs))),np.array(list(map(len,seqs)))

def compiler(menus,maps):
    spec=[j.parse(t) for t in menus]
    # The predicted service comes from the generated call only.
    service={method:s for reg in spec for s,(method,_,_) in reg.items()}
    assert len(service)==2*len(spec[0])
    def legal(call,k):
        method,args=call
        if args is None or method not in service:return False
        target,keys,_=spec[k][service[method]]
        return bool(target==method and set(args)<=set(keys) and all(isinstance(v,str) for v in args.values()))
    rules={}
    for label,book in maps.items():
        assert sorted(book)==sorted(spec[0])
        for s,t in book.items():
            old=spec[0][s][1];new=spec[1][s][1]
            assert sorted(t)==old and sorted(t.values())==new and not set(old)&set(new)
            rules[label,s,1]=dict(t)
            rules[label,s,0]={v:k for k,v in t.items()}
    def convert(call,k,label):
        method,args=call
        if args is None or method not in service:return NONE
        s=service[method]
        name,opts,_=spec[k][s]
        transform=rules[label,s,k];translated={}
        for field,value in args.items():
            if not isinstance(value,str):return NONE
            if field in opts:q=field
            elif field in transform:q=transform[field]
            else:return NONE
            if q in translated:return NONE
            translated[q]=value
        assert legal((name,translated),k)
        return name,translated
    return legal,convert

def deployment(bundle,proposed,result,maps,ins,outs):
    xs,prompts,groups=bundle
    menus=j.public()
    legal,convert=compiler(menus,maps)
    nat=result["panel"]=="Natural"
    assert result["items"]==[x["key"] for x in xs]
    matrix=np.array(result["matrix"],int)
    def stored(metric,view):return matrix[:,:,result["views"].index(view),:,result["metrics"].index(metric)]
    direct=stored("exact","X");clean=stored("exact","C")
    scored={"X":direct.copy(),"C":clean.copy(),"Calls":np.zeros_like(direct)}
    for key in maps:
        for method in ("repair","route","retry"):
            scored[key+"/"+method]=np.zeros_like(direct)
    tally={t:np.zeros(2,int) for t in ("direct","route","extra")}
    for i,(x,row) in enumerate(zip(xs,groups,strict=True)):
        for k in (0,1):
            for pos,(ii,jj) in enumerate(zip(row[k]["X"],row[1-k]["C"],strict=True)):
                # C in the previous vocabulary changes only the active menu.
                assert prompts[ii].count(menus[k])==1
                assert prompts[ii].replace(menus[k],menus[1-k])==prompts[jj]
                old,raw=proposed[jj],proposed[ii]
                invalid=not legal(raw,k)
                scored["Calls"][i,k,pos]=int(invalid)
                tally["direct"]+=np.array([ins[ii],outs[ii]])
                tally["route"]+=np.array([ins[jj],outs[jj]])
                if invalid:tally["extra"]+=np.array([ins[jj],outs[jj]])
                eligible=legal(old,1-k)
                generated={}
                for key in maps:
                    repaired=convert(raw,k,key)
                    routed=convert(old,k,key) if eligible else NONE
                    generated[key+"/repair"]=repaired
                    generated[key+"/route"]=routed
                    generated[key+"/retry"]=routed if invalid else raw
                # Only now do we use the labeled targets.
                w=pos//2
                def evaluate(y):return r.grade(x,k,w,y,nat)["exact"]
                assert evaluate(raw)==direct[i,k,pos] and r.grade(x,1-k,w,old,nat)["exact"]==clean[i,1-k,pos]
                cache={}
                for name,call in generated.items():
                    canon=repr(call)
                    if canon not in cache:cache[canon]=evaluate(call)
                    scored[name][i,k,pos]=cache[canon]
    assert (scored["Gold/route"]==clean[:,::-1]).all()
    assert (scored["Gold/repair"]==stored("reconciled","X")).all()
    out={}
    for name,mat in scored.items():
        pooled=mat.min(2) if name!="Calls" else mat.mean(2)
        out[name]=pooled.mean(1);out[name+"0"]=pooled[:,0];out[name+"1"]=pooled[:,1]
        if name!="Calls":
            out[name+"_joint"]=pooled.min(1)
            out[name+"_mean"]=mat.mean((1,2))
            out[name+"-X"]=out[name]-out["X"]
        else:out["Calls_any"]=mat.max(2).mean(1)
    assert np.allclose(out["Gold/route"],out["C"])
    return out,dict(n=int(direct.size),**{k:v.tolist() for k,v in tally.items()})

def main(tag,ms,ss,aa,panel="A"):
    models,seeds,arms=[w.split(",") for w in (ms,ss,aa)]
    assert all(len(set(q))==len(q) and q for q in (models,seeds,arms))
    bundle=r.checked(panel);xs=bundle[0]
    groups=[x["dialogue"] for x in xs]
    assert len(set(groups))==len(groups)
    sources={**r.inputs(),**c.pins([Path(__file__),Path(j.__file__),Path(previous.__file__),j.DOC,r.MANIFEST,Path(st.__file__),Path(p.__file__)])}
    bins={};fits=[];cost={};mapping={};bill={}
    for m in models:
        agent.old.register(m)
        tk=br.replay.CachedSize(c.get_tokenizer(m))
        result=st.check(1004,m,"100401","Judge",sources)
        maps=result["pred"]
        assert {k:j.quality(y) for k,y in maps.items()}==result["diagnostic"]
        mapping[m]=result["diagnostic"]
        bill[m]=result["cost"]
        maps=dict(**maps,Gold={s.capitalize():dict(r.fields(s,1)) for s in r.ALT})
        for s in seeds:
            fits.append([m,s]);obs={};samples={};key=m+"_"+s;cost[key]={}
            for a in arms:
                y,z,ins,outs=proposals(m,s,a,panel,tk,sources,bundle)
                samples[a],cost[key][a]=deployment(bundle,y,z,maps,ins,outs)
                obs[a]=z
                bins.setdefault(a,[]).append(samples[a])
            for a,b in previous.compare(arms):
                x=samples[a];y=samples[b]
                delta={k:x[k]-y[k] for k in x}
                for k in ("C","X","Sym/route","Sym/repair","Sym/retry","Lex/route","Gold/route"):
                    delta["X_vs_"+k]=x["X"]-y[k]
                bins.setdefault(a+"-"+b,[]).append(delta)
    report={}
    for label,vals in bins.items():
        stats=report[label]=p.batch(groups,np.ones(len(groups),bool),p.combine(vals),seed=10042026)
        print(label,{k:round(stats["levels"][k]["mean"],2) for k in ("X","C","Sym/route","Sym/repair","Sym/retry","Lex/route","Gold/route","Calls")},flush=True)
    st.export(st.RESULTS/"1004"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=sources,fits=fits,arms=arms,
             panel=panel,report=report,cost=cost,map_cost=bill,mapping=mapping))
if __name__=="__main__":main(*sys.argv[1:])
