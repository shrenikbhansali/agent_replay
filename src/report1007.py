"""Offline execution of the exact model actions evaluated in 981-style migration tasks."""
import sys,os,sqlite3,itertools
from pathlib import Path
from collections import Counter
import numpy as np
import query1007 as t
import report1004 as prior
from report1004 import previous,agent,c,l,br,r,p,st,j
ORDER=("rejected","wrong_service","empty","wrong_set","same")
def serve(spec,pred,k,executor,legal):
    if not legal(pred,k):return None
    m,args=pred
    service=spec[k][m]
    roles=r.fields(service,k)
    rev={v:u for u,v in roles.items()}
    assert set(args)<=set(rev)
    req={rev[key]:v for key,v in args.items()}
    if service not in t.DOMAINS:return service,0,{}
    reserve={q:v for q,v in req.items() if q in t.BOOK[service]}
    return service,executor.query(service,req),reserve
def grade(executed,x,w,sets):
    if executed is None:return (0,0)
    service,result,extra=executed
    if service!=x["service"]:return (1,0)
    if not result:return (2,0)
    if result not in sets[w]:return (3,0)
    target=r.world(x,w)[1]
    reservation={k:v for k,v in target.items() if k in t.BOOK[service]}
    booking=set(extra)==set(reservation) and all(extra[k] in v for k,v in reservation.items())
    return (4,int(booking))

def measure(executor,selected,pan,z,props,groups):
    menus=j.public()
    gold={s.capitalize():dict(r.fields(s,1)) for s in r.ALT}
    legal,convert=prior.compiler(menus,{"Gold":gold})
    names=[{row[0]:k.lower() for k,row in j.parse(v).items()} for v in menus]
    count=1 if pan=="Natural" else 4
    methods=("X","C","F","repair")
    data=np.zeros((len(selected),2,count,len(methods),3),np.int16)
    original=np.array(z["matrix"])
    for ir,(idx,x,sets) in enumerate(selected):
        assert z["items"][idx]==x["key"]
        for k in (0,1):
            refs=groups[idx][k]
            for pos in range(count):
                w=pos//2
                direct={q:props[refs[q][pos]] for q in ("X","F","C")}
                direct["repair"]=convert(direct["X"],k,"Gold")
                for m,key in enumerate(methods):
                    predicted=direct[key]
                    call=serve(names,predicted,k,executor,legal)
                    status,book=grade(call,x,w,sets)
                    correct=r.grade(x,k,w,predicted,pan=="Natural")["exact"]
                    base="X" if key=="repair" else key
                    metric="reconciled" if key=="repair" else "exact"
                    assert correct==original[idx,k,z["views"].index(base),pos,z["metrics"].index(metric)]
                    data[ir,k,pos,m]=(status,book,correct)
    results={}
    for m,name in enumerate(methods):
        a,b,exact=(data[:,:,:,m,i] for i in (0,1,2))
        assert (b<=(a==4)).all()
        for ix,key in enumerate(ORDER):
            results[name+"/"+key+"_mean"]=(a==ix).mean((1,2))
        assert np.allclose(sum(results[name+"/"+q+"_mean"] for q in ORDER),1.)
        for q,series in (("same",a==4),("booking",b),("state",exact)):
            joint=series.min(2)
            prefix=name+"/"+q
            results[prefix]=joint.mean(1)
            results[prefix+"0"]=joint[:,0].astype(float)
            results[prefix+"1"]=joint[:,1].astype(float)
            results[prefix+"_all"]=joint.min(1).astype(float)
            results[prefix+"_rate"]=series.mean((1,2))
            results[prefix+"_first"]=series[:,:,0].mean(1)
        results[name+"/misleading"]=(a==3).any(2).mean(1)
        results[name+"/equiv_only"]=((a==4)&(exact==0)).mean((1,2))
        results[name+"/exact_only"]=((a!=4)&(exact==1)).mean((1,2))
    if pan!="Natural":
        for key in ("same","booking","state"):assert results["F/"+key].sum()==0
    return results

def main(tag,ms,ss,aa,pan):
    models,seeds,arms=[q.split(",") for q in (ms,ss,aa)]
    assert all(len(set(q))==len(q) and q for q in (models,seeds,arms))
    executor=t.Catalog();bundle=r.checked(pan)
    selected,meta=t.checked(executor,bundle[0],pan)
    paths=[Path(__file__),Path(prior.__file__),Path(previous.__file__),Path(j.__file__),t.path(pan),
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
    fits=[];bins={}
    for m in models:
        agent.old.register(m)
        tk=br.replay.CachedSize(c.get_tokenizer(m))
        for s in seeds:
            fits.append([m,s]);scores={};common=None
            for a in arms:
                pred,z,_,_=prior.proposals(m,s,a,pan,tk,src,bundle)
                key=z["ids"]
                if common is None:common=key
                assert key==common
                y=scores[a]=measure(executor,selected,pan,z,pred,bundle[2])
                for k in list(y):
                    if any(k.endswith("/"+v) for v in ("same","booking")):
                        y[k+"_lower"]=y[k]*link
                bins.setdefault(a,[]).append(y)
            for a,b in previous.compare(arms):
                delta={k:v-scores[b][k] for k,v in scores[a].items()}
                bins.setdefault(a+"-"+b,[]).append(delta)
    focus=("X/same","X/same0","X/same1","X/booking","X/state","C/same","C/booking","repair/same","F/same",
           "X/wrong_set_mean","X/wrong_service_mean","X/empty_mean","X/rejected_mean","X/same_mean","X/same_lower","X/booking_lower")
    report={}
    for label,rows in bins.items():
        y=p.combine(rows);compact={k:y[k] for k in focus}
        data=report[label]={k:p.batch(groups,mask,y if k in ("linked","changed") else compact,seed=10072026)
                            for k,mask in masks.items() if mask.any()}
        print(label,{k:round(data["linked"]["levels"][k]["mean"],2) for k in focus},
             "changed",data["changed"]["levels"]["X/same"]["mean"],flush=True)
    st.export(st.RESULTS/"1007"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,
         panel=pan,coverage=meta["stats"],report=report))
if __name__=="__main__":main(*sys.argv[1:])
