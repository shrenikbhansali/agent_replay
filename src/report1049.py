"""Dialogue-paired changes before feedback and after real single-trial practice."""
import sys,os,itertools,sqlite3
from pathlib import Path
import numpy as np
import stream1049b as live
import report1030 as prior
from report1030 import st,p,data
from stream1049b import c,hx,registry,lit
def pairs(rules):
    return [(a,b) for a,b in (("Block","Replay"),("Slot","Replay"),("Lookup","Replay"),("Drop","Replay"),
               ("Block","Drop"),("Slot","Drop"),("Lookup","Drop"),("Slot","Block"),("Lookup","Block"))+
               tuple((q,"Frozen") for q in live.RULES[:-1]) if a in rules and b in rules]
def collect(m,s,z,rule,waves,positions,stream,cache):
    arm=stream+"_"+rule
    assert (z["model"],z["seed"],z["arm"])==(m,s,arm)
    meta=z["meta"]
    assert meta["stream"]==stream and meta["rule"]==rule and meta["layout"]==hx(positions)
    assert meta["questions"]==hx([[x["key"] for x in w] for w in waves])
    for k in ("inputs","layout","eval_hash","version","questions","book"):assert cache.setdefault(k,meta[k])==meta[k]
    online={};bills=[];n=0
    for t,(event,offered,group) in enumerate(zip(z["trace"],positions,waves,strict=True)):
        info=event["results"];d=event["details"];y=info["approved"]
        assert len(y)==len(group) and d["collect"]==registry.census(offered,y,s)
        assert cache.setdefault(("qas",t),info["offers"])==info["offers"]
        if t==0:
            assert cache.setdefault("initial",info)==info
            for k in ("targets","original","examples","order","replay","block"):assert cache.setdefault(k,d[k])==d[k]
        for k in ("approved","parsed","method","other_method","repaired"):
            assert len(info[k])==len(group) and set(info[k])<={0,1}
            online.setdefault(k,[]).extend(info[k])
        if rule=="Frozen":assert d["cost"] is None and event["padded"]==0
        else:
            b=d["cost"]
            assert sum(y)==b["n"]==b["mass"]==b["nonzero"] and b["steps"]==(sum(y)+3)//4
            assert b["out"]==d["emitted_tokens"]
            if rule in ("Block","Replay"):
                assert d["step_hash"]==d[rule.lower()]
                if t==0:assert cache.setdefault("cost",b)==b
        attempt=np.asarray(d["collect"]["attempts"]);yes=np.asarray(d["collect"]["accepted"])
        assert np.all(yes<=attempt)
        bills.append(dict(n=len(y),positive=sum(y),moved=d["moved"],slots=d["slots"],eligible=d["collect"]["Block"]["items"],
                       actions=d["collect"]["attempts"],approved=d["collect"]["accepted"],accepted_dialogues=d["collect"]["coverage"],
                       mismatched=d["mismatched"],exposed=d["offered"],cost=d["cost"],padded=event["padded"],
                       input_tokens=info["tokens_in"],output_tokens=info["tokens_out"],seconds=event["seconds"],probe_s=event["probe_s"]))
        n+=len(y)
    assert n==1038
    val=prior.features(z,"One_Block")
    traj=np.asarray(z["trajectory"],float)
    assert traj.shape==(5,730) and np.array_equal(traj[-1],val["X"])
    assert np.isin(traj,[0,1]).all()
    for j,t in enumerate(traj):val["round"+str(j+1)]=t
    val["meanX"]=traj.mean(0);val["change"]=traj[-1]-traj[0]
    live0={k:np.array(v,float) for k,v in online.items()}
    assert np.all(live0["approved"]<=live0["method"]) and np.all(live0["approved"]<=live0["repaired"])
    return val,live0,dict(waves=bills,interactions=n,approvals=int(sum(online["approved"])),
                eval_in=z["inputs"],eval_out=z["outputs"],peak=z["peak"],seconds=z["seconds"])
def streams(m,s,stream,rules,src):
    b=live.p.benchmark(s);waves=live.partition(b)
    pos=[live.layout(b,q,s,stream,t) for t,q in enumerate(waves)]
    cache={};values={};online={};bills={}
    for rule in rules:
        z=st.check(1049,m,s,stream+"_"+rule,src)
        ev,on,bill=collect(m,s,z,rule,waves,pos,stream,cache)
        values[rule]=ev;online[rule]=on;bills[rule]=bill
    for a,b0 in pairs(rules):
        key=a+"-"+b0
        values[key]={k:v-values[b0][k] for k,v in values[a].items()}
        values[key]["X_vs_retry"]=values[a]["X"]-values[b0]["X_retry"]
        values[key]["X_vs_filter"]=values[a]["X"]-values[b0]["F"]
        online[key]={k:v-online[b0][k] for k,v in online[a].items()}
        online[key]["wins"]=online[a]["approved"]*(1-online[b0]["approved"])
        online[key]["losses"]=online[b0]["approved"]*(1-online[a]["approved"])
    mismatch=np.array([x["menu"]!=x["lang"] for batch in pos for x in batch])
    if stream=="Break":assert mismatch.sum()==305 and mismatch[-305:].all()
    return values,online,bills,mismatch
def conditional(ids,valid,values,seed,reps=10000):
    # Exposure may differ across historical seeds. Resample dialogues together, then
    # divide in each fit before averaging them. The set of dialogues with nonzero
    # support in any history is fixed before sampling.
    sel=valid.any(0)
    groups,codes=np.unique(np.asarray(ids)[sel],return_inverse=True)
    assert valid.ndim==2 and valid.shape[1]==len(ids) and valid.sum(1).min()>0
    g=(codes[:,None]==np.arange(len(groups))).astype(float)
    counts=valid[:,sel]@g
    rng=np.random.default_rng(seed)
    weights=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=reps).T.astype(float)
    denom=counts@weights
    assert np.all(denom>0)
    levels={}
    for a,rows in values.items():
        y=p.combine(rows)
        mat=np.array([t for t in y.values()])
        assert mat.shape[1:]==valid.shape and np.isfinite(mat).all()
        sums=(100*(mat*valid)[:,:,sel])@g
        dist=((sums@weights)/denom).mean(1)
        point=sums.sum(2)/counts.sum(1)
        quant=np.quantile(dist,[.025,.975],axis=1)
        block={k:dict(mean=st.rounded(point[i].mean()),lo=st.rounded(quant[0,i]),hi=st.rounded(quant[1,i]),
                     by_fit=st.rounded(point[i])) for i,k in enumerate(y)}
        levels[a]=dict(info=dict(eligible=counts.sum(1).astype(int).tolist(),groups=len(groups),rng=seed,reps=reps),levels=block)
    return levels
def main(tag,stream,mm,ss,aa):
    models,seeds,rules=[v.split(",") for v in (mm,ss,aa)]
    assert stream in live.STREAMS and set(rules)<=set(live.RULES)
    assert all(len(q)==len(set(q)) and q for q in (models,seeds,rules))
    src=c.pins([Path(__file__),Path(live.__file__),live.DOC,Path(lit.__file__),lit.DOC,Path(prior.__file__),
                         Path(st.__file__),Path(p.__file__),Path(registry.__file__),data.OUT/"checked.json"])
    initial=live.p.benchmark(seeds[0]);waves=live.partition(initial)
    xs=initial["dev_eval"];clusters=[x["dialogue"] for x in xs]
    turns=[x for seq in waves for x in seq];ids=[x["dialogue"] for x in turns]
    period=np.array([j+1 for j,seq in enumerate(waves) for x in seq],int)
    assert len(set(ids))==450 and len(set(clusters))==320
    for s in seeds:
        b=live.p.benchmark(s)
        assert [x["key"] for x in b["dev_eval"]]==[x["key"] for x in xs]
        assert [[x["key"] for x in seq] for seq in live.partition(b)]==[[x["key"] for x in seq] for seq in waves]
    fits=[];bills={};values={};bins={};flags=[]
    for m,s in itertools.product(models,seeds):
        fits.append([m,s])
        ev,on,bill,flag=streams(m,s,stream,rules,src)
        bills[m+"_"+s]=bill;flags.append(flag)
        for k,t in ev.items():values.setdefault(k,[]).append(t)
        for k,t in on.items():bins.setdefault(k,[]).append(t)
    report={}
    for a,rows in values.items():
        y=p.combine(rows)
        core={k:v for k,v in y.items() if k in ("X","C","F","D","E","alignedX","XCD","X_retry","X_vs_retry")}
        report[a]={k:p.batch(clusters,mask,y if k=="all" else core,seed=10492026)
                             for k,mask in p.masks(xs).items() if k in ("all","novel")}
    err=np.array(flags)
    masks={**{"wave"+str(i):period==i for i in range(1,6)},"later":period>1,"all":period>0}
    select={q:np.broadcast_to(mask,err.shape) for q,mask in masks.items()}
    for k,cond in (("conflict",err),("aligned",~err)):
        which=cond&(period>1)
        if which.sum(1).min()>0:select[k]=which
    online={k:conditional(ids,mask,bins,10492026+j) for j,(k,mask) in enumerate(select.items())}
    for a in report:
        print(a,"prequential",[round(online[t][a]["levels"]["approved"]["mean"],2) for t in masks],
                 "X",[round(report[a]["all"]["levels"]["round"+str(i)]["mean"],2) for i in range(1,6)],flush=True)
    st.export(st.RESULTS/"1049"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,stream=stream,
                 rules=rules,bills=bills,report=report,online=online))
if __name__=="__main__":main(*sys.argv[1:])

