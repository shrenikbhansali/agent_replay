"""First-attempt, delivered and later transfer on fixed and online feedback after a sudden change."""
import sys,os,sqlite3,itertools
from pathlib import Path
import numpy as np
import recover1061 as w
from recover1061 import live,lit,audit,c,hx
import report1030 as prior
from report1030 import st,p,data
def scores(m,s,a,doc,shared,units):
    mode,parent,gate,credit=w.split(a)
    assert (m,s,a)==(doc["model"],doc["seed"],doc["arm"])
    assert doc["meta"]["units"]==units and shared.setdefault("meta",doc["meta"])==doc["meta"]
    later=prior.features(doc,a);now={};bills=[]
    for j,(event,indices) in enumerate(zip(doc["trace"],units,strict=True)):
        u=event["scores"];bill=event["train"]
        n=sum(u["exact"])
        assert n==event["accepted"]==bill["mass"] and bill["n"]==2*n and bill["steps"]==(n+3)//4
        if credit!="Half":assert bill["nonzero"]==n
        assert event["exchanged"]==sum(u["alterable"])*{"Actual":0,"Original":1,"Half":.5}[credit]
        if j==0:
            for key in ("ordered","physical","first","second","scores","accepted"):
                assert shared.setdefault((gate,j,key),event[key])==event[key]
            assert shared.setdefault(("first",w.firstview(gate)),event["first"])==event["first"]
        for k,t in u.items():
            v=np.asarray(t,float);assert v.shape==(len(indices),)
            if k in ("cost","inputs","outputs"):
                assert v.min()>0
                v/=100 # undo percentage transform in p.batch for token counts
            elif k=="attempts":assert np.array_equal(v,np.array(u["retry"])+1)
            else:assert np.isin(v,[0,1]).all()
            now.setdefault(k,np.zeros(305))[indices]=v
        bills.append({k:t for k,t in event.items() if k!="scores"})
    assert np.allclose(now["inputs"]+now["outputs"],now["cost"])
    assert np.array_equal(now["exact"],now["first_exact"]+now["rescued"])
    assert np.array_equal(now["valid"],now["legal_wrong"]+now["exact"])
    assert np.array_equal(now["first_valid"],now["first_legal_wrong"]+now["first_exact"])
    if gate=="Retry":
        assert np.array_equal(now["retry"],1-now["first_valid"])
        assert np.array_equal(now["rescued"],now["alterable"])
    else:assert not np.any(now["retry"]) and not np.any(now["rescued"])
    return later,now,bills
def pairs(arms):
    comp=[]
    for a,b in itertools.permutations(arms,2):
        am,ac=a.split("_");bm,bc=b.split("_")
        if am==bm and (ac,bc) in (("Original","Actual"),("Half","Actual"),("Original","Half")):comp.append((a,b))
        elif am!=bm and (bm=="Direct" or (ac==bc and (am,bm) in (("Retry","Filter"),("Retry","Convert"),("Convert","Filter")))):
            comp.append((a,b))
    return comp
def main(tag,mode,parent,mm,ss,aa):
    models,seeds,arms=[q.split(",") for q in (mm,ss,aa)]
    assert all(t and len(t)==len(set(t)) for t in (arms,models,seeds))
    src=c.pins([Path(__file__),Path(w.__file__),w.DOC,Path(audit.__file__),audit.DOC,Path(live.__file__),
                live.DOC,Path(lit.__file__),lit.DOC,Path(prior.__file__),Path(st.__file__),Path(p.__file__),data.OUT/"checked.json"])
    fits=[];bills={};bins={};vals={};same={}
    for m,s in itertools.product(models,seeds):
        b=live.p.benchmark(s);wave=live.partition(b)[4]
        units=w.groups(wave) if mode=="Stream" else [list(range(305))]
        assert same.setdefault("units",units)==units
        for t,xs in (("next",wave),("eval",b["dev_eval"])):
            assert same.setdefault(t,[x["key"] for x in xs])==[x["key"] for x in xs]
        fits.append([m,s]);cache={};later={};now={};bill=bills[m+"_"+s]={}
        for a in arms:
            key=mode+"_"+parent+"_"+a
            z=st.check(1061,m,s,key,src)
            future,current,cost=scores(m,s,key,z,cache,units)
            later[a]=future;now[a]=current;bill[a]=cost
            if mode=="Fixed":
                hist=st.check(1053,m,s,"Break_"+parent,src)["trace"][-1]["scores"]
                gate=a.split("_")[0];view=w.firstview(gate);obs=hist[view]
                assert np.array_equal(current["first_exact"],obs["exact"])
                assert np.array_equal(current["first_valid"],obs["valid"])
                if gate=="Retry":assert np.array_equal(current["rescued"],current["retry"]*hist["F"]["exact"])
        for k,t in ((now,bins),(later,vals)):
            for a,h in pairs(arms):
                k[a+"-"+h]={q:v-k[h][q] for q,v in k[a].items()}
            for a,d in k.items():t.setdefault(a,[]).append(d)
    ids=[x["dialogue"] for x in wave];clusters=[x["dialogue"] for x in b["dev_eval"]]
    assert len(set(ids))==130 and len(set(clusters))==320 and not set(ids)&set(clusters)
    short=("X","XCD","C","D","alignedX","X_retry")
    online={};report={}
    masks={"all":np.ones(305,bool)}
    if len(units)>1:masks.update(later=~np.isin(np.arange(305),units[0]),**{"wave"+str(j+1):np.isin(np.arange(305),v) for j,v in enumerate(units)})
    for a,rows in bins.items():
        d=p.combine(rows)
        online[a]={name:p.batch(ids,mask,d,seed=10612026) for name,mask in masks.items()}
        x=p.combine(vals[a])
        report[a]={name:p.batch(clusters,mask,x if name=="all" else {v:x[v] for v in short},seed=10612026)
                  for name,mask in p.masks(b["dev_eval"]).items() if name in ("all","novel")}
        mainpart=online[a]["later" if len(units)>1 else "all"]["levels"]
        print(a,[round(mainpart[t]["mean"],3) for t in ("first_exact","exact","retry","legal_wrong","cost")],
               "X",report[a]["all"]["levels"]["X"]["mean"],flush=True)
    st.export(st.RESULTS/"1061"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,
              mode=mode,parent=parent,arms=arms,fits=fits,bills=bills,report=report,online=online))
if __name__=="__main__":main(*sys.argv[1:])

