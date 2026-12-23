"""State rollouts. Distinguish equal conversation and equal action averages."""
import os,sys,itertools,sqlite3
import numpy as np
from pathlib import Path
import cxpanel as p
import cxstats as st
import loop1019 as r
def matrices(x,q):
    out={}
    for v in ("C","X"):
        a,b=[{k:np.asarray(values,float) for k,values in x["scores"][v+str(j)][q].items()} for j in (0,1)]
        for k,z in a.items():
            assert np.all((0<=z)&(z<=1))
            out[v+"0/"+k]=z
            out[v+"1/"+k]=b[k]
            out[v+"/"+k]=(z+b[k])/2
            if k in ("all","first","terminal","action"):out[v+"dual/"+k]=z*b[k]
    for k in a:out["X-C/"+k]=out["X/"+k]-out["C/"+k]
    return out
def stats(t,gr,masks,seed=10192026):
    f=("terminal","content","obsolete","all","any","last","first","original","any_wrong","any_reject",
       "early_wrong","early_reject","fraction_wrong","fraction_rejected","fraction_action","recovered",
       "after_reject","after_wrong","declined","later_actions","action","rejected","wrong","current")
    md={key:z for key,z in t.items() if key.split("/")[1] in f and key.split("/")[0] in ("X","C","X-C")}
    return {label:p.batch(gr,mask,t if label=="all" else md,seed) for label,mask in masks.items() if mask.any()}
def main(tag,mm,ss,aa):
    ms,seeds,arms=[t.split(",") for t in (mm,ss,aa)]
    assert all(len(u)==len(set(u)) and u for u in (ms,seeds,arms))
    xs=r.dataset.checked();gr=[x["dialogue"] for x in xs];lens=np.array([len(x["events"]) for x in xs])
    group=np.repeat(gr,lens);depth=np.concatenate([np.arange(y) for y in lens]);turns=[e for x in xs for e in x["events"]]
    assert len(group)==1564 and len(set(gr))==700
    which=np.array([x["which"] for x in xs])
    masks=dict(all=lens>=1,multiple=lens>1,three=lens>2,after=which>=1,
               updates=np.array([sum(bool(e["changed"] or e["added"] or e["dropped"]) for e in x["events"])>1 for x in xs]),
               changed=np.array([any(e["changed"] for e in x["events"]) for x in xs]),
               Natural=np.array([x["panel"]=="Natural" for x in xs]),A=np.array([x["panel"]=="A" for x in xs]))
    tm=dict(all=depth>=0,first=depth==0,later=depth>0,beyond=depth>=2,
        changed=np.array([bool(e["changed"]) for e in turns]),
        steady=np.array([not (e["changed"] or e["dropped"] or e["added"]) for e in turns]))
    assert masks["multiple"].sum()==495 and masks["updates"].sum()==383 and masks["changed"].sum()==126
    assert tm["changed"].sum()==146 and tm["steady"].sum()==304
    src={**r.dataset.pins(),**{str(x.relative_to(st.ROOT)):st.sha(x) for x in (Path(__file__),r.DOC,Path(r.__file__),Path(p.__file__),Path(st.__file__),r.dataset.MAN)}}
    stock=["Auto_OneCross_Free","Auto_OneMatch_Free","Auto_Cross_Free","Auto_Match_Free","Basic_Repeat","Parent"]
    order=sorted(arms,key=lambda q:stock.index(q) if q in stock else len(stock))
    pairs=list(itertools.combinations(order,2))
    cost={};fits=[];cols={}
    for m,s in itertools.product(ms,seeds):
        fits.append([m,s]);obs={};sig=None
        for a in arms:
            z=st.check(1019,m,s,a,src)
            assert z["keys"]==[x["key"] for x in xs] and (m,s,a)==(z["model"],z["seed"],z["arm"])
            start=z["cost"]["trace"][0]
            if sig is None:sig=start
            assert all(sig[t]==start[t] for t in ("prompts","addresses","prior","n"))
            d1,d2=matrices(z,"levels"),matrices(z,"turns")
            for k in ("C","X"):
                assert np.allclose(d1[k+"/first"],d2[k+"/action"][tm["first"]])
                assert np.allclose(d1[k+"/terminal"],d2[k+"/current"][lens.cumsum()-1])
                assert np.allclose(d2[k+"/action"]+d2[k+"/rejected"]+d2[k+"/wrong"],1)
            obs[a]=(d1,d2)
            cost[m+"_"+s+"_"+a]={k:z[k] for k in ("cost","seconds","peak")}
        for a,b in pairs:
            obs[a+"-"+b]=tuple({k:x-obs[b][i][k] for k,x in panel.items()} for i,panel in enumerate(obs[a]))
        for a,j in obs.items():cols.setdefault(a,[]).append(j)
    output={}
    for a,v in cols.items():
        levels,actions=[p.combine([q[i] for q in v]) for i in range(2)]
        table=output[a]=dict(episodes=stats(levels,gr,masks),turns=stats(actions,group,tm))
        print(a,{k:table["episodes"]["all"]["levels"]["X/"+k]["mean"] for k in ("first","terminal","all","any_wrong","recovered")},flush=True)
    st.export(st.RESULTS/"1019"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
                arms=arms,cost=cost,report=output))
if __name__=="__main__":main(*sys.argv[1:])
