"""Learning to retain routing context across dispatch changes."""
import os,sys,itertools,sqlite3
from pathlib import Path
import dispatch1039 as worker
import report1038 as prev
from report1038 import st,stats,agent,extract,exposure,report
def compare(arms):
    pairs=prev.pairs(arms)
    for a in arms:
        for b in ("I","U","Switch"):
            if (a.startswith("KL") or a in ("Cross","Match")) and b in arms:pairs.append((a,b))
    if "Cross" in arms and "Match" in arms:pairs.append(("Cross","Match"))
    return list(dict.fromkeys(pairs))
def main(tag,mm,ss,aa):
    models,seeds,arms=[q.split(",") for q in (mm,ss,aa)]
    assert all(q and len(set(q))==len(q) for q in (models,seeds,arms))
    src=agent.c.pins([Path(prev.__file__),worker.DOC,Path(worker.__file__),Path(worker.prior.__file__),Path(st.__file__),Path(stats.__file__),agent.DOC,Path(__file__),Path(agent.__file__),
                      agent.p.data.OUT/"checked.json"])
    xs=agent.followups(agent.p.benchmark(seeds[0]),False)
    selection={};fits=[];bins={};cost={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);key=m+"_"+s;obs={};same=None;common=None
        for a in arms:
            z=st.check(1038 if a=="B" else 1039,m,s,a,src)
            assert z["eval"]["ids"]==[x["key"] for prev,x in xs]
            if same is None:same=z["details"]["eval"]
            assert same==z["details"]["eval"]
            obs[a]=extract(z)
            if a=="B":selection[key]=exposure(z["practice"])
            if a=="B":cost[key+"_B"]=dict(seconds=z["seconds"],peak=z["peak"])
            else:
                d=z["details"]
                data=[d[k] for k in ("common","ids","steps","n","mass","inp","pad","lr")]
                if common is None:common=data
                assert data==common
                cost[key+"_"+a]=dict(seconds=z["seconds"],peak=z["peak"],loss=z["loss"],
                         train=z["prep_train_s"],**{k:v for k,v in d.items() if k not in ("eval","practice")})
        if "T" in arms:
            for a in arms:
                if a.startswith("KL"):assert cost[key+"_T"]["weights"]==cost[key+"_"+a]["weights"]
        for a,b in compare(arms):
            obs[a+"-"+b]={k:v-obs[b][k] for k,v in obs[a].items()}
        for k,y in obs.items():bins.setdefault(k,[]).append(y)
    result=report(bins,xs,10392026)
    st.export(st.RESULTS/"1039"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
                arms=arms,cost=cost,selection=selection,report=result))
if __name__=="__main__":main(*sys.argv[1:])

