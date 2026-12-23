"""First-wave selection changes a second collector, including which pairs are now available."""
from pathlib import Path
import sys,os,sqlite3
from collections import Counter
import numpy as np
import next1117 as g
from next1117 import c,st,q,ROOT,read,sha,hx
import cxpanel as p
HERE=Path(__file__).resolve()
def measure(panel,selection):
    tab={k:np.asarray(v,int) for k,v in panel["grades"].items()}
    assert all(a.shape==(128,4) and np.isin(a,[0,1]).all() for a in tab.values())
    assert np.all(tab["pixel"]+tab["wrong_nonempty"]+tab["parse_fail"]+tab["blank"]==1)
    assert np.array_equal(tab["exact"],tab["geo"]*tab["display"]) and np.all(tab["exact"]<=tab["pixel"])
    labels=tab["exact"]
    assert labels.tolist()==selection["labels"] and selection["n"]==int(labels.sum())
    assert sum(bool(x) for x in selection["literal"])==selection["n"]
    agree=labels[:,[0,3]].min(1);cross=labels[:,[1,2]].min(1)
    both=agree*cross;can=np.maximum(agree,cross)
    assert np.array_equal(both,labels.min(1))
    stats=dict(total=selection["n"],cells=labels.sum(0).tolist(),canonical=selection["n"]-selection["changed"],
               agreement=float(labels[:,[0,3]].sum()/max(labels.sum(),1)),
               convertible=int(cross.sum()),matched=int(can.sum()),both=int(both.sum()),masks=dict(Counter("".join(map(str,v)) for v in labels)))
    result=dict(covered=labels.max(1),full=both,pair=can,both_X=cross,both_M=agree,agree_only=agree*(1-cross))
    for key in ("exact","pixel","other_pixel","display","wrong_geo","copy","valid","blank"):
        v=tab[key]
        result[key]=v.mean(1)
        result[key+"_M"]=v[:,[0,3]].mean(1);result[key+"_X"]=v[:,[1,2]].mean(1)
    return result,stats

def main(tag,mm):
    models=mm.split(",")
    assert len(models)==len(set(models))
    ids=None;records={};out={};src=c.pins([HERE,g.HERE,g.DOC,g.CHANGE,g.origin.HERE,Path(p.__file__),Path(st.__file__)])
    for m in models:
        tk=None
        g.context(m,g.SEED,"Wave")
        tk=q.r.CachedSize(c.get_tokenizer(m))
        task,ref,adapters,body,pins=g.history(m,tk)
        if ids is None:ids=body["design"]["keys"]
        assert ids==body["design"]["keys"]
        src.update(pins);vals={};arms={};pairs={}
        for a in g.ARMS:
            vals[a],arms[a]=measure(body["panels"][a],body["selection"][a])
        for x,y in (("One","Min"),("Coin","Min"),("Coin","One")):
            name=x+"-"+y
            vals[name]={k:v-vals[y][k] for k,v in vals[x].items()}
            left=body["selection"][x];right=body["selection"][y]
            common=[i for i,(u,v) in enumerate(zip(left["literal"],right["literal"],strict=True)) if u and v]
            assert all(left["canonical"][i]==right["canonical"][i] for i in common)
            a0=np.asarray(left["labels"]);b0=np.asarray(right["labels"]);both=np.minimum(a0,b0)
            pairs[name]=dict(shared=len(common),added=left["n"]-len(common),lost=right["n"]-len(common),
                    literal_equal=sum(left["literal"][j]==right["literal"][j] for j in common),
                    common_pair=int(np.minimum(vals[x]["pair"],vals[y]["pair"]).sum()),
                    same_pair=int(np.maximum(both[:,[0,3]].min(1),both[:,[1,2]].min(1)).sum()))
        for k,v in vals.items():out.setdefault(k,[]).append(v)
        records[m]=dict(arms=arms,pairs=pairs,initial=body["initial"],seconds=body["seconds"])
        print(m,[(a,arms[a]["total"],arms[a]["both"]) for a in g.ARMS],flush=True)
    report={k:p.batch(ids,np.ones(128,bool),p.combine(v),seed=11172026) for k,v in out.items()}
    st.export(c.P/"1117"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,students=models,checks=records,report=report))
if __name__=="__main__":main(*sys.argv[1:])
