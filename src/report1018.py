"""Paired analysis of exact TicketTalk calls in the original vocabulary, no edited test inputs."""
from pathlib import Path
import os,sys,sqlite3,itertools
import numpy as np
import cxpanel as calc
import cxstats as st
import rehear1018 as r
from rehear1018 import d,o
def compare(arms):
    pairs=[]
    for a in ("Cross","Mix","OneCross","OriginalMix","Remove","OneMatch","Match","Original","All","B"):
        for b in ("B","Cold","Original","All","Remove","Match","OneMatch"):
            if b in ("Remove","Match","OneMatch") and a not in ("Cross","Mix","OneCross","OriginalMix"):continue
            if a==b or a=="B" and b!="Cold":continue
            if a=="All" and b=="Original":continue
            if a in arms and b in arms:pairs.append((a,b))
    for pair in [("Cross","Mix"),("OneCross","Cross"),("OneMatch","Match"),("OriginalMix","Cross")]:
        if set(pair)<=set(arms):pairs.append(pair)
    return list(dict.fromkeys(pairs))
def prepare(docs):
    xs=r.testdocs(docs);assert len(xs)==len({x["dialogue"] for x in xs})==1744
    panel=np.array([k for k in d.TEST for x in docs[k]])
    def test(f):return np.array([bool(f(x)) for x in xs])
    primary=panel=="Overwrite"
    same=test(lambda x:x["prior"]==x["action"])
    hidden=test(lambda x:x["study"]["silent"])
    masks={k:panel==k for k in d.TEST}
    masks.update(Same=primary&same,Different=primary&~same,Novel=primary&test(lambda x:x["new_both"]),GeneralHidden=masks["General"]&hidden)
    for m in sorted({x["action"] for x in docs["Overwrite"]}):
        masks["operation_"+m]=primary&test(lambda x:x["action"]==m)
    for k in sorted({k for x in docs["Overwrite"] for k in x["study"]["overwrite"]}):
        mask=primary&test(lambda x:k in x["study"]["overwrite"])
        if mask.sum()>=20:masks["key_"+k]=mask
    assert masks["Same"].sum()==364 and masks["Novel"].sum()==406
    return xs,masks
def check_fit(m,s,arms,src,readout=1018):
    parent=st.check(1017,m,s,"B",src)
    obs={k:st.check(readout,m,s,k,src) for k in arms}
    sig=None;refs=None;paired=None;meta={}
    for k,v in obs.items():
        assert (v["model"],v["seed"],v["arm"])==(m,s,k)
        info=v["details"];cost=v.get("cost",{})
        meta[k]=dict(cost=cost,**{a:v[a] for a in ("seconds","peak","outputs","inputs","padded","prep_train_s") if a in v})
        if sig is None:sig=info["ids"]
        assert sig==info["ids"]
        if readout!=1018:continue
        assert info["collect"]==parent["collect"]
        common=[info[t] for t in ("questions","routes","ids","coverage","collect")]
        if refs is None:refs=common
        assert refs==common
        n=info["coverage"]["n"]
        assert n+info["coverage"]["unpaired"]==info["collect"]["accepted"] and n%2==0
        units=0 if k in r.REF else info["collect"]["accepted"] if k=="All" else n
        assert cost["mass"]==units and cost["steps"]==(units+3)//4
        if k in r.PAIR:
            vals=[info[t] for t in ("common","targets","activated")]+[v["padded"],cost["inp"],cost["out"]]
            if paired is None:paired=vals
            assert vals==paired and cost["n"]==2*n and cost["nonzero"]==(2*n if k=="Mix" else n)
    return obs,dict(approved={k:v for k,v in parent["collect"].items() if k!="bits"},
                 coverage=refs[3] if refs else None,actions=meta,keys=sig)
def levels(z):
    y={t+"/"+metric:np.array(values,dtype=float) for t,v in z["scores"].items() for metric,values in v.items()}
    assert all(a.shape==(1744,) and np.isin(a,[0.,1.]).all() for a in y.values())
    for t in r.TYPES:
        if t+"/exact" not in y:continue
        g=lambda k:y[t+"/"+k]
        assert np.all(g("exact")<=g("method")) and np.all(g("exact")[:444]<=g("both")[:444])
        assert not np.any(g("stale")*g("edited"))
        assert g("exact").sum()==z["totals"][t]
    if "Free/exact" in y and "Given/exact" in y:
        y["given_minus_free"]=y["Given/exact"]-y["Free/exact"]
        y["both_formats"]=y["Given/exact"]*y["Free/exact"]
    return y
def main(tag,ms,ss,aa):
    models,seeds,arms=[g.split(",") for g in (ms,ss,aa)]
    assert all(len(set(x))==len(x) and x for x in (models,seeds,arms))
    src={**d.pins(),**{str(p.relative_to(st.ROOT)):st.sha(p) for p in
                    (Path(__file__),Path(r.__file__),r.DOC,Path(o.__file__),o.DOC,d.MAN,Path(st.__file__),Path(calc.__file__))}}
    docs=d.checked();xs,masks=prepare(docs)
    groups=[x["dialogue"] for x in xs]
    info={};bins={};fits=[]
    for m,s in itertools.product(models,seeds):
        fits.append([m,s])
        obs,meta=check_fit(m,s,arms,src)
        info[m+"_"+s]=meta;vals={a:levels(z) for a,z in obs.items()}
        for a,b in compare(arms):
            diff={k:v-vals[b][k] for k,v in vals[a].items()}
            for t in r.TYPES:
                curr=vals[a][t+"/exact"];earlier=vals[b][t+"/exact"]
                diff[t+"/won"]=curr*(1-earlier);diff[t+"/lost"]=earlier*(1-curr)
            vals[a+"-"+b]=diff
        for a,v in vals.items():bins.setdefault(a,[]).append(v)
    report={}
    for key,hists in bins.items():
        y=calc.combine(hists)
        core={k:v for k,v in y.items() if k.split("/")[-1] in ("exact","method","both","stale","hidden","edited")}
        report[key]={label:calc.batch(groups,mask,y if label in d.TEST else core,seed=10182026) for label,mask in masks.items() if mask.any()}
        print(key,{q:[round(report[key][q]["levels"][t+"/exact"]["mean"],2) for t in r.TYPES] for q in d.TEST},flush=True)
    st.export(st.RESULTS/"1018"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,
       fits=fits,arms=arms,metadata=info,report=report))
if __name__=="__main__":main(*sys.argv[1:])
