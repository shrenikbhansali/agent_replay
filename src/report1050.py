"""Decisions on other operations when changing the pairing of credit for a single target."""
import sys,os,sqlite3,itertools
from pathlib import Path
import numpy as np
import oneop1050 as op
import report1045 as r
from report1045 import levels,st,stat,prepare,d,task
def check(m,s,arms,src):
    prev=st.check(1017,m,s,"B",src)
    sample={};common={};bills={}
    for a in arms:
        z=st.check(1050,m,s,a,src)
        assert (m,s,a)==(z["model"],z["seed"],z["arm"]) and a in op.ARMS
        null=a.startswith("Null")
        meta=z["details"]
        assert meta["collect"]==prev["collect"]
        bill=z["cost"];n=meta["coverage"]["n"]
        assert n>meta["affected"]>0 and bill["steps"]==(n+3)//4
        assert bill["n"]==bill["nonzero"]==2*n and bill["mass"]==n and bill["out"]==2*meta["all_tokens"]
        for k in ("coverage","targets","method_lengths","method_tokens","all_tokens","affected","ids","questions","routes"):
            assert common.setdefault(k,meta[k])==meta[k]
        for k in ("intervention","prompts","physical","rows","exposure"):
            assert common.setdefault((null,k),meta[k])==meta[k]
        for k,v in (("bill",bill),("pad",z["padded"]),("input_tokens",z["inputs"])):
            assert common.setdefault((null,k),v)==v
        if a!="Even":
            for k in ("histogram","positive"):assert common.setdefault(k,meta[k])==meta[k]
        sample[a]=z
        bills[a]=dict(cost=bill,affected=meta["affected"],seconds=z["seconds"],padded=z["padded"],peak=z["peak"],
                      train=z["prep_train_s"],partition=meta["partition"],coverage=meta["coverage"])
    # Compare with physical mass, order and extracted answers of the original pair.
    parent=op.c.dest(1045,m,s,"Route")/"checked.json"
    if parent.exists():
        z=st.check(1045,m,s,"Route",src)
        for k in ("coverage","targets","method_lengths","method_tokens","all_tokens","ids","questions","routes"):
            assert z["details"][k]==common[k]
    return sample,bills
def choices(xs,labels):
    out={};methods=sorted(d.t.ontology())
    excluded={methods.index(t) for t in (op.BOOK,op.CHECK)}
    prior=np.array([methods.index(x["prior"]) for x in xs])
    truth=np.array([methods.index(x["action"]) for x in xs])
    for a,z in labels.items():
        g=levels(z)
        assert z["operations"]==methods
        pred=np.array(z["choices"]);assert pred.shape==(1744,) and np.isin(pred,np.arange(-1,len(methods))).all()
        parsed=g["Free/parsed"]
        assert np.all(g["Free/old_method"]==(pred==prior))
        assert np.all(g["Free/method"]==((pred==truth)*parsed))
        same=(pred==prior).astype(float)
        changed=np.isin(pred,sorted(excluded)).astype(float)
        keep=((pred>=0)&~changed.astype(bool)).astype(float)
        unrecognized=(pred<0).astype(float)
        assert np.all(changed+keep+unrecognized==1)
        out[a]=dict(repeat=same,exact=g["Free/exact"],method=g["Free/method"],parsed=parsed,
             parsed_repeat=same*parsed,intervened=changed,retained=keep,other=(keep*(1-same)),
             unrecognized=unrecognized,given=g["Given/exact"],given_silent=g["Given/hidden"])
    return out
def groups(xs,base):
    drop=(op.BOOK,op.CHECK)
    transfer=np.array([x["prior"] not in drop and x["action"] not in drop for x in xs])
    repeat=np.array([x["action"]==x["prior"] for x in xs])
    assert transfer.sum()==1127 and (transfer&repeat).sum()==678
    out=dict(Transfer=transfer,TransferSame=transfer&repeat,TransferChange=transfer&~repeat,Inside=~transfer,
             All=np.ones(len(xs),bool))
    for k in ("Same","Different","Overwrite","Stable","Weak","General"):
        out[k]=base[k]
        if k not in ("Same","Different"):out["Transfer"+k]=transfer&base[k]
    for name in sorted(d.t.ontology()):
        chosen=np.array([x["prior"]==name for x in xs])
        if (chosen&transfer).any():out["Other_"+name]=chosen&transfer
        out["Prior_"+name]=chosen
    return {k:v for k,v in out.items() if v.any()}
def compare(arms):
    main=[("Repeat","Change"),("Repeat","Even"),("Change","Even"),("Repeat","Random"),
          ("Change","Random"),("Random","Even"),("NullRepeat","NullChange")]
    return [(a,b) for a,b in main if a in arms and b in arms]
def main(tag,ms,ss,aa):
    models,seeds,arms=[z.split(",") for z in (ms,ss,aa)]
    assert all(len(z)==len(set(z)) and z for z in (models,seeds,arms))
    src={**d.pins(),**op.c.pins([Path(__file__),Path(op.__file__),op.DOC,Path(task.__file__),task.DOC,
            Path(r.__file__),Path(r.old.reference.__file__),Path(st.__file__),Path(stat.__file__),d.MAN])}
    xs,base=prepare(d.checked())
    ids=[x["dialogue"] for x in xs]
    assert len(ids)==len(set(ids))==1744
    masks=groups(xs,base)
    bins={};fits=[];bills={};conditioned={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);key=m+"_"+s
        labels,bill=check(m,s,arms,src);bills[key]=bill
        y=choices(xs,labels)
        subset=masks["Transfer"]
        conditional=conditioned[key]={}
        for a,z in y.items():
            selected=subset&(z["retained"]>0)
            conditional[a]=dict(total=int(selected.sum()),repeat=st.rounded(z["repeat"][selected].mean()*100)
                       if selected.any() else None)
        for a,b in compare(arms):
            y[a+"-"+b]={k:v-y[b][k] for k,v in y[a].items()}
            selected=subset&(y[a]["retained"]>0)&(y[b]["retained"]>0)
            both=conditional[a+"-"+b]=dict(total=int(selected.sum()))
            if selected.any():
                both["repeat_change"]=st.rounded(100*y[a+"-"+b]["repeat"][selected].mean())
        for k,z in y.items():bins.setdefault(k,[]).append(z)
    # Every turn is a different dialogue. Pair all models and conditions on each sampled turn.
    rng=np.random.default_rng(10502026);reps=10000
    report={a:{} for a in bins}
    for g,mask in masks.items():
        n=int(mask.sum())
        metrics=["repeat","exact","method","intervened","given","parsed","parsed_repeat"]
        if g in ("Transfer","TransferChange","TransferSame","All"):metrics=list(next(iter(bins.values()))[0])
        w=None
        if not g.startswith(("Prior_","Other_")):w=rng.multinomial(n,np.ones(n)/n,size=reps).T.astype(float)/n
        for a,rows in bins.items():
            y=np.array([[z[k][mask] for z in rows] for k in metrics],float)
            assert y.shape==(len(metrics),len(rows),n)
            if w is not None:
                result=r.summarize(y,y.mean(1)@w,metrics)
            else:
                result={k:dict(mean=st.rounded(y[i].mean()*100),by_fit=st.rounded(y[i].mean(1)*100)) for i,k in enumerate(metrics)}
            report[a][g]=dict(info=dict(n=n,clusters=n,rng=10502026,reps=reps if w is not None else 0),levels=result)
    for a,q0 in report.items():
        print(a,"other methods",[round(q0["Transfer"]["levels"][k]["mean"],2) for k in ("repeat","intervened","method","exact")],
                 "exact same/change",[round(q0[g]["levels"]["exact"]["mean"],2) for g in ("TransferSame","TransferChange")],flush=True)
    st.export(st.RESULTS/"1050"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
                  arms=arms,bills=bills,report=report,conditioned=conditioned))
if __name__=="__main__":main(*sys.argv[1:])

