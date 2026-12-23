"""Selection of even/odd triples, success on paired directions and offline result sets."""
from collections import Counter
from pathlib import Path
import os,sys,itertools,sqlite3
import numpy as np
import leg1063 as leg
import verify1063 as validator
from leg1063 import c,rail,route,ROOT,hx,read,sha,EVEN,ODD
from report1059 import p,st
def census(t):
    y=np.asarray(t["grades"]["exact"],int)
    assert y.shape==(232,8) and np.isin(y,[0,1]).all()
    n=y.sum(1);e=y[:,EVEN].sum(1);o=y[:,ODD].sum(1)
    full_e=(e==4)&(o<4);full_o=(o==4)&(e<4)
    active=full_e|full_o
    assert np.array_equal(e+o,n)
    cube=y.reshape(-1,2,2,2)
    pair={k:cube.sum((0,i+1)).tolist() for i,k in enumerate(("PR","CR","CP"))}
    patterns=Counter("".join(map(str,row)) for row in y)
    stats=dict(n=int(n.sum()),covered=int(sum(n>0)),complete=int(sum(n==8)),
          even_only=int(full_e.sum()),odd_only=int(full_o.sum()),unique=int(active.sum()),
          difference=int(full_e.sum())-int(full_o.sum()),even=int(e.sum()),odd=int(o.sum()),
          in_half=int(4*active.sum()),movable_share=float(4*active.sum()/max(n.sum(),1)),
          total_shift=int(abs(e-o)[active].sum()),margins=pair,by_cell=y.sum(0).tolist(),patterns=dict(patterns))
    vals=dict(even=e/4,odd=o/4,all=n==8,complete_even=full_e,complete_odd=full_o,
         unique=active,sign=full_e.astype(float)-full_o.astype(float),average=n/8)
    return stats,vals
def named(m,s,groups,src):
    # Reuse unchanged named predictions, then apply deterministic order and direction.
    root=c.dest(1059,m,s,"Named");receipt=read(root/"checked.json")
    folder=c.folder(1059,m,s,"Named",receipt["gpu"])
    truth=st.check(1059,m,s,"Named",src)
    seal=read(folder/"sealed.json")
    assert receipt["sealed"]==sha(folder/"sealed.json") and seal["hashes"]==rail.assets(folder,"Named")
    assert seal["sig"]==rail.context(m,s,"Named")[-1] and seal["job"]==receipt["gpu"]
    src.update(c.pins([folder/"sealed.json",folder/"generations.json"]))
    data=read(folder/"generations.json")
    assert data.keys()=={"A","Natural"}
    assert all(truth["panels"][k]["outputs"]==hx(t) for k,t in data.items())
    tk=leg.q.r.CachedSize(c.get_tokenizer(m))
    out=validator.grade(tk,groups,data,named=True)
    for key in data:
        correct=np.asarray(out[key]["grades"]["exact"])[:,::2]
        assert np.array_equal(correct,np.asarray(truth["panels"][key]["grades"]["exact"]))
    return out
def features(table,key):
    w=2 if key=="A" else 1
    n=len(table["linked"])
    assert n==200
    linked=np.asarray(table["linked"],bool)
    assert sum(linked)==(154 if w==2 else 0)
    out={}
    for k,v in table["grades"].items():
        if k in rail.EXEC and key!="A":continue
        x=np.asarray(v,float).reshape(n,w,8)
        assert np.isin(x,[0,1]).all()
        full=x.reshape(n,w,2,2,2)
        prefix="" if k=="exact" else k+"_"
        if k not in ("roles","reversed","exact","other","valid","copy",*rail.EXEC):continue
        out[prefix+"mean"]=x.mean((1,2))
        out[prefix+"even"]=x[:,:,EVEN].mean((1,2))
        out[prefix+"odd"]=x[:,:,ODD].mean((1,2))
        if k in ("exact","roles","result","opposite","copy"):
            out[prefix+"outbound"]=full[:,:,:,:,0].mean((1,2,3))
            out[prefix+"reverse"]=full[:,:,:,:,1].mean((1,2,3))
            out[prefix+"observed"]=x[:,0,:].mean(1)
            out[prefix+"C"]=x[:,:,[0,1,6,7]].mean((1,2))
            out[prefix+"X"]=x[:,:,[2,3,4,5]].mean((1,2))
            if k in ("exact","roles","result"):
                out[prefix+"all"]=x.min((1,2))
                out[prefix+"all_even"]=x[:,:,EVEN].min((1,2))
                out[prefix+"all_odd"]=x[:,:,ODD].min((1,2))
                out[prefix+"both"]=full.min(4).mean((1,2,3))
                out[prefix+"both_P"]=full.min(3).mean((1,2,3))
                out[prefix+"both_C"]=full.min(2).mean((1,2,3))
                for i,z in enumerate(leg.CELLS):
                    out[prefix+"".join(map(str,z))]=x[:,:,i].mean(1)
    if w==2:
        for label in ("mean","odd","even"):
            assert np.allclose(sum(out[k+"_"+label] for k in ("result","wrong","empty","rejected")),linked.astype(float))
            assert np.all(out["opposite_"+label]<=out["wrong_"+label])
            assert np.all(out[label]<=out["roles_"+label])
        assert np.all(out["copy_even"]<=out["roles_even"])
        assert np.all(out["copy_odd"]+out["roles_odd"]<=1)
    return out
def summaries(groups,store,cache):
    report={}
    for k,arm in store.items():
        xs=groups[k]
        ids=[x["dialogue"] for x in xs];assert len(set(ids))==200
        for a,rows in arm.items():
            z=p.combine(rows)
            pure={name:t for name,t in z.items() if name.split("_")[0] not in rail.EXEC}
            # "full" refers to passenger information in the database scores only.
            doc=report.setdefault(a,{})
            doc[k]=p.batch(ids,np.ones(200,bool),pure,seed=10632026)
            if k=="A":
                db={name:t for name,t in z.items() if name.split("_")[0] in rail.EXEC}
                doc["A_db"]=p.batch(ids,np.asarray(cache[k],bool),db,seed=10632026)
            for service in route.SERVICES:
                m=np.array([x["service"]==service for x in xs])
                doc[k+"_"+service]=p.batch(ids,m,{h:p0 for h,p0 in pure.items() if h in
                          ("all","both","mean","even","odd","roles_odd","copy_mean","valid_mean")},seed=10632026)
    return report
def comparison(data,store,cache,pairs):
    for panel,sub in store.items():
        block={}
        for key,table in data.items():
            doc=table[panel]
            assert cache.setdefault(panel,doc["linked"])==doc["linked"]
            block[key]=features(doc,panel)
        for a,b in pairs:
            assert a+"-"+b not in block
            block[a+"-"+b]={k:v-block[b][k] for k,v in block[a].items()}
        for a,t in block.items():sub.setdefault(a,[]).append(t)
def pins():
    return c.pins([Path(__file__),validator.ROOTFILE,validator.NOTE,Path(leg.__file__),leg.DOC,Path(rail.__file__),rail.DOC,
            Path(route.__file__),route.DOC,route.OUT,Path(p.__file__),Path(st.__file__)])
def main(tag,mm,ss,compile_flag="1"):
    models=mm.split(",");seeds=ss.split(",")
    assert all(t and len(t)==len(set(t)) for t in (models,seeds))
    groups=route.checked();src=pins()
    store={k:{} for k in ("A","Natural")};bills={};cache={};fits=[];selection=[]
    for m,s in itertools.product(models,seeds):
        fits.append([m,s])
        z=st.check(1063,m,s,"Grid",src)
        assert (m,s,"Grid")==(z["model"],z["seed"],z["arm"])
        stats,vals=census(z["panels"]["practice"]);selection.append(vals)
        bills[m+"_"+s]=dict(stats=stats,design=z["design"],seconds=z["seconds"],peak=z["peak"])
        print(m,s,stats["n"],stats["even_only"],stats["odd_only"],stats["by_cell"],flush=True)
        tables={"Grid":z["panels"]};pairs=[]
        if int(compile_flag):
            tables["Named"]=named(m,s,groups,src);pairs.append(("Grid","Named"))
        comparison(tables,store,cache,pairs)
    practice=p.batch([x["dialogue"] for x in groups["practice"]],np.ones(232,bool),p.combine(selection),seed=10632026)
    report=summaries(groups,store,cache)
    st.export(st.RESULTS/"1063"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,
             fits=fits,bills=bills,practice=practice,report=report))
if __name__=="__main__":main(*sys.argv[1:])

