"""Check a map by asking for the earlier display of the proposed box. Transaction-level evidence."""
import os,sys,itertools,sqlite3,json
from pathlib import Path
from collections import Counter
import numpy as np
import gate1074 as old
from gate1074 import base,ROOT,read,sha,hx,c,d,p,st,server
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1077_pre.md"
def box(row):
    return json.loads("["+row["parameters"]["BBOX"]+"]")
def restore(bbox,display):
    v=dict(zip(d.FLAGS,[*display,bbox]))
    assert d.valid(v)
    return v
def messages(task,ref,panel,tab,receipts):
    seq=d.sequence(task,panel);assert len(seq)==len(tab["transactions"])
    out=[]
    for (x,world,cur,prev),token in zip(seq,tab["transactions"],strict=True):
        before=ref[x["key"]][str(world)+"old"][prev]
        original=box(before)
        old_box=d.obj(d.area(x,world),prev,x["old"])
        assert old_box==restore(original,x["old"]) and before["foreground"]>0
        assert before["parameters"]==server.request(prev,original,*x["old"])
        if token:
            now=receipts[token];b=box(now);q=now["parameters"]
            display=[int(q["WIDTH"]),int(q["HEIGHT"]),q["BGCOLOR"]]
            assert token==server.signature(cur,restore(b,display))
            assert display==d.unpack(restore(b,display))
        else:display=b=None
        out.append((cur,b,display,original,x["old"],before,x["new"]))
    return out
def candidates(original):
    u,v,x,y=original
    return [original,[v,u,y,x]]
def prior_indexes(ref):
    cache={}
    for panels in ref.values():
        for name,items in panels.items():
            if not name.endswith("old"):continue
            for k,row in enumerate(items):
                data=row["parameters"]
                v=restore(box(row),[int(data["WIDTH"]),int(data["HEIGHT"]),data["BGCOLOR"]])
                assert data==server.request(k,v["BBOX"],*d.unpack(v))
                assert cache.setdefault(server.signature(k,v),row)==row
    return cache
def needed(obs,cache):
    todo={}
    for c1,b,display,original,previous,before,goal in obs:
        for proposal in candidates(original):
            assert server.signature(c1,restore(proposal,previous)) in cache
        if b is None:continue
        action=restore(b,previous)
        key=server.signature(c1,action)
        if key not in cache:todo[key]=[c1,action]
    return todo
def gates(c1,b,display,original,previous,before,goal,cache):
    def serve(bbox):
        key=server.signature(c1,restore(bbox,previous))
        row=cache[key]
        assert row["parameters"]==server.request(c1,bbox,*previous)
        return row,key
    matches=[];indices=[]
    for proposal in candidates(original):
        test,key=serve(proposal)
        if server.equal(before,test):matches.append(proposal)
        indices.append(key)
    assert len(matches)==1 and len(set(indices))==2
    issued=b is not None
    row,key=serve(b) if issued else (None,"")
    same=issued and server.equal(before,row)
    properly=issued and display==goal
    corners=issued and old.filter_box(original,b,True,True)["Corners"]
    keep=dict(pixels=properly and same,corners=properly and corners and same,
              count=properly and row["foreground"]==before["foreground"],
              visible=properly and bool(row["foreground"])==bool(before["foreground"]))
    info=dict(any_equal=same,valid=issued,calls=properly,corner_calls=properly and corners)
    return keep,info,key,indices,matches[0]
def audit(task,ref,name,tab,obs,cache):
    seq=d.sequence(task,name)
    raw={k:np.array(v,dtype=int).reshape(-1) for k,v in tab["grades"].items()}
    n=len(task["Dual" if name=="Alias" else name])
    decisions=[];launch=[];hypotheses=[];trace=[]
    for j,(t,item) in enumerate(zip(seq,obs,strict=True)):
        x,world,cur,prev=t
        keep,info,key,tried,proposal=gates(*item,cache)
        assert proposal==d.intended(x,world,cur)["BBOX"]
        assert info["valid"]==raw["valid"][j] and info["calls"]==raw["display"][j]
        decisions.append(keep);launch.append(info)
        hypotheses.append(tried);trace.append(key)
    scores={k:np.asarray([u[k] for u in launch],int) for k in launch[0]}
    counts={};correct=raw["exact"]
    for gate in decisions[0]:
        ok=np.array([r[gate] for r in decisions],int)
        wrong=ok*(1-correct);miss=correct*(1-ok)
        other=ok*raw["wrong_visible"];semantic=ok*(1-raw["pixel"])
        assert np.all(other<=semantic) and np.all(semantic<=wrong)
        counts[gate]=dict(admitted=int(ok.sum()),fp=int(wrong.sum()),fn=int(miss.sum()),
           opposite=int(other.sum()),wrong_image=int(semantic.sum()),membership=hx(ok.tolist()),
           identical=bool(np.array_equal(ok,correct)),n=len(ok))
        for k,y in (("accept",ok),("error",wrong),("miss",miss),("wrong_image",semantic),("opposite",other)):
            scores[gate+"_"+k]=y
    scores["risk_reduction"]=scores["visible_error"]-scores["pixels_error"]
    scores["equivalent_other"]=scores["any_equal"]*(1-raw["geo"])
    scores["lost_geometry"]=raw["geo"]*(1-scores["any_equal"])
    scores["search_with_display"]=raw["display"]
    assert np.array_equal(scores["search_with_display"],raw["repair"])
    summary=dict(census=counts,actual=hx(trace),hypotheses=hx(hypotheses),correct=hx(correct.tolist()),
        checked=int(sum(scores["calls"])),corner_checks=int(sum(scores["corner_calls"])),
        unique=len(set(trace)-{""}),unique_candidates=len(set(itertools.chain(*hypotheses))),search_calls=2*len(obs))
    return summary,{k:v.reshape(n,-1).mean(1) for k,v in scores.items()}
def main(tag,mm,ss,aa):
    models,seeds,arms=[v.split(",") for v in (mm,ss,aa)]
    assert all(t and len(t)==len(set(t)) for t in (models,seeds,arms))
    task,ref=d.checked();src={**base.pins(),**c.pins([HERE,DOC,old.HERE,old.DOC])}
    cache=prior_indexes(ref);previous=set(cache);supplement={}
    fits=[];bins={};bills={};job=os.environ["SLURM_JOB_ID"]
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);record=bills[m+"_"+s]={}
        for a in arms:
            study=1066 if a in ("Matched","Cold","Mixed") else 1067
            z=base.load(study,m,s,a,src)
            receipts=read(ROOT/next(iter(z["executed"])))
            obs={k:messages(task,ref,k,tab,receipts) for k,tab in z["panels"].items()}
            todo=needed(itertools.chain(*obs.values()),cache)
            if todo:
                new=server.dispatch(list(todo.values()))
                for (key,(cur,v)),row in zip(todo.items(),new,strict=True):
                    assert key not in cache and row["parameters"]==server.request(cur,v["BBOX"],*d.unpack(v))
                    cache[key]=row;supplement[key]=row
            panels=record[a]={}
            for k,tab in z["panels"].items():
                panels[k],y=audit(task,ref,k,tab,obs[k],cache)
                bins.setdefault(a,{}).setdefault(k,[]).append(y)
            print(m,s,a,len(todo),{k:t["census"]["pixels"]["fp"] for k,t in panels.items()},flush=True)
    assert set(cache)-previous==set(supplement)
    path=st.RESULTS/"1077"/("extra_"+job+".json")
    path.parent.mkdir(exist_ok=True,parents=True);c.put(path,supplement)
    assert read(path)==supplement
    src.update(c.pins([path]))
    report={}
    for a,panels in bins.items():
        col=report[a]={}
        for name,series in panels.items():
            keys=[x["key"] for x in task["Dual" if name=="Alias" else name]]
            col[name]=p.batch(keys,np.ones(len(keys),bool),p.combine(series),seed=10772026)
    st.export(path.parent/(tag+".json"),dict(job=job,pins=src,fits=fits,arms=arms,extra=len(supplement),
              precomputed=len(previous),report=report,bills=bills))
if __name__=="__main__":main(*sys.argv[1:])
