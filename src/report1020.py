"""Disaggregate location retrieval, role-specific spelling, reversals and whole-call invalidation."""
import os,sys,itertools,sqlite3
from pathlib import Path
import numpy as np
import report1004 as old
from report1004 import agent,c,l,br,hx,sha,read,p,r,st
DOC=st.ROOT/"notes/1020_pre.md"
def assess(x,k,w,o,call):
    s=x["service"];op,args=call
    _,want=r.world(x,w);i,j=r.PAIR
    original=r.grade(x,k,w,call,False)
    rev={t:[r.fields(s,u)[t] for u in (0,1)] for t in r.PAIR}
    assert len(set(rev[i]+rev[j]))==4
    obj=args if args is not None else {}
    keys={t:[v for key,v in obj.items() if key in rev[t]] for t in r.PAIR}
    unique=all(len(keys[t])==1 for t in r.PAIR)
    present=original["present"]
    current=all(obj.get(r.fields(s,k)[t]) in want[t] for t in r.PAIR)
    either=unique and all(keys[t][0] in want[t] for t in r.PAIR)
    reverse=unique and keys[i][0] in want[j] and keys[j][0] in want[i]
    unknown=not unique and present
    duplicate=any(len(z)>1 for z in keys.values())
    indexes={field:[a for a,v in enumerate(obj.values()) if v in want[field]] for field in r.PAIR}
    follows=present and (min(indexes[i])<min(indexes[j]))==(o==0)
    assert not (reverse and either)
    assert original["roles"]<=int(current)<=present and original["fixed_roles"]<=int(either)<=present
    assert (not present)+int(unknown)+int(either)+int(reverse)+int(unique and present and not (either or reverse))==1
    def predicted():
        # Which known role receives which place, independent of method and vocabulary?
        if not unique or not (either or reverse):return ""
        return str(w ^ int(reverse))
    props=dict(either=either,current=current,reversal=reverse,both_values=present,
            no_values=not present,spelling_unresolved=unknown,duplicate=unknown and duplicate,
            other_placement=unique and present and not (either or reverse),
            other_blocked=either and not original["fixed_roles"],other_current=current and not original["roles"],
            follows=follows,alias_mixed=either and not any(all(obj.get(r.fields(s,u)[t]) in want[t] for t in r.PAIR) for u in (0,1)))
    return {key:int(value) for key,value in props.items()},predicted(),original

def compute(bundle,pred,obs):
    xs,text,lookup=bundle;raw=np.array(obs["matrix"])
    assert len(xs)==200 and obs["panel"]=="A" and obs["items"]==[x["key"] for x in xs]
    out={}
    for view in ("C","X"):
        data=[];extras=[]
        for a,x in enumerate(xs):
            by=[];flags=[]
            for k in (0,1):
                vals=[];seen=[]
                for pos,idx in enumerate(lookup[a][k][view]):
                    parts,z,g=assess(x,k,pos//2,pos%2,pred[idx])
                    assert np.array_equal(raw[a,k,obs["views"].index(view),pos,:],[g[q] for q in obs["metrics"]])
                    vals.append({**parts,**{t:g[t] for t in ("roles","fixed_roles","exact","reconciled","present")}})
                    seen.append(z)
                by.append(vals)
                def matched(i,j):return int(bool(seen[i]) and seen[i]==seen[j])
                flags.append(dict(frozen_across_worlds=(matched(0,2)+matched(1,3))/2,
                        order_flip=sum(bool(seen[i]) and bool(seen[i+1]) and seen[i]!=seen[i+1] for i in [0,2])/2,
                        roles_bothworlds=sum(seen[i]=="0" and seen[i+2]=="1" for i in [0,1])/2,
                        order_stable=(matched(0,1)+matched(2,3))/2))
            data.append(by);extras.append(flags)
        for name in data[0][0][0]:
            y=np.array([[[v[name] for v in by] for by in item] for item in data])
            assert y.shape==(200,2,4)
            out[view+"/"+name]=y.min(2).mean(1)
            out[view+"/"+name+"_rate"]=y.mean((1,2))
            out[view+"/"+name+"_any"]=y.max(2).mean(1)
        for name in extras[0][0]:out[view+"/"+name]=np.array([[x[name] for x in pair] for pair in extras]).mean(1)
        out[view+"/role_only_gap"]=out[view+"/either"]-out[view+"/fixed_roles"]
        out[view+"/label_gap"]=out[view+"/either"]-out[view+"/current"]
    return out
def main(tag,ms,ss,aa):
    models,seeds,arms=[v.split(",") for v in (ms,ss,aa)]
    assert all(v and len(set(v))==len(v) for v in (models,seeds,arms))
    files=[Path(__file__),DOC,Path(old.__file__),Path(p.__file__),Path(st.__file__),r.MANIFEST]
    src={**r.inputs(),**{str(q.relative_to(st.ROOT)):st.sha(q) for q in files}}
    bundle=r.checked("A");xs=bundle[0];group=[x["dialogue"] for x in xs]
    fits=[];store={}
    for m in models:
        agent.old.register(m)
        tk=br.replay.CachedSize(c.get_tokenizer(m))
        for s in seeds:
            fits.append([m,s]);col={}
            for a in arms:
                pred,z,_,_=old.proposals(m,s,a,"A",tk,src,bundle)
                col[a]=compute(bundle,pred,z)
            for a,b in itertools.combinations(arms,2):
                col[a+"-"+b]={k:x-col[b][k] for k,x in col[a].items()}
            for k,x in col.items():store.setdefault(k,[]).append(x)
    result={}
    for name,values in store.items():
        q=p.combine(values)
        result[name]={k:p.batch(group,np.array([k=="all" or x["service"]==k for x in xs]),q,seed=10202026)
            for k in ("all","taxi","train")}
        print(name,{k:v["mean"] for k,v in result[name]["all"]["levels"].items() if k in ("X/reversal_rate","X/either","X/role_only_gap","X/current")},flush=True)
    st.export(st.RESULTS/"1020"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,report=result))
if __name__=="__main__":main(*sys.argv[1:])
