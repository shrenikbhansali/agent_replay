"""Lock one prospectively ordered set of teachers before any student sees the chosen histories."""
import os,sys,sqlite3,itertools
from pathlib import Path
from collections import Counter
import common1092 as paired
from common1092 import t,w,stem,d,c,hx,st,sha,read,ROOT
HERE=Path(__file__).resolve()
MODELS=tuple(w.MODELS)
SALT=20261222
def doc(study):
    assert study in (1094,1095,1096)
    return ROOT/("notes/1094_pre.md" if study==1094 else "notes/1095_pre.md")
def get_data(study):
    files=c.pins([HERE,doc(study),paired.HERE,t.HERE,Path(st.__file__)])
    masks={};texts={};meta={};fixed={}
    if study==1094:
        for m in MODELS:
            f,z=paired.load(m,files)
            masks[m]=[z["approve"][i:i+4] for i in range(0,len(z["approve"]),4)]
            texts[m]=[hx(v) if v else "" for v in z["strings"]]
            meta[m]={k:z[k] for k in ("match","calls","gpu")}
        grid=t.grid(f)
        ids=[hx([x["op"],x["key"],k]) for x,j,k,u,v,w0 in grid[::4]]
        jobs=[x["op"] for x,j,k,u,v,w0 in grid[::4]]
        prompts=[d.prompt(*v) for v in grid]
        fixed=dict(keys=ids,targets=[hx(d.truth(*v)) for v in grid],indices=list(map(hx,prompts)),prompts=hx(prompts),
                   total=len(prompts),distinct=len(set(prompts)))
    else:
        for m in MODELS:
            file=st.RESULTS/str(study)/"verified"/(m+".json")
            z=read(file)
            assert (z["model"],z["domain"])==(m,study)
            assert all(sha(ROOT/k)==v for k,v in z["pins"].items())
            files.update(c.pins([file]))
            if not fixed:fixed=z["design"]
            assert fixed==z["design"]
            masks[m]=z["labels"];texts[m]=z["literal"];meta[m]=dict(job=z["job"],seed=z["seed"])
            assert z["responses"]==[tgt if cell else "" for tgt,cell in zip(fixed["targets"],itertools.chain.from_iterable(z["labels"]),strict=True)]
        jobs=[{1095:"GetMap",1096:"SGD"}[study]]*len(fixed["keys"])
    assert len(set(fixed["keys"]))==len(fixed["keys"])==len(jobs)
    assert all(len(v)==len(jobs) for v in masks.values())
    return fixed,jobs,masks,texts,meta,files
def plan(study,selected,fixed,masks,texts,salt):
    ids=fixed["keys"];target=fixed["targets"];index=fixed["indices"]
    mat={};count={};literal={}
    for m in MODELS:
        labs=[masks[m][i] for i in selected]
        mat[m]=[paired.options(y) for y in masks[m]]
        counts=Counter("".join(str(int(x)) for x in u) for u in labs)
        assert sum(counts.values())==len(selected)
        good=sum(bool(mat[m][i]) for i in selected)
        match=sum(v[0]+v[3] for v in labs);cross=sum(v[1]+v[2] for v in labs)
        count[m]=dict(n=len(labs),masks=dict(counts),complete=good,match=int(match),cross=int(cross),
                     full_gap=(match-cross)/(2*len(labs)))
    chosen=[i for i in selected if all(mat[m][i] for m in MODELS)]
    assigned={};preferred=[int(hx(["matching",study,salt,ids[i]]),16)%2 for i in chosen]
    resolution=[];n=len(chosen)
    for m in MODELS:
        actual=[p if p in mat[m][i] else 1-p for i,p in zip(chosen,preferred,strict=True)]
        assert all(x in mat[m][i] for x,i in zip(actual,chosen))
        trace=[];approved=[];active=[]
        for i,a in zip(chosen,actual):
            for cell in paired.MATCH[a]:
                assert masks[m][i][cell] and texts[m][4*i+cell]
                active.append(index[4*i+cell])
                trace.append(texts[m][4*i+cell]);approved.append(target[4*i+cell])
        assert len(trace)==len(approved)==2*n
        assert not resolution or resolution==approved
        resolution=approved
        literal[m]=trace
        count[m].update(fallback=sum(j!=k for j,k in zip(preferred,actual)),both=sum(len(mat[m][i])==2 for i in chosen),
             literal_match=sum(x==y for x,y in zip(trace,approved)),agree=n-sum(actual),tokens=hx(trace),
             opposite=sum(actual),assignment=hx(actual),distinct=len(set(active)))
        assigned[m]=actual
    ties=sum(len({tuple(mat[m][i]) for m in MODELS})==1 for i in chosen)
    forced=sum(not set.intersection(*(set(mat[m][i]) for m in MODELS)) for i in chosen)
    changed=sum(len(set(ts))>1 for ts in zip(*assigned.values()))
    raw=sum(len(set(ts))==1 for ts in zip(*literal.values()))
    pairs={}
    for a,b in itertools.combinations(MODELS,2):
        direction=count[a]["agree"]-count[b]["agree"]
        pairs[a+"-"+b]=dict(gap=direction,different=sum(x!=y for x,y in zip(assigned[a],assigned[b])),
                          raw=sum(x==y for x,y in zip(literal[a],literal[b])))
    ranking=sorted(MODELS,key=lambda m:-count[m]["agree"])
    reps={}
    all_choices={**assigned,"Coin":preferred,"Soft":[.5]*n}
    for name,vec in all_choices.items():
        reps.setdefault(tuple(vec),name)
    return dict(n=n,total=len(selected),kept=chosen,requests=hx([ids[i] for i in chosen]),labels=hx(resolution),
       order=ranking,preferred=preferred,frequencies=count,identical_options=ties,forced=forced,changed=changed,
       assignment=assigned,literal_common=raw,pairs=pairs,representatives={a:reps[tuple(v)] for a,v in all_choices.items()})
def main(study0,salt=str(SALT)):
    study=int(study0);salt=int(salt)
    fixed,jobs,masks,texts,meta,files=get_data(study)
    groups={};op={1094:"Swatch",1095:"GetMap",1096:"SGD"}[study]
    for name in sorted(set(jobs)):
        labels=[i for i,v in enumerate(jobs) if v==name]
        val=plan(study,labels,fixed,masks,texts,salt)
        groups[name]=val
        print(study,name,val["n"],val["changed"],val["forced"],[(m,val["frequencies"][m]["agree"]) for m in val["order"]],flush=True)
    if study in (1095,1096):
        assert (groups[op]["n"],groups[op]["forced"])=={1095:(249,1),1096:(164,0)}[study]
    target=st.RESULTS/str(study)/("locked.json" if salt==SALT else "locked_"+str(salt)+".json")
    st.export(target,dict(job=os.environ["SLURM_JOB_ID"],pins=files,domain=study,salt=salt,models=MODELS,design=fixed,
              task=op,teachers=meta,groups=groups,masks=masks))
if __name__=="__main__":main(*sys.argv[1:])
