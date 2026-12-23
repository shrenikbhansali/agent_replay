"""Probe-count and public-encoder sensitivity on the same already checked 951 models."""
import os,sys,math
from pathlib import Path
import numpy as np
import metadata955 as met
from metadata955 import ROOT,a,b,p,c,st,OUT,VERSIONS
import trace951 as trace
N=(0,2,4,8,12,20,30,40)
REPS=50
META=OUT/"metadata.json"

def greedy(rows,orbits):
    roles={}
    value={}
    for domain,orb in orbits.items():
        for kind,items in orb.items():
            if kind=="maps":continue
            for k,options in items.items():
                if len(options)>1:value[domain,kind,k]=math.log(len(options))
    for i,e in enumerate(rows):
        domain=a.domain(e["action"]);seen={(domain,"methods",e["action"])}
        for occurrences in a.fingerprint(e["args"]).values():
            if len(occurrences)==1:seen.add((domain,"fields",occurrences[0]))
        roles[i]=seen&set(value)
    todo=set(range(len(rows)));covered=set();order=[];coverage=[]
    while todo:
        gain=lambda i:sum(value[k] for k in sorted(roles[i]-covered))
        win=min(todo,key=lambda i:(-round(gain(i),10),c.hx(["active955",rows[i]["key"]])))
        todo.remove(win);order.append(win)
        covered.update(roles[win]);coverage.append(len(covered))
    return order,dict(order=order,orbit_incidence=len(value),covered=coverage,
                     no_witness=sorted(set(value)-covered))

def derive(tk,archive,gen,menus,metadata):
    assert len(gen)==80
    examples={}
    learned={};ranks={}
    for j,v in enumerate(VERSIONS):
        samples=[]
        for row,y in zip(archive,gen[j*40:j*40+40],strict=True):
            op,obj=b.parse(b.l.answer(tk,y,cap=b.CAP))
            samples.append((row["action"],row["args"],op,obj))
        inds,history=greedy(archive,metadata["orbits"][v])
        ranks[v]=history
        recipes=learned[v]={}
        for lab in ["active",*range(REPS)]:
            seq=inds if lab=="active" else sorted(range(40),key=lambda i:c.hx(["random955",lab,archive[i]["key"]]))
            assert sorted(seq)==list(range(40))
            for k in N:
                picks=[samples[i] for i in seq[:k]]
                m,_=a.solve(menus["0"],menus[v],picks,"Both")
                recipes[f"{lab}_{k}"]=m
        assert recipes["active_0"]==metadata["predictions"][v]["Lexical"]
        for name,rec in metadata["predictions"][v].items():recipes[name]=rec
        examples[v]=c.hx(samples)
    return learned,examples,ranks

def scores(data,tokens,tk,maps,orbits):
    xs=data["dev_eval"]
    vmap=b.rev.versions(data)
    assert len(tokens)==2920
    old=[b.parse(b.l.answer(tk,y,cap=b.CAP)) for y in tokens[3::4]]
    target=[b.rev.shift(x,data["books"][vmap[x["dialogue"]]]) for x in xs]
    def grade(align):
        ans=[]
        for x,(op,obj),gold in zip(xs,old,target,strict=True):
            dst=b.transform(op,obj,align[vmap[x["dialogue"]]])
            ans.append(int(dst==(gold["action"],gold["args"])))
        return ans
    oracle=np.asarray(grade(data["books"]))
    table={};seen={};allrows={}
    for name in sorted(maps["2"]):
        d={v:maps[v][name] for v in VERSIONS};h=c.hx(d)
        if h not in seen:
            current=grade(d)
            q={v:met.quality(d[v],data["books"][v],orbits[v]) for v in VERSIONS}
            auth=np.asarray(current)
            seen[h]=dict(records=int(sum(current)),entries=sum(yp["entries_ok"] for yp in q.values()),
                         fields=sum(yp["field_ok"] for yp in q.values()),
                         lost=int(((auth==0)&(oracle==1)).sum()),gained=int(((auth==1)&(oracle==0)).sum()),
                         methods=sum(yp["method_ok"] for yp in q.values()),
                         ambiguous=sum(yp["amb_ok"] for yp in q.values()))
            allrows[h]=current
        table[name]=h
    return oracle.tolist(),seen,table,allrows

def main(m,seed,arm):
    src=met.sources()
    src.update(c.pins([Path(__file__),Path(trace.__file__),META]))
    meta=c.read(META)
    for k,h in meta["pins"].items():assert c.sha(ROOT/k)==h
    dataset=p.benchmark(seed)
    menus=b.public(dataset);archive=b.lookup(dataset)
    tk=b.br.replay.CachedSize(c.get_tokenizer(m))
    assert meta["menu"]==c.hx(menus)
    proof=c.dest(951,m,seed,arm)/"checked.json"
    cert=c.read(proof)
    folder=c.folder(951,m,seed,arm,cert["gpu"])
    pin=folder/"sealed.json";gen=folder/"generations.json"
    assert cert["sealed"]==c.sha(pin) and c.read(pin)["hashes"][str(gen.relative_to(ROOT))]==c.sha(gen)
    src.update(c.pins([proof,pin,gen]))
    maps,examples,ranks=derive(tk,archive,c.read(gen),menus,meta)
    z=st.check(951,m,seed,arm,src)
    assert z["obs"]==examples
    for v in VERSIONS:assert maps[v]["active_40"]==z["alignment"][v]["Both"]
    _,toks=trace.callfile(943 if arm=="B" else 944,m,seed,arm,src)
    oracle,records,table,scores_all=scores(dataset,toks["dev_eval"] if arm=="B" else toks,tk,maps,meta["orbits"])
    assert oracle==[x[3] for x in z["results"]["Oracle"]["grades"]["exact"]]
    assert scores_all[table["active_40"]]==[x[3] for x in z["results"]["Both"]["grades"]["exact"]]
    assert scores_all[table["active_0"]]==[x[3] for x in z["results"]["Lexical"]["grades"]["exact"]]
    for lab in range(REPS):
        assert table[f"{lab}_40"]==table["active_40"]
    curve={}
    for k in N:
        points=[records[table[f"{j}_{k}"]] for j in range(REPS)]
        avg={key:float(np.mean([q[key] for q in points])) for key in points[0]}
        curve[str(k)]=dict(active=records[table["active_"+str(k)]],random=avg)
    print("model",m,"curves",[(k,round(t["random"]["records"],2),t["active"]["records"]) for k,t in curve.items()],flush=True)
    print("oracle",sum(oracle),"metadata",{k:records[table[k]]["records"] for k in meta["predictions"]["2"]},flush=True)
    st.export(OUT/m/seed/(arm+".json"),dict(model=m,seed=seed,arm=arm,pins=src,ranks=ranks,job=os.environ["SLURM_JOB_ID"],
        curve=curve,records=records,oracle=oracle,names=table,scores=scores_all,reps=REPS))
if __name__=="__main__":main(*sys.argv[1:])
