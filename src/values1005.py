"""Subset of already-used MultiWOZ records: literal user edits and silent persistence."""
import os,sys,re,itertools,json
from collections import Counter,defaultdict
from pathlib import Path
import menu990 as d
from menu990 import r,st,ROOT,hx,read
from travel980 import norm
DOC=ROOT/"notes/1005_pre.md"
MANIFEST=st.RESULTS/"1005"/"design.json"
PANELS=("Natural","A")
SKIP={"dontcare","none","unknown","yes","no","any","notmentioned","na","nope","nil","notgiven","nothing"}
def pins():
    files=[DOC,Path(__file__),d.MANIFEST,r.MANIFEST]
    return {**d.pins(),**{str(p.relative_to(ROOT)):st.sha(p) for p in files}}
def shape(v):
    if norm(v) in SKIP or not norm(v):return None
    if re.fullmatch("[0-9]+",v):return "int"
    if re.fullmatch("[0-9]{1,2}:[0-9]{2}",v):return "clock"
    return "text" if any(c.isalpha() for c in v) else None
def mention(v,line):
    return list(re.finditer(r"(?<!\w)"+re.escape(v)+r"(?!\w)",line,re.IGNORECASE))
def literal(v,user):
    occ=mention(v,user)
    if len(occ)!=1 or shape(v) is None:return False
    front=user[:occ[0].start()]
    # Exclude explicit negation or a comparative directly before a numeric constraint.
    if re.search(r"(?:\bnot\b|\bno\b|n't\b|\bavoid\b|\bexcept\b|\binstead of\b|\brather than\b|\bmore than\b|\bless than\b)(?:\W+\w+){0,3}\W*$",front,re.I):return False
    return True
def present(v,x):
    return any(mention(v,line) for line in x["after"])
def clean(v,x,other):
    y=norm(v)
    return bool(shape(v) and y not in other and not present(v,x))

def fields(x,ans):
    # ans is a singleton list per issued key in the practice set.
    # Never consult successful spelling alternatives withheld from training.
    before=x["before"];user=x["after"][1]
    total=Counter(norm(v) for v in before.values())
    for key,values in ans.items():
        total.update(set(norm(v) for v in values))
    add=[];retain=[]
    for k in sorted(ans):
        if k in before:
            v=before[k]
            if v in ans[k] and total[norm(v)]==2 and shape(v) and not present(v,x):
                if all(not present(w,x) for w in ans[k]):retain.append(k)
        else:
            active=[v for v in ans[k] if total[norm(v)]==1 and literal(v,user)]
            if active:
                v=sorted(active,key=lambda u:(-len(u),u))[0]
                add.append((k,v))
    return add,retain,set(total)

def eligible(x,values):
    ans={k:[v] for k,v in values.items()}
    added,keep,used=fields(x,ans)
    if not keep or not added:return None
    role,v=min(added,key=lambda t:hx(["1005edit",x["key"],*t]))
    return dict(role=role,v=v,labels=sorted(used),hidden=sorted(keep),x=x,values=values)
def counterpart(a,b):
    x=a["x"];y=b["x"]
    # Same semantic role and data type. Never use the answers of a failed practice record.
    return (a["role"]==b["role"] and x["service"]==y["service"] and x["dialogue"]!=y["dialogue"]
       and shape(a["v"])==shape(b["v"]) and clean(b["v"],x,a["labels"]) and clean(a["v"],y,b["labels"]))
def pairs(items):
    g=defaultdict(list)
    for x,u in items:
        z=eligible(x,u)
        if z:g[(x["service"],z["role"],shape(z["v"]))].append(z)
    pairs=[];N=0
    for key in sorted(g):
        members=sorted(g[key],key=lambda a:hx(["1005pairs",a["x"]["key"]]))
        N+=len(members)
        graph=[set() for row in members]
        for i,j in itertools.combinations(range(len(members)),2):
            if counterpart(members[i],members[j]):
                graph[i].add(j);graph[j].add(i)
        while any(graph):
            i=min((len(q),k) for k,q in enumerate(graph) if q)[1]
            j=min((len(graph[k]),k) for k in graph[i])[1]
            assert j!=i and i in graph[j]
            for v in (i,j):
                for u in graph[v]:graph[u].remove(v)
                graph[v].clear()
            pairs.append((members[i],members[j]))
    pairs.sort(key=lambda ab:hx(["1005train",ab[0]["x"]["key"],ab[1]["x"]["key"]]))
    assert len({a["x"]["key"] for ab in pairs for a in ab})==2*len(pairs)
    return pairs,dict(n=len(items),eligible=N,paired=2*len(pairs),pair_hash=hx(pairs),
        cells=dict(Counter(a["x"]["service"]+"/"+a["role"] for ab in pairs for a in ab)))
def pool(docs):
    p=defaultdict(set)
    for x in docs["teach"]:
        for k,v in list(x["before"].items())+list(d.teacher(x).items()):
            if shape(v):p[x["service"],k,shape(v)].add(v)
    return {k:sorted(v) for k,v in p.items()}
def census(rows):
    overwrite=literal_count=silent=added=0
    for x in rows:
        change=set(x["changed"])&set(x["before"])
        overwrite+=bool(change)
        literal_count+=any(literal(v,x["after"][1]) for k in change for v in x["answers"][k])
        edit,kept,_=fields(x,x["answers"])
        added+=bool(edit)
        silent+=bool(kept)
    return dict(n=len(rows),overwrite=overwrite,literal_overwrite=literal_count,added=added,silent=silent)
def choose(rows,bank):
    selected=[];counts=Counter()
    for x in rows:
        added,retain,used=fields(x,x["answers"])
        candidates=[]
        for (e,v),h in itertools.product(added,retain):
            if h not in x["hidden"]:continue
            val=x["before"][h]
            a0=bank.get((x["service"],e,shape(v)),[])
            a1=bank.get((x["service"],h,shape(val)),[])
            edit=[q for q in a0 if clean(q,x,used)]
            held=[q for q in a1 if clean(q,x,used)]
            # Hash ranks independent of the reference model and prompt adapter.
            for u in sorted(edit,key=lambda t:hx(["1005insert",x["key"],e,t])):
                possible=[t for t in held if norm(t)!=norm(u)]
                if not possible:continue
                alt=min(possible,key=lambda t:hx(["1005carry",x["key"],h,t]))
                candidates.append((e,v,u,h,alt))
                break
        if not candidates:continue
        e,v,u,h,w=min(candidates,key=lambda t:hx(["1005test",x["key"],t]))
        assert e not in x["before"] and h in x["before"] and v in x["answers"][e]
        assert u not in x["answers"][e] and w not in x["answers"][h]
        selected.append(dict(x=x,role=e,v=v,wrong=u,keep=h,replacement=w))
        counts[x["service"]+"/"+e]+=1
    summary=dict(**census(rows),cases=len(selected),cells=dict(counts),keys=[v["x"]["key"] for v in selected],hash=hx(selected))
    return selected,summary
def select(docs,panels):
    bank=pool(docs);tasks={};meta={}
    for panel in PANELS:
        tasks[panel],meta[panel]=choose(panels[panel],bank)
    assert sum(map(len,tasks.values()))==len({i["x"]["dialogue"] for t in tasks.values() for i in t})
    return tasks,meta
def checked():
    z=read(MANIFEST)
    assert pins()==z["pins"]
    docs,panels=d.checked()
    tasks,meta=select(docs,panels)
    assert meta==z["panels"]
    return docs,panels,tasks
def main():
    sig=pins();docs,panels=d.checked()
    tasks,meta=select(docs,panels)
    for key,v in meta.items():print(key,{k:x for k,x in v.items() if k not in ("hash","keys")},flush=True)
    # Coverage illustration with reference strings. Never an input to fitting.
    train={}
    for k in ("teach","practice"):
        _,est=pairs([(x,d.teacher(x)) for x in docs[k]])
        train[k]=dict(**census(docs[k]),reference=est)
        print(k,train[k],flush=True)
    assert pins()==sig
    st.export(MANIFEST,dict(job=os.environ["SLURM_JOB_ID"],pins=sig,panels=meta,capacity=train))
if __name__=="__main__":main()
