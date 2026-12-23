"""Two case files. Both targets are observed, each with four independent list presentations."""
import os,sys,json,itertools
from collections import Counter
from pathlib import Path
import menu990 as data
from menu990 import ROOT,hx,read,st,r
from travel980 import norm
DOC=ROOT/"notes/1043_pre.md"
MANIFEST=st.RESULTS/"1043"/"pairs.json"
PANELS=("practice","Natural","A")
ORDER=list(itertools.product(range(2),repeat=2))
INSTRUCTION=("There are two separate travel cases. Each has a saved state and a new exchange. "
   "The case numbers identify the matching records, which can appear in different orders. "
   "Update only the requested case. Never mix information between cases. "
   "Return the complete updated state as ONE call using the listed methods. "
   "Keep all constraints of that case unless the new dialogue changes them. "
   "Use string values and omit unspecified fields. Output the method name, a space and a JSON object. "
   "No explanations, notes or markdown.")
SKIP={"dontcare","none","unknown","any","notmentioned","yes","no","na","nil","nothing","nope"}
def pins():
    return {**data.pins(),**{str(p.relative_to(ROOT)):st.sha(p) for p in [Path(__file__),data.MANIFEST,r.MANIFEST,DOC]}}
def observed(x):
    b=x["before"];assert b
    return dict(service=x["service"],state=b,utterances=x["after"],key=x["key"],dialogue=x["dialogue"])
def features(x):
    old={k:norm(v) for k,v in x["state"].items()}
    return set(old),old,set(old.values()),norm(" ".join(x["utterances"]))
def can_pair(x,y):
    return (x["key"]!=y["key"] and x["service"]==y["service"] and x["dialogue"]!=y["dialogue"]
            and x["utterances"]!=y["utterances"] and x["state"]!=y["state"])
def similarity(a,b):
    keys,u,old,words=a;keys2,v,prev,context=b
    silent=[k for k in sorted(keys&keys2) if u[k]!=v[k] and u[k] not in prev and v[k] not in old
            and all(w not in SKIP and w and w not in words and w not in context for w in (u[k],v[k]))]
    return (bool(silent),keys==keys2,len(silent),-len(keys^keys2),len(keys&keys2))
def pair_identifiers(rows):
    assert all(set(x)=={"service","key","dialogue","state","utterances"} for x in rows)
    assert len({x["dialogue"] for x in rows})==len(rows)
    out=[]
    for service in sorted(set(x["service"] for x in rows)):
        group=[x for x in rows if x["service"]==service]
        ft={x["key"]:features(x) for x in group}
        counts=Counter(tuple(sorted(x["state"])) for x in group)
        def order(x):return (counts[tuple(sorted(x["state"]))],hx(["1043pair",x["key"]]))
        pool=sorted(group,key=order)
        while pool:
            x=pool.pop(0)
            remain=[y for y in pool if can_pair(x,y)]
            if not remain:continue
            def rank(y):return similarity(ft[x["key"]],ft[y["key"]])
            y=max(remain,key=rank)
            pool.remove(y)
            u,v=sorted([x["key"],y["key"]],key=lambda k:hx(["1043member",k]))
            out.append([u,v])
    return sorted(out,key=lambda p:hx(["1043order",p]))

def tagcodes(x,y):
    number=[]
    raw=json.dumps([observed(t) for t in (x,y)],ensure_ascii=False)
    for t in (x,y):
        for j in range(1000):
            val=str(100+int(hx(["1043case",t["key"],j])[:12],16)%900)
            if val not in number and val not in raw:break
        else:raise ValueError
        number.append(val)
    assert len(set(number))==2
    return number

def records(rows):
    ids=pair_identifiers([observed(x) for x in rows])
    lookup={x["key"]:x for x in rows}
    assert len(set(sum(ids,[])))==2*len(ids)
    result=[]
    for u,v in ids:
        x,y=lookup[u],lookup[v]
        assert can_pair(observed(x),observed(y))
        tags=tagcodes(x,y)
        for j in (0,1):
            result.append(dict(pair=hx(["1043id",u,v]),which=j,tags=tags[::1-2*j],x=(x,y)[j],y=(y,x)[j]))
    return result
def prompt(rec,p,u):
    x,y=rec["x"],rec["y"];tags=rec["tags"]
    if p is None:
        assert u is None
        return data.prompt(x)
    saved=["Case "+key+"\n"+data.form(t["service"],t["before"],"H") for key,t in zip(tags,(x,y),strict=True)]
    now=["Case "+key+"\nSystem: "+t["after"][0]+"\nUser: "+t["after"][1] for key,t in zip(tags,(x,y),strict=True)]
    assert p in (0,1) and u in (0,1)
    return "\n\n".join([INSTRUCTION,data.menu("H"),"Previous states:\n"+"\n".join(saved[::1-2*p]),
             "New dialogues:\n"+"\n".join(now[::1-2*u]),"Update Case "+tags[0]+"."])
def sorted_index(rec):return 3*int(rec["tags"][1]<rec["tags"][0])
def eligible(x,y):
    old,other=x["before"],y["before"]
    t={norm(a) for a in old.values()}
    wanted={norm(v) for allv in x["answers"].values() for v in allv}
    msgs=[norm(" ".join(c["after"])) for c in (x,y)]
    return sorted(k for k in x["hidden"] if k in other and norm(other[k]) not in t|wanted|SKIP
                 and all(norm(other[k]) not in m for m in msgs))
def grade(rec,prop):
    x,y=rec["x"],rec["y"]
    stats=data.grade(x,prop)
    args=prop[1];keys=eligible(x,y)
    copied=bool(stats["method"] and any(args.get(k)==y["before"][k] for k in keys))
    partner_old=bool(stats["method"] and args==y["before"])
    partner_hit=data.grade(y,prop)["exact"]
    assert not copied or (not stats["exact"] and not stats["carry"])
    return dict(**stats,copied=int(copied),partner_old=int(partner_old),partner=int(partner_hit and not stats["exact"]),
                wrong_valid=int(stats["valid"] and not stats["exact"]))
def inspect(rows,res):
    found=Counter()
    for i,ex in enumerate(res):
        x,y=ex["x"],ex["y"]
        assert res[i^1]["x"]==y and res[i^1]["y"]==x and res[i^1]["pair"]==ex["pair"]
        assert sorted_index(res[i^1])==3-sorted_index(ex)
        block=[prompt(ex,p,u) for p,u in ORDER]
        assert len(set(block))==4 and prompt(ex,None,None)==data.prompt(x)
        for k,t in enumerate(block):
            h,menu,prior,now,end=t.split("\n\n",4)
            assert h==INSTRUCTION and menu==data.menu("H")
            a,b=ORDER[k]
            assert t.rsplit("\n\n",1)[0]==prompt(res[i^1],1-a,1-b).rsplit("\n\n",1)[0]
            assert t.endswith("Update Case "+ex["tags"][0]+".")
            for j,part in enumerate([prior,now]):
                assert part.count("Case "+ex["tags"][0]+"\n")==1 and part.count("Case "+ex["tags"][1]+"\n")==1
                assert int(part.index(ex["tags"][0])>part.index(ex["tags"][1]))==(a,b)[j]
        own=r.parse_text(data.form(x["service"],data.teacher(x),"H"))
        assert grade(ex,own)["exact"]
        keys=eligible(x,y)
        if keys:
            bad=own[1].copy()
            for k in keys:bad[k]=y["before"][k]
            g=grade(ex,(own[0],bad))
            assert g["copied"] and not g["exact"] and g["valid"]
        found["exposed"]+=int(bool(keys))
        found["both"]+=int(bool(keys and eligible(y,x)))
        found["shared"]+=int(set(x["before"])==set(y["before"]))
        found["identical_targets"]+=int(grade(res[i^1],own)["exact"])
    return dict(n=len(res),offered=len(rows),pairs=len(res)//2,service=dict(Counter(z["x"]["service"] for z in res)),
        hash=hx(res),counts=dict(found),identity=[[z["x"]["key"],z["y"]["key"],z["tags"]] for z in res[::2]])
def get():
    docs,panels=data.checked()
    source=dict(practice=docs["practice"],Natural=panels["Natural"],A=panels["A"])
    assert [len(source[k]) for k in PANELS]==[744,500,200]
    assert len({x["dialogue"] for rows in source.values() for x in rows})==1444
    return source,{k:records(v) for k,v in source.items()}
def checked():
    z=read(MANIFEST);source,sets=get()
    assert z["pins"]==pins()
    assert z["info"]=={k:inspect(source[k],v) for k,v in sets.items()}
    return sets
def main():
    files=pins();source,sets=get()
    info={k:inspect(source[k],v) for k,v in sets.items()}
    for k,v in info.items():print(k,{a:b for a,b in v.items() if a!="identity"},flush=True)
    assert files==pins()
    st.export(MANIFEST,dict(job=os.environ["SLURM_JOB_ID"],pins=files,info=info))
if __name__=="__main__":main()
