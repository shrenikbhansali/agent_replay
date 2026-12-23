"""Revalidate 1063. Acceptable spelling variants need not copy the literal previous array."""
import sys,os,sqlite3
from pathlib import Path
from leg1063 import (c,rail,route,q,l,parse,CAP,sha,read,hx,context,encode,stats,assess,compiler,CELLS)
ROOTFILE=Path(__file__).resolve()
NOTE=ROOTFILE.parents[1]/"notes/1063_check.md"
def series(tk,xs,raw,key,engine,named=False):
    decoded=[parse(l.answer(tk,y,cap=CAP)) for y in raw]
    ptr=0;runs=[];supported=[]
    sets={}
    if key=="A":
        rows,_,_=route.r.checked(key)
        verified,_=route.q.checked(engine,rows,key)
        sets={x["key"]:z for _,x,z in verified if x["service"]=="train"}
    for x in xs:
        calls=[];refs=sets.get(x["key"]);linked=bool(refs) and all(refs)
        supported.append(int(linked))
        for w in range(2 if key=="A" else 1):
            if named:word=decoded[ptr];ptr+=1
            for cur,prev,rev in CELLS:
                if named:prop=compiler(x,word,cur,rev)
                else:prop=decoded[ptr];ptr+=1
                g=assess(x,w,cur,prev,rev,prop)
                if key=="A":
                    original=route.grade(x,w^rev,cur,prop)
                    assert all(original[u]==g[u] for u in ("exact","roles","reversed","valid","other"))
                    even=(cur^prev^rev)==0
                    before,want=route.r.world(x,w^rev)
                    loc=route.ENDS
                    original_state,_=route.r.world(x,w)
                    assert all(original_state[k] in want[k0] for k,k0 in zip(loc,loc[::-1] if rev else loc))
                    assert not set(want[loc[0]])&set(want[loc[1]])
                    # Check copying in both directions. A correct answer on Even can use a different
                    # legal surface for at least one city. Keep copy literal even for such cases.
                    if g["copy"]:assert g["roles"]==int(even)
                    alias=bool(even and g["roles"] and not g["copy"])
                    if alias:
                        actual=route.decode(prop,cur)[1]
                        assert all(actual[k] in want[k] for k in loc)
                        assert any(actual[k]!=before[k] and len(want[k])>1 for k in loc)
                    g["alias"]=int(alias)
                if linked:
                    lookup=route.lookup(engine,x,w^rev,cur,prop,refs)
                    assert sum(lookup[k] for k in ("result","wrong","empty","rejected"))==1
                    assert lookup["opposite"]<=lookup["wrong"]
                    g.update(lookup)
                else:g.update({k:0 for k in rail.EXEC})
                calls.append(g)
        if named:
            for r in range(2 if key=="A" else 1):
                for k in ("exact","reversed","roles","other","valid"):
                    assert len({t[k] for t in calls[8*r:8*r+8]})==1
        runs.append(calls)
    assert ptr==len(raw)
    assert sum(supported)==(154 if key=="A" else 0)
    scores={k:[[j[k] for j in seq] for seq in runs] for k in runs[0][0]}
    return dict(grades=scores,linked=supported,outputs=hx(raw),tokens=sum(map(len,raw)))
def grade(tk,task,raw,named=False):
    engine=route.q.Catalog()
    return {key:series(tk,task[key],seqs,key,engine,named) for key,seqs in raw.items()}
def verify(job,m,s,a):
    task,src,sig=context(m,s,a)
    folder=c.folder(1063,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==rail.assets(folder,"Parent")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ids,design=encode(tk,task)
    assert design==z["design"]
    raw=read(folder/"generations.json")
    assert raw.keys()==ids.keys() and all(len(t)==len(ids[k]) for k,t in raw.items())
    table=grade(tk,task,raw)
    print(m,s,stats(table),"aliases",sum(map(sum,table["A"]["grades"]["alias"])),flush=True)
    dst=c.dest(1063,m,s,a)
    if (dst/"checked.json").exists():
        rec=read(dst/"checked.json")
        assert rec["gpu"]==job and sha(dst/"summary.json")==rec["summary"] and rec["sealed"]==sha(folder/"sealed.json")
        assert not any(map(sum,table["A"]["grades"].pop("alias")))
        assert read(dst/"summary.json")["panels"]==table
        print("Prior certification retained, exact agreement.",flush=True)
        return
    c.certify(folder,dst,dict(model=m,seed=s,arm=a,panels=table,design=design,
              seconds=z["seconds"],peak=z["peak"]),job,extra={"validator":c.pins([ROOTFILE,NOTE])})
if __name__=="__main__":verify(*sys.argv[1:])

