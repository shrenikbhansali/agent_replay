"""Count literal demonstration swaps available on a single accepted view of each request."""
import os,sys,sqlite3,itertools
from pathlib import Path
from collections import Counter,defaultdict
import cxstats as st
import filter1000 as f
from filter1000 import hx,p,c,ROOT
DOC=ROOT/"notes/1029_pre.md"
SOURCES=("One","Aligned","Lag")
RULES=("Block","Slot","Any")
def pick(x,s,src):
    assert src in SOURCES
    if src=="One":return f.chosen(x,s,src)[0]
    menu=int(hx(["1029client",str(s),x["dialogue"]])[:8],16)%2
    lag=src=="Lag" and int(hx(["1029lag",str(s),x["dialogue"]])[:8],16)%4==0
    return 2*menu+(menu^int(lag))

def layout(b,s,src):
    rows=[]
    for i,x in enumerate(b["wave1"]):
        j=pick(x,s,src)
        archive=tuple(d["key"] for d in p.retrieval(b,x,4))
        assert len(set(archive))==2
        rows.append(dict(key=x["key"],dialogue=x["dialogue"],idx=4*i+j,menu=j//2,lang=j%2,docs=archive))
    assert len({r["key"] for r in rows})==len(rows)==733
    return rows
def pairs(rows,s,rule,aligned=True):
    assert rule in RULES
    choices=defaultdict(lambda:[[],[]])
    for i,x in enumerate(rows):
        if (x["menu"]==x["lang"])!=aligned:continue
        if rule=="Block":
            choices[x["docs"]][x["lang"]].append((i,0))
        else:
            for j,d in enumerate(x["docs"]):
                key=(j,d) if rule=="Slot" else d
                choices[key][x["lang"]].append((i,j))
    table={};edges=[]
    for name,(a,b) in sorted(choices.items()):
        for v in (a,b):
            v.sort(key=lambda z:hx(["1029pair",str(s),rows[z[0]]["key"],z[1]]))
        for (i,j),(r,k) in zip(a,b):
            assert rows[i]["menu"]!=rows[r]["menu"] and rows[i]["lang"]!=rows[r]["lang"]
            edges.append((i,r))
            for offset in range(2 if rule=="Block" else 1):
                src=(i,j+offset);dst=(r,k+offset)
                assert src not in table and dst not in table
                assert rows[i]["docs"][j+offset]==rows[r]["docs"][k+offset]
                table[src]=dst;table[dst]=src
    assert all(k==table[v] for k,v in table.items())
    counts=Counter(sum((i,j) in table for j in range(2)) for i in range(len(rows)))
    assert counts[1]+2*counts[2]==len(table)
    return table,dict(changed=len(table),pairs=len(edges),once=counts[1],twice=counts[2],
                   items=len(rows)-counts[0],different_dialogues=sum(rows[i]["dialogue"]!=rows[r]["dialogue"] for i,r in edges),
                   receipt=hx(sorted(table.items())))
def census(rows,y,s):
    assert len(rows)==len(y) and set(y)<={0,1}
    z=[x for x,ok in zip(rows,y,strict=True) if ok]
    tally=lambda xs:[sum(2*x["menu"]+x["lang"]==t for x in xs) for t in range(4)]
    result=dict(attempts=tally(rows),accepted=tally(z),total=len(z),
                coverage=len({x["dialogue"] for x in z}),offers=hx(rows),stream=hx(z),outcomes=hx(y))
    for k in RULES:
        for align in (True,False):
            _,cost=pairs(z,s,k,align)
            result[k+("" if align else "Reverse")]=cost
    return result
def main(tag,ms,ss="94301"):
    models=ms.split(",");seeds=ss.split(",")
    src=c.pins([Path(__file__),DOC,Path(st.__file__),Path(f.__file__),Path(p.__file__),p.data.OUT/"checked.json"])
    assert all(len(x)==len(set(x)) for x in (models,seeds))
    results={}
    for m,s in itertools.product(models,seeds):
        tables=st.check(1000,m,s,"Grid",src)["tables"]
        b=p.benchmark(s);data=results[m+"_"+s]={}
        for source in SOURCES:
            proposals=layout(b,s,source)
            y=[tables["Four"]["grades"][x["idx"]//4][x["idx"]%4] for x in proposals]
            if source=="One":assert y==[sum(q) for q in tables["One"]["grades"]]
            out=data[source]=census(proposals,y,s)
            print(m,s,source,out["attempts"],out["accepted"],out["total"],
                {q:[out[q][j] for j in ("items","twice","changed")] for q in RULES},flush=True)
    st.export(st.RESULTS/"1029"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,results=results))
if __name__=="__main__":main(*sys.argv[1:])
