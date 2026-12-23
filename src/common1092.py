"""Exact overlap of two teachers on a set of actually verified calls."""
import sys,os,sqlite3,itertools
from collections import Counter
from pathlib import Path
import teachers1092 as t
from teachers1092 import w,stem,c,d,ROOT,read,sha,hx,SEED,ARM
import report1072 as b
from report1072 import st
HERE=Path(__file__).resolve()
PRIMARY=("o37","ms24")
MATCH=((0,3),(1,2))
def load(m,src):
    f,folder,dest,sig=t.context(m,SEED,ARM)
    src.update(sig["files"])
    z=b.load(1092,m,SEED,ARM,src,worker=t)
    cert=read(c.dest(1092,m,SEED,ARM)/"checked.json")
    out=c.folder(1092,m,SEED,ARM,cert["gpu"])
    assert read(out/"sealed.json")["sig"]==sig
    receipts=read(out/("executed_"+cert["cpu"]+".json"))
    rows=t.grid(f);tab=z["panels"]["grid"]["Direct"]
    approve=tab["grades"]["approved"]
    strings=z["text"];keys=tab["transactions"]
    assert z["design"]["grid"]["prompts"]==hx([d.prompt(*r) for r in rows])
    assert len(approve)==len(keys)==len(strings)==len(rows)
    for key,v,line,row in zip(keys,approve,strings,rows,strict=True):
        assert (line is not None)==(key==d.intended(*row))==bool(v)
        if not v:continue
        assert receipts[key]==f["records"][key]
        op,fields=w.parse(dict(text=line,stopped=True,special=False))
        assert receipts[key]["operation"]==op and receipts[key]["parameters"]==fields
        assert d.form(op,fields)==d.truth(*row)
    return f,dict(model=m,gpu=z["gpu"] if "gpu" in z else cert["gpu"],match=z["match"],seconds=z["seconds"],calls=z["calls"],
                  approve=approve,keys=keys,strings=strings,design=z["design"])
def options(row):
    return [j for j,ids in enumerate(MATCH) if all(row[i] for i in ids)]
def choose(key,left,right):
    u,v=options(left),options(right)
    if not u or not v:return None
    joint=sorted(set(u)&set(v))
    if joint:
        x=joint[int(hx(["1092 tie",key]),16)%len(joint)]
        return x,x
    assert len(u)==len(v)==1 and u!=v
    return u[0],v[0]
def certify():
    for left,right in itertools.product(itertools.product([0,1],repeat=4),repeat=2):
        sel=choose("unit",left,right)
        valid=[(i,j) for i in (0,1) for j in (0,1) if all(left[x] for x in MATCH[i]) and all(right[x] for x in MATCH[j])]
        if not valid:assert sel is None
        else:assert sel in valid and int(sel[0]!=sel[1])==min(int(i!=j) for i,j in valid)
def compare(f,left,right):
    certify()
    rows=t.grid(f)
    result=[];stats={};tables={}
    for op in d.OPERATIONS[:2]:
        ct=Counter();cells=Counter()
        for i in range(0,len(rows),4):
            x,j,k,*_=rows[i]
            if x["op"]!=op:continue
            assert j==0
            group=rows[i:i+4]
            assert group==[(x,0,k,cur,prev,0) for cur,prev in d.PROFILES]
            key=hx([op,x["key"],k])
            a,b0=[z["approve"][i:i+4] for z in (left,right)]
            ct["requests"]+=1
            cells["".join(map(str,a))+"_"+"".join(map(str,b0))]+=1
            for lab,m in zip(("left","right"),(a,b0)):
                ct[lab+"_all"]+=sum(m)
                ct[lab+"_match"]+=m[0]+m[3]
                ct[lab+"_cross"]+=m[1]+m[2]
                ct[lab+"_complete"]+=int(bool(options(m)))
            pair=choose(key,a,b0)
            if pair is None:
                ct["omitted"]+=1
                continue
            u,v=pair;ct["kept"]+=1
            ct["pick"+str(u)+str(v)]+=1
            strict=u!=v and sum(a)==sum(b0)==2
            same=True;targets=[];traces=[]
            for current,(p,r) in enumerate(zip(MATCH[u],MATCH[v],strict=True)):
                k1=left["keys"][i+p];k2=right["keys"][i+r]
                assert p//2==r//2==current
                assert k1 and k1==k2==d.intended(*group[p])==d.intended(*group[r])
                assert a[p] and b0[r]
                assert f["records"][k1]["client"]==current
                first=left["strings"][i+p];second=right["strings"][i+r]
                assert first and second
                ct["literal_answers"]+=int(first==second)
                if first!=second:same=False
                val=f["records"][k1]
                targets.append(d.form(val["operation"],val["parameters"]))
                traces.append([k1,hx(first),hx(second)])
            assert len(set(targets))==2
            ct["literal_requests"]+=int(same)
            ct["changed"]+=int(u!=v)
            ct["strict"]+=int(strict)
            ct["strict01"]+=int(strict and u==0)
            ct["literal_changed"]+=int(same and u!=v)
            result.append(dict(op=op,key=key,object=x["key"],idx=i,choice=[u,v],strict=strict,
                  literal=same,targets=targets,traces=traces))
        assert ct["kept"]+ct["omitted"]==ct["requests"]==512
        assert ct["pick01"]+ct["pick10"]==ct["changed"]
        assert sum(cells.values())==ct["requests"]
        ct["objects_kept"]=len(set(r["object"] for r in result if r["op"]==op))
        stats[op]=dict(ct);tables[op]=dict(cells)
    assert len(result)==len(set(r["key"] for r in result))==sum(x["kept"] for x in stats.values())
    return result,dict(stats=stats,tables=tables,records=hx(result),teachers=[z["model"] for z in (left,right)])
def obtain(names=PRIMARY):
    assert len(names)==len(set(names))==2
    src={**b.pins(),**c.pins([HERE,t.DOC,t.HERE,stem.HERE,stem.DOC])}
    logs=[]
    for m in names:
        f,z=load(m,src);logs.append(z)
    records,counts=compare(f,*logs)
    return f,records,counts,{v["model"]:{k:y for k,y in v.items() if k not in ("approve","strings","keys")} for v in logs},src
def main(tag,a="o37",other="ms24"):
    f,records,counts,meta,src=obtain((a,other))
    st.export(st.RESULTS/"1092"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,
          counts=counts,logs=meta,records=records))
    print(counts["stats"],flush=True)
if __name__=="__main__":main(*sys.argv[1:])
