"""Construct multiple bright, disjoint river views with unambiguous off-diagonal controls."""
import sys,os,math,collections,itertools
from pathlib import Path
import river1130 as r
from river1130 import ROOT,d,sha,read
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1130_segments.md"
OUT=ROOT/"results/program/1130/segments.json"
def pins():
    assert sha(r.OUT)=="4924f17442b5e1642fbbf70bd1ba6f6e03ba067b6619e078e49c0a5373a9f5d9"
    return {**r.pins(),**{str(p.relative_to(ROOT)):sha(p) for p in [DOC,HERE,r.OUT]}}
def size(key,i):
    span=lambda k:(1600+int(key[k:k+8],16)%2401)/10000
    return span(8*i)
def box(x,y,h):
    a,b=size(h,0),size(h,1)
    lo=lambda t:math.floor(t*1e4)/1e4
    hi=lambda t:math.ceil(t*1e4)/1e4
    return lo(x-a),lo(y-b),hi(x+a),hi(y+b)
def tiles(v):
    a,b,c,e=v
    return itertools.product(range(math.floor(a),math.floor(c)+1),range(math.floor(b),math.floor(e)+1))
def blocks():
    rows=collections.defaultdict(list)
    def add(v):
        for k in tiles(v):rows[k].append(v)
    def hit(v):
        return any(r.overlap(v,t) for k in tiles(v) for t in rows[k])
    return add,hit
def fixed():
    add,hit=blocks()
    for v in r.excluded():add(v)
    for t in read(r.OUT)["task"]["Dual"]:
        for w in range(2):add(d.area(t,w))
    return hit
def data():
    entries=[];idx=collections.defaultdict(list)
    features=r.sh.features()
    for i,f in enumerate(features):
        for j,line in enumerate(f["geometry"]["coordinates"]):
            for k,(x,y) in enumerate(line):
                if max(abs(x),abs(y))>90:continue
                h=d.hx([1130,"vertex",i,j,k])
                row=(h,i,j,k,x,y);entries.append(row)
                idx[math.floor(x),math.floor(y)].append(row)
    entries.sort()
    return features,entries,idx
def inside(idx,u):
    a,b,c,e=u
    return next((t for k in tiles(u) for t in idx[k] if a+.02<t[4]<c-.02 and b+.02<t[5]<e-.02),None)
def select(row,idx,hit,prior):
    h,i,j,k,x,y=row
    v=box(x,y,h);u=d.swap(v)
    if max(map(abs,v))>90 or any(t==int(t) for t in v) or size(h,0)==size(h,1):return "range",None
    if r.overlap(v,u):return "self",None
    if hit(v) or hit(u):return "previous",None
    if prior(v) or prior(u):return "overlap",None
    partner=inside(idx,u)
    if not partner:return "no_partner",None
    return v,partner
def build():
    registered=pins();s=r.server();hit=fixed();add,prior=blocks()
    features,entries,idx=data();counts=collections.Counter()
    taken=[];ids=[];ref={};names=[];matched=[]
    print("candidates",len(entries),flush=True)
    for row in entries:
        v,p=select(row,idx,hit,prior)
        if p is None:
            counts[v]+=1
            continue
        x=d.item("segment"+row[0][:16],v,len(taken)%4,True)
        frames=r.one(s,x)
        if frames is None:
            counts["pixel"]+=1
            continue
        ref[x["key"]]=frames;add(v);add(d.swap(v));taken.append(x);ids.append(row);matched.append(p)
        names.append([features[t[1]]["properties"].get("name") for t in [row,p]])
        if len(taken)==128:break
    while len(taken)%4:
        ref.pop(taken.pop()["key"]);ids.pop();names.pop();matched.pop();counts["rounding"]+=1
    print("pairs",len(taken),counts,flush=True)
    print("features",len({t[1] for t in ids+matched}),"names",len({n for a in names for n in a if n}),flush=True)
    assert len(taken)>=4 and pins()==registered
    d.g.write(OUT,dict(job=os.environ["SLURM_JOB_ID"],pins=registered,indices=ids,partners=matched,names=names,
              task={"Dual":taken},refs=ref,server=s.build,config=d.hx(r.config()),exclusions=counts,n=len(entries)))
    print("sealed",sha(OUT),flush=True)
def checked():
    z=read(OUT);assert z["pins"]==pins() and z["config"]==d.hx(r.config())
    task=z["task"];xs=task["Dual"];ids=z["indices"];refs=z["refs"]
    assert 4<=len(xs)==len(ids)==len(refs)<=128 and len(xs)%4==0
    assert ids==sorted(ids) and len(set(t[0] for t in ids))==len(ids)
    features=r.sh.features();hit=fixed();add,prior=blocks()
    for j,(x,row,p,names) in enumerate(zip(xs,ids,z["partners"],z["names"],strict=True)):
        for (h,f,i,k,a,b),name in zip((row,p),names,strict=True):
            assert [a,b]==features[f]["geometry"]["coordinates"][i][k] and h==d.hx([1130,"vertex",f,i,k])
            assert features[f]["properties"].get("name")==name
        v=box(*row[4:],row[0]);u=d.swap(v)
        assert size(row[0],0)!=size(row[0],1)
        assert max(map(abs,v))<=90 and all(t!=int(t) for t in v)
        assert not r.overlap(v,u) and not hit(v) and not hit(u) and not prior(v) and not prior(u)
        assert u[0]+.02<p[4]<u[2]-.02 and u[1]+.02<p[5]<u[3]-.02
        assert x==d.item("segment"+row[0][:16],v,j%4,True)
        d.identity(x);add(v);add(u)
    return task,refs
def test():
    z=read(OUT);task,ref=checked()
    features,entries,idx=data();hit=fixed();add,prior=blocks()
    assert len(entries)==z["n"]
    s=r.server();n=0
    for row in entries:
        v,p=select(row,idx,hit,prior)
        if p is None:continue
        x=d.item("segment"+row[0][:16],v,n%4,True)
        frames=r.one(s,x)
        if frames is None:continue
        assert x==task["Dual"][n] and list(p)==z["partners"][n] and frames==ref[x["key"]]
        add(v);add(d.swap(v));n+=1
        if n==len(task["Dual"]):break
    assert n==len(task["Dual"])
    r.checked=checked
    r.test()
    print("verified",sha(OUT),flush=True)
if __name__=="__main__":{"build":build,"test":test}[sys.argv[1]]()
