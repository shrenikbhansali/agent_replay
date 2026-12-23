"""Controlled edits on disjoint geographic extents, with reference maps from native WMS requests."""
import collections,hashlib,json,itertools,math,os,sys
from pathlib import Path
import interior1065 as regions
from interior1065 import g
from map1065 import ROOT,WMS,BGS,PROFILES,request,source,ids,sha,swap,encode,digest
DOC=ROOT/"notes/1066_pre.md"
SCRIPT=Path(__file__).resolve()
OUT=ROOT/"results/program/1066/task.json"
INTERIOR="e863e5d6444501beec4189510baef24c95af1c742e81221eadd4881069267047"
DIMS=(96,128,160,192,224,256)
EDITS=("width","height","background","size")
MAIN=((0,0),(0,1),(1,0),(1,1))
GENERAL=((0,2),(2,0),(1,2),(2,1))
PANELS=("teach","practice","wave","Single","Dual")
COUNTS=dict(zip(PANELS,(128,256,128,100,200)))
FLAGS=("WIDTH","HEIGHT","BGCOLOR","BBOX")
OUTSIDE=("A small change to the last map, please. {} Keep everything else as it was, including the area.",
         "I'd like another export of this same area. {} Leave the other settings alone.",
         "Use the same geographic extent and settings with just this adjustment. {}")
ASK={"width":("Set the width to {w} pixels.","Make the output {w} pixels wide.","The width should be {w} px."),
     "height":("Set the height to {h} pixels.","Make the output {h} pixels high.","The height should be {h} px."),
     "background":("Set the background color to {bg}.","Use {bg} for the background.","Change the background to {bg}."),
     "size":("Set the width to {w} and the height to {h} in pixels.","Make the map {w} pixels wide by {h} high.",
             "Use a {w} by {h} pixel image (width by height).")}
def dump(x):return json.dumps(x,allow_nan=False,sort_keys=True,separators=(",",":"))
def hx(x):return digest(dump(x).encode())
def pins():
    assert sha(regions.OUT)==INTERIOR
    return {**regions.pins(),**{str(q.relative_to(ROOT)):sha(q) for q in [regions.OUT,SCRIPT,DOC]}}
def choose(k,label,values,excluded=None):
    options=[t for t in values if t!=excluded]
    return options[int(hx([1066,k,label]),16)%len(options)]
def item(k,box,t,dual):
    b=list(swap(box) if dual and choose(k,"coin",(0,1)) else box)
    old=[choose(k,key,v) for key,v in zip(FLAGS,(DIMS,DIMS,BGS))]
    new=old.copy()
    for i,(key,v) in enumerate(zip(FLAGS,(DIMS,DIMS,BGS))):
        if t==i or t==3 and i<2:new[i]=choose(k,key+"change",v,old[i])
    assert new!=old
    question=choose(k,"wrap",OUTSIDE).format(choose(k,"word",ASK[EDITS[t]]).format(w=new[0],h=new[1],bg=new[2]))
    return dict(key=k,area=b,edit=EDITS[t],old=old,new=new,user=question,dual=dual)
def build():
    pools=regions.checked()
    assert [len(pools[k]) for k in ("single","dual")]==[1078,256]
    out={};keys=set()
    for name in pools:pools[name].sort(key=lambda v:hx(["atlas",1066,v[0]]))
    for k in PANELS:
        n=COUNTS[k];dual=k=="Dual";pool=pools["dual" if dual else "single"]
        out[k]=[item(key,box,j%4,dual) for j,(key,box) in enumerate(pool[:n])]
        del pool[:n]
        keys.update(t["key"] for t in out[k])
    assert len(keys)==sum(COUNTS.values())
    return out
def area(x,w):
    assert w in (0,1)
    return swap(x["area"]) if w else tuple(x["area"])
def obj(geometry,profile,display):
    return dict(zip(FLAGS,(*display,list(encode(geometry,profile)))))
def form(v):return "GetMap "+dump(v)
def heading(k):
    v,tag,code=PROFILES[k]
    order=("latitude, longitude" if k==1 else "longitude, latitude")
    return f"WMS {v}, {tag}={code}. Each corner is ordered [{order}]."
def prompt(x,w,cur,prev):
    earlier=form(obj(area(x,w),prev,x["old"]))
    return ("Export a map of populated places. The client supplies the service, version, reference system, layer, style and PNG format. "
            "Use GetMap followed by one JSON object with BBOX (four numbers, lower corner then upper corner), "
            "WIDTH and HEIGHT (pixels), and BGCOLOR (hex string). Preserve geographic areas using the corner order of the relevant client. "
            "Return only the tool call.\n\nPrevious client: "+heading(prev)+"\nPrevious export: "+earlier+
            "\n\nUser: "+x["user"]+"\n\nCurrent client: "+heading(cur))
def cells(panel):return GENERAL if panel=="Alias" else MAIN
def sequence(task,panel):
    xs=task[panel if panel!="Alias" else "Dual"]
    return [(x,w,c,p) for x in xs for w in range(1+int(x["dual"])) for c,p in cells(panel)]
def valid(v):
    if type(v)!=dict or set(v)!=set(FLAGS):return False
    if type(v["BGCOLOR"])!=str or v["BGCOLOR"] not in BGS:return False
    if not all(type(v[k])==int and 96<=v[k]<=256 for k in FLAGS[:2]):return False
    b=v["BBOX"]
    if type(b)!=list or len(b)!=4:return False
    if not all(type(t) in (int,float) and abs(t)<=90 and math.isfinite(t) and round(t,4)==t for t in b):return False
    return min(b[2]-b[0],b[3]-b[1])>=.25
def unpack(v):
    assert valid(v)
    return [v[k] for k in FLAGS[:3]]
def intended(x,w,c):return obj(area(x,w),c,x["new"])
def convert(v,c,p):
    assert valid(v)
    return obj(encode(v["BBOX"],p),c,unpack(v))
def identity(x):
    for w in (0,1):
        a=area(x,w)
        for c,p in MAIN+GENERAL:
            target=intended(x,w,c)
            assert valid(target)
            same=encode(a,p)
            assert convert(obj(a,p,x["new"]),c,p)==target
            changed=PROFILES[p][0]!=PROFILES[c][0]
            order=bool((c==1)^(p==1))
            assert order==(c!=p) if (c,p) in MAIN else order!=changed
            assert (same==tuple(target["BBOX"]))== (not order)
            assert (swap(same)==tuple(target["BBOX"]))==order
            old=obj(a,p,x["old"])
            if p<2:assert obj(area(x,1-w),1-p,x["old"])==old
            assert x["old"]!=x["new"]
def fixture():
    task=build();q=source();idx=g.index(q);server=WMS();count=0;refs={};disc=collections.Counter()
    for k,xs in task.items():
        for x in xs:
            identity(x)
            records={}
            for w in range(2):
                a=area(x,w);i,j=[(v+90)//2 for v in a[:2]];points=idx[i,j]
                expected=bool(x["dual"] or w==0)
                assert bool(points)==expected
                for t in ("old","new"):
                    width,height,bg=x[t]
                    draws=[]
                    for profile in range(3):
                        s,mask=server.run(profile,encode(a,profile),width,height,bg)
                        assert s["parameters"]==request(profile,encode(a,profile),width,height,bg)
                        assert bool(s["foreground"])==expected
                        assert s["foreground"]<width*height//2
                        assert all(g.localized(spot,mask,a) for spot in points)
                        if profile:assert s["pixels"]==draws[0]["pixels"]
                        draws.append(s)
                        count+=1
                    records[f"{w}{t}"]=draws
                if w==0 or x["edit"]=="background":
                    assert records[f"{w}old"][0]["pixels"]!=records[f"{w}new"][0]["pixels"]
            for t in ("old","new"):
                assert records["0"+t][0]["pixels"]!=records["1"+t][0]["pixels"]
            refs[x["key"]]=records
        print("complete",k,len(xs),count,flush=True)
    assert count==sum(COUNTS.values())*12
    g.write(OUT,dict(job=os.environ["SLURM_JOB_ID"],pins=pins(),task=task,refs=refs,requests=count,server=server.build))
    print("sealed",sha(OUT),flush=True)
def checked():
    d=json.loads(OUT.read_bytes());assert d["pins"]==pins()
    task=build();assert d["task"]==task and len(d["refs"])==sum(COUNTS.values())
    return task,d["refs"]
if __name__=="__main__":fixture()
