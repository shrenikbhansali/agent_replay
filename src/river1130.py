"""Local, offline native WMS experiments on an independent public line layer."""
import json,math,sys,os,subprocess,collections,itertools
from pathlib import Path
import atlas1066 as d
import map1065 as raw
import serve1066 as serve
import river_shapes1130 as sh
import water1130 as water
from water1130 import ROOT,ENV,DATA,FILE,PIN,FILES,DOC,SHAPE,sha
HERE=Path(__file__).resolve()
OUT=ROOT/"results/program/1130/fixture.json"
NATIVE=raw.request
def read(p):return json.loads(p.read_bytes())
def pins():
    item=water.verified()
    assert item["sha256"]=="bb854a900ecbd3b408df46d5e16e3e0f974ba55993f9d8b5c26e855273c0905a"
    extra=[DOC,HERE,water.HERE,Path(sh.__file__),Path(serve.__file__),d.OUT,PIN,FILE,FILES]
    for name,h in read(FILES).items():
        assert (DATA/name).parent==DATA and sha(DATA/name)==h
        extra.append(DATA/name)
    return {**d.pins(),**{str(p.relative_to(ROOT)):sha(p) for p in extra}}
def config():
    return f"""MAP
 NAME "Hydrography"
 EXTENT -180 -90 180 90
 SIZE 128 128
 UNITS DD
 IMAGETYPE "png"
 IMAGECOLOR 255 255 255
 PROJECTION
    "init=epsg:4326"
 END
 WEB
  METADATA
    "wms_title" "Hydrography"
    "wms_enable_request" "GetMap"
    "wms_srs" "EPSG:4326 CRS:84"
    "wms_onlineresource" "http://example.invalid/"
  END
 END
 LAYER
  NAME "rivers"
  METADATA
    "wms_title" "Natural Earth rivers and lake centerlines"
    "wms_srs" "EPSG:4326 CRS:84"
  END
  TYPE LINE
  STATUS OFF
  DATA "{SHAPE}"
  PROJECTION
   "init=epsg:4326"
  END
  CLASS
   STYLE
    WIDTH 2
    COLOR 15 49 112
   END
  END
 END
END"""
def request(*args):
    return dict(NATIVE(*args),LAYERS="rivers")
def server():
    # This replacement is local to a dedicated mapscript subprocess.
    assert os.environ["PROJ_NETWORK"]=="OFF"
    raw.maptext=config
    raw.request=request
    return raw.WMS()
def overlap(v,w):
    return v[0]<w[2] and w[0]<v[2] and v[1]<w[3] and w[1]<v[3]
def excluded():
    task,_=d.checked()
    fixed=[d.area(x,w) for a in task.values() for x in a for w in range(2)]
    assert len(fixed)==len(set(fixed))==1624
    return fixed
def area(r):
    pts=[pt for line in r["geometry"]["coordinates"] for pt in line]
    if not pts:return None
    assert all(len(p)==2 for p in pts)
    def limits(t):
        lo=min(t);hi=max(t);m=max(.15,(hi-lo)*.1)
        return math.floor((lo-m)*1e4)/1e4,math.ceil((hi+m)*1e4)/1e4
    (a,c),(b,e)=map(limits,zip(*pts))
    return a,b,c,e
def before():
    fixed=excluded();features=sh.features();pool=[];counts=collections.Counter()
    for i in sorted(range(len(features)),key=lambda k:d.hx([1130,k])):
        v=area(features[i])
        if v is None:
            counts["no_vertices"]+=1
            continue
        u=d.swap(v)
        if max(map(abs,v))>90 or max(v[2]-v[0],v[3]-v[1])>6:counts["range"]+=1
        elif overlap(v,u):counts["self"]+=1
        elif any(overlap(v,p) or overlap(u,p) for p in fixed):counts["previous"]+=1
        else:pool.append([i,v])
    print("prior",counts,len(pool),flush=True)
    return pool,counts
def one(s,x):
    d.identity(x);records={}
    for w,t in itertools.product(range(2),("old","new")):
        results=[]
        for c in (0,1):
            a=d.obj(d.area(x,w),c,x[t]);assert d.valid(a)
            frame,_=s.run(c,a["BBOX"],*d.unpack(a))
            assert frame["parameters"]==request(c,a["BBOX"],*d.unpack(a))
            if frame["foreground"]==0:return None
            assert frame["foreground"]<math.prod(frame["dimensions"])
            if results:assert serve.equal(results[0],frame)
            results.append(frame)
        records[str(w)+t]=results
    if any(serve.equal(records["0"+k][0],records["1"+k][0]) for k in ("old","new")):return None
    assert all(not serve.equal(records[w+"old"][0],records[w+"new"][0]) for w in "01")
    return records
def build():
    registered=pins();s=server();pool,counts=before()
    taken=[];ref={};locations=[];ids=[]
    for i,v in pool:
        u=d.swap(v)
        if len(taken)==128:
            counts["overflow"]+=1
            continue
        if any(overlap(v,p) or overlap(u,p) for p in locations):
            counts["overlap"]+=1
            continue
        x=d.item("river%04d"%i,v,len(taken)%4,True)
        row=one(s,x)
        if row is None:
            counts["pixel"]+=1
            continue
        ref[x["key"]]=row;locations.extend((v,u));taken.append(x);ids.append(i)
    while len(taken)%4:
        ref.pop(taken.pop()["key"]);ids.pop();counts["rounding"]+=1
    print("pairs",len(taken),counts,flush=True)
    assert len(taken)>=4 and len(taken)+sum(counts.values())==1455
    assert pins()==registered
    d.g.write(OUT,dict(job=os.environ["SLURM_JOB_ID"],pins=registered,indices=ids,task={"Dual":taken},refs=ref,
                  server=s.build,config=d.hx(config()),exclusions=counts))
    print("sealed",sha(OUT),flush=True)
def checked():
    z=read(OUT)
    assert z["pins"]==pins() and z["config"]==d.hx(config())
    task=z["task"];xs=task["Dual"];ids=z["indices"];refs=z["refs"]
    assert len(xs)==len(ids)==len(refs)==len(set(ids)) and len(xs)%4==0
    assert len(ids)+sum(z["exclusions"].values())==1455
    assert ids==sorted(ids,key=lambda j:d.hx([1130,j]))
    features=sh.features();fixed=excluded()
    for j,(x,i) in enumerate(zip(xs,ids)):
        v=area(features[i]);u=d.swap(v)
        assert x==d.item("river%04d"%i,v,j%4,True) and not overlap(v,u)
        assert max(map(abs,v))<=90 and max(v[2]-v[0],v[3]-v[1])<=6
        assert not any(overlap(v,p) or overlap(u,p) for p in fixed)
        fixed.extend([v,u]);d.identity(x)
    return task,refs
def render(records):
    z=read(OUT);assert z["pins"]==pins()
    s=server();assert z["server"]==s.build and z["config"]==d.hx(config())
    out=[]
    for k,a in records:
        assert type(k)==int and k in (0,1) and d.valid(a)
        ans,_=s.run(k,a["BBOX"],*d.unpack(a));out.append(ans)
    return out
def dispatch(records):
    assert __debug__ and all(type(k)==int and k in (0,1) and d.valid(a) for k,a in records)
    if not records:return []
    env=dict(PROJ_NETWORK="OFF",PROJ_DATA=str(ENV/"share/proj"),GDAL_DATA=str(ENV/"share/gdal"),
          LD_LIBRARY_PATH=str(ENV/"lib"),PATH=str(ENV/"bin")+":/usr/bin:/bin",
          OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONNOUSERSITE="1",
          PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=str(ROOT/"src"),LANG="C.UTF-8",LC_ALL="C.UTF-8")
    data=subprocess.check_output([str(ENV/"bin/python"),"-B",str(HERE),"render"],input=d.dump(records).encode(),
                   env=env,cwd=ROOT,timeout=1200)
    result=json.loads(data)
    for (k,a),z in zip(records,result,strict=True):
        assert z["parameters"]==request(k,a["BBOX"],*d.unpack(a))
        assert z["dimensions"]==d.unpack(a)[:2] and 0<=z["foreground"]<=math.prod(z["dimensions"])
        assert len(z["pixels"])==len(z["png"])==64 and z["bytes"]>0
    return result
def test():
    task,refs=checked()
    probe=[[c,d.obj(d.area(x,w),c,x[t])] for x in task["Dual"] for w,t,c in itertools.product(range(2),("old","new"),range(2))]
    expected=[refs[x["key"]][str(w)+t][c] for x in task["Dual"] for w,t,c in itertools.product(range(2),("old","new"),range(2))]
    rendered=dispatch(probe)
    assert rendered==expected
    cache=dict(zip([serve.signature(*b) for b in probe],rendered,strict=True))
    assert len(cache)==len(rendered)
    for x,w,c,p in d.sequence(task,"Dual"):
        for k in (c,p):
            t=serve.scores(x,w,c,p,d.intended(x,w,k),cache,refs)
            assert t["pixel"]==t["exact"]==int(k==c) and t["other_pixel"]==int(k!=c) and t["weak"]==1
    print("passed",len(rendered),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="render":sys.stdout.write(d.dump(render(json.load(sys.stdin))))
    else:{"build":build,"test":test}[sys.argv[1]]()
