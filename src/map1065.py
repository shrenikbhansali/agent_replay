"""Isolated MapServer Web Map Service with a pinned layer of Natural Earth places."""
import json,subprocess,io,hashlib,os,sys,itertools,math
from pathlib import Path
from collections import Counter
from geoenv1065 import ROOT,DOC,DATA,LOCAL,ENV,sha,save,obj
TABLE=DATA/"points"
PROFILES=(("1.1.1","SRS","EPSG:4326"),("1.3.0","CRS","EPSG:4326"),("1.3.0","CRS","CRS:84"))
BGS=("0xFFFFFF","0xFFF4DC","0xDCEEFF")
def source():
    record=json.loads((DATA/"pinned.json").read_bytes())
    assert sha(LOCAL)==record["sha256"] and record["protocol"]==sha(DOC)
    features=json.loads(LOCAL.read_text())["features"]
    assert len(features)==record["features"]==7342
    places=[(int(t["properties"]["ne_id"]),*t["geometry"]["coordinates"],int(t["properties"]["pop_max"])) for t in features]
    assert all(-180<=x<=180 and -90<=y<=90 for _,x,y,_ in places)
    assert len({t[0] for t in places})==len(places)
    return places
def convert():
    source()
    TABLE.mkdir(exist_ok=True)
    target=TABLE/"places.shp"
    if not target.exists():
        subprocess.run([str(ENV/"bin/ogr2ogr"),"-f","ESRI Shapefile","-nln","places","-select","ne_id,pop_max",
                "-lco","SPATIAL_INDEX=YES",str(target),str(LOCAL)],check=True)
    files=sorted(TABLE.glob("places.*"))
    assert {".shp",".shx",".dbf",".prj"}<={v.suffix for v in files}
    save(DATA/"layer.json",obj({t.name:sha(t) for t in files}))
def maptext():
    for name,h in json.loads((DATA/"layer.json").read_bytes()).items():
        assert sha(TABLE/name)==h
    return f"""MAP
 NAME "Atlas"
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
    "wms_title" "Atlas"
    "wms_enable_request" "GetMap"
    "wms_srs" "EPSG:4326 CRS:84"
    "wms_onlineresource" "http://example.invalid/"
  END
 END
 SYMBOL
  NAME "dot"
  TYPE ELLIPSE
  POINTS 1 1 END
  FILLED TRUE
 END
 LAYER
  NAME "places"
  METADATA
    "wms_title" "Natural Earth populated places"
    "wms_srs" "EPSG:4326 CRS:84"
  END
  TYPE POINT
  STATUS OFF
  DATA "{TABLE}/places.shp"
  PROJECTION
   "init=epsg:4326"
  END
  CLASS
   STYLE
    SYMBOL "dot"
    SIZE 3
    COLOR 15 49 112
   END
  END
 END
END"""
def swap(x):
    a,b,c,d=x
    return b,a,d,c
def encode(x,k):return swap(x) if k==1 else tuple(x)
def numeric(v):
    assert type(v) in (int,float) and math.isfinite(v) and abs(v)<=180
    return str(v)
def request(profile,ordered,w=128,h=128,bg=BGS[0]):
    assert type(profile)==int and 0<=profile<len(PROFILES)
    assert all(type(n)==int and 64<=n<=384 for n in (w,h))
    assert bg in BGS and len(ordered)==4
    assert all(type(x) in (int,float) and math.isfinite(x) and abs(x)<=180 for x in ordered)
    version,ref,crs=PROFILES[profile]
    return dict(SERVICE="WMS",VERSION=version,REQUEST="GetMap",LAYERS="places",STYLES="",
                FORMAT="image/png",WIDTH=str(w),HEIGHT=str(h),BGCOLOR=bg,BBOX=",".join(map(numeric,ordered)),**{ref:crs})
def digest(b):return hashlib.sha256(b).hexdigest()
class WMS:
    def __init__(self):
        import mapscript
        assert os.environ["PROJ_NETWORK"]=="OFF"
        self.ms=mapscript
        self.build=mapscript.msGetVersion()
        assert "SUPPORTS=WMS_SERVER" in self.build and "MapServer version 8.6.7" in self.build
        self.config=maptext()
        self.base=mapscript.fromstring(self.config)
    def run(self,profile,ordered,w=128,h=128,bg=BGS[0]):
        from PIL import Image
        import numpy as np
        ms=self.ms
        args=request(profile,ordered,w,h,bg)
        obj0=self.base.clone()
        query=ms.OWSRequest()
        for k,v in args.items():
            query.setParameter(k,v)
        assert query.NumParams==len(args)
        ms.msIO_installStdoutToBuffer()
        try:
            status=obj0.OWSDispatch(query)
            kind=ms.msIO_stripStdoutBufferContentType()
            buffer=bytes(ms.msIO_getStdoutBufferBytes())
        finally:ms.msIO_resetHandlers()
        if kind!="image/png" or not buffer.startswith(b"\x89PNG"):
            raise RuntimeError((status,kind,buffer[:420]))
        assert status==ms.MS_SUCCESS
        im=Image.open(io.BytesIO(buffer));assert im.size==(w,h)
        rgb=np.asarray(im.convert("RGB"))
        bg_color=np.array([int(bg[i:i+2],16) for i in (2,4,6)])
        mask=np.any(rgb!=bg_color,axis=2)
        out=dict(png=digest(buffer),pixels=digest(rgb.tobytes()),foreground=int(mask.sum()),dimensions=[w,h],
                 parameters=args,bytes=len(buffer))
        return out,mask
def ids(places,box):
    a,b,c,d=box
    return sorted(n for n,x,y,_ in places if a<=x<c and b<=y<d)
def census(places):
    out=[]
    for width in (1,2,3,4,5,6,9,10):
        n=180//width
        grid=Counter()
        for _,x,y,_ in places:
            if -90<=x<90 and -90<=y<90:
                grid[(int((x+90)//width),int((y+90)//width))]+=1
        rows=Counter(min(bool(grid[i,j])+bool(grid[j,i]),2) for i,j in itertools.combinations(range(n),2))
        out.append([width,sum(rows.values()),rows[0],rows[1],rows[2]])
    return out
def main():
    places=source()
    print("census",census(places),flush=True)
    convert();wms=WMS()
    print("build",wms.build,flush=True)
    for area in ((8,45,14,51),(-5,45,5,55),(-19,10,-12,17)):
        base=None
        for prof in (0,1,2):
            try:
                out,mask=wms.run(prof,encode(area,prof))
                print(prof,area,len(ids(places,area)),out["foreground"],out["pixels"][:14],flush=True)
                if base is None:base=out
                else:assert out["pixels"]==base["pixels"]
            except Exception as e:
                print("dispatch",prof,area,repr(e),flush=True)
                if prof!=2:raise
        for f in (0,1):
            v,_=wms.run(f,encode(area,1-f),192,96,BGS[1])
            print("changed",f,swap(area),len(ids(places,swap(area))),v["foreground"],v["pixels"][:14],flush=True)
if __name__=="__main__":main()

