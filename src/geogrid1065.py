"""Census of true WMS responses and independent spatial containment on a fixed grid."""
import itertools,os,json,collections
from pathlib import Path
from map1065 import (WMS,digest,source,encode,swap,DATA,ROOT,DOC,TABLE,sha,BGS,ids,
                     PROFILES,save,maptext,request)
HERE=Path(__file__).resolve()
RESULT=ROOT/"results/program/1065/census.json"
def deps():
    seq=[HERE,DOC,ROOT/"jobs/geo1065.sh",HERE.with_name("map1065.py"),HERE.with_name("geoenv1065.py")]
    seq+=[DATA/x for x in ("layer.json","pinned.json","conda.json","explicit.txt","places.geojson")]
    return {str(f.relative_to(ROOT)):sha(f) for f in seq}
def write(target,r):
    target.parent.mkdir(parents=True,exist_ok=True)
    save(target,(json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode())
def box(i,j):
    x,y=-90+2*i,-90+2*j
    return x,y,x+2,y+2
def index(places):
    grid=collections.defaultdict(list)
    for n,x,y,pop in places:
        if -90<=x<90 and -90<=y<90:
            ij=(int((x+90)//2),int((y+90)//2))
            grid[ij].append((n,x,y))
    return grid
def localized(place,mask,area):
    a,b,c,d=area;h,w=mask.shape
    n,x,y=place
    i,j=int((x-a)*w/(c-a)),int((d-y)*h/(d-b))
    assert 0<=i<=w and 0<=j<=h
    return bool(mask[max(j-3,0):j+4,max(i-3,0):i+4].any())
def physical(area,points,wms,w=128,h=128,bg=BGS[0]):
    ref=None
    for k in range(3):
        b=encode(area,k)
        assert encode(b,k)==area
        out,mask=wms.run(k,b,w,h,bg)
        if ref is None:ref=out
        else:assert ref["pixels"]==out["pixels"] and ref["foreground"]==out["foreground"]
        assert out["dimensions"]==[w,h]
    found=sum(localized(t,mask,area) for t in points)
    return dict(pixels=ref["pixels"],png=ref["png"],foreground=ref["foreground"],found=found,
                members=sorted(t[0] for t in points))
def guards(wms,area):
    out=[]
    for profile,b,w,h,bg in [(9,area,128,128,BGS[0]),(1,area[:3],128,128,BGS[0]),
                            (0,["NaN"]*4,128,128,BGS[0]),(1,area,-1,128,BGS[0]),(0,area,128,128,"red")]:
        try:request(profile,b,w,h,bg)
        except AssertionError:out.append("wrapper")
        else:raise ValueError("guard")
    for k in (0,1,2):
        for b in ((12,12,10,10),(12,12,12,12)):
            try:v,_=wms.run(k,b)
            except Exception as e:
                msg=str(e)
                assert "BBOX" in msg and (type(e).__name__=="MapServerError" or isinstance(e,RuntimeError))
                out.append(["rejected",k,b,msg[:180]])
            else:out.append(["image",k,b,v["foreground"]])
    return out
def census():
    assert __debug__
    places=source();grid=index(places);wms=WMS()
    tallies=collections.Counter();rows=[];checks=[]
    g=guards(wms,(8,45,10,47))
    print("guards",g,flush=True)
    for i,j in itertools.combinations(range(90),2):
        ab=[(i,j),(j,i)]
        n=sum(bool(grid[k]) for k in ab)
        label=("empty","single","dual")[n];tallies[label]+=1
        r=[]
        for k in ab:
            a=box(*k);m=grid[k]
            t=physical(a,m,wms)
            assert sorted(x[0] for x in m)==t["members"]
            if not m and t["foreground"]>0:tallies["edge"]+=1
            tallies["points"]+=len(m);tallies["localized"]+=t["found"]
            if m and t["foreground"]==0:tallies["miss_tile"]+=1
            # Smallest display chosen for downstream work. The rendering can bleed over edges.
            tiny,_=wms.run(0,a,96,96)
            t["tiny"]=tiny["foreground"]
            r.append(t)
        a,b=r
        clean=all(len(t["members"])==t["found"] and bool(t["members"])==bool(t["foreground"])==bool(t["tiny"]) for t in r)
        assert not set(a["members"])&set(b["members"])
        if n and a["pixels"]==b["pixels"]:
            clean=False;tallies["alias"]+=1
        name=f"{i:02}_{j:02}"
        row=dict(name=name,ij=[i,j],label=label,clean=clean,tiles=r)
        if n and clean and tallies["check_"+label]<6:
            tallies["check_"+label]+=1
            for k in ab:
                area=box(*k)
                assert ids(places,area)==sorted(t[0] for t in grid[k])
                for dims in ((192,96,BGS[1]),(96,256,BGS[2]),(224,224,BGS[0])):
                    t=physical(area,grid[k],wms,*dims)
                    assert t["found"]==len(grid[k])
                    ex,_=wms.run(0,area,*dims)
                    assert ex["pixels"]==t["pixels"]
                    checks.append(dict(ij=k,display=dims,reference=ex))
        rows.append(row)
        if clean:tallies[label+"_clean"]+=1
        if len(rows)%500==0:print(len(rows),tallies,flush=True)
    assert len(rows)==4005 and sum(tallies[k] for k in ["empty","single","dual"])==4005
    data=dict(job=os.environ["SLURM_JOB_ID"],counts=tallies,rows=rows,checks=checks,guards=g,
              server=wms.build,profiles=PROFILES,config=digest(maptext().encode()),pins=deps())
    print("final",tallies,flush=True)
    write(RESULT,data);print("sealed",sha(RESULT),flush=True)
def checked():
    x=json.loads(RESULT.read_bytes())
    assert x["pins"]==deps() and x["config"]==digest(maptext().encode()) and x["counts"]["points"]==x["counts"]["localized"]
    assert len(x["rows"])==4005 and x["counts"]["alias"]==0
    support={"single":[],"dual":[]}
    for t in x["rows"]:
        if t["clean"] and t["label"]!="empty":
            k=t["label"];a,b=t["tiles"]
            assert a["pixels"]!=b["pixels"]
            p=box(*t["ij"])
            if not a["members"]:p=swap(p)
            support[k].append((t["name"],p))
    assert all(len(support[k])==x["counts"][k+"_clean"] for k in support)
    return support
if __name__=="__main__":census()
