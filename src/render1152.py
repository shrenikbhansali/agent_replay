"""Re-execute the recorded map calls for a portable, offline viewer. No fresh requests."""
from pathlib import Path
import io,sys,os,json,base64,hashlib
from PIL import Image
import numpy as np
import atlas1066 as d
import map1065 as m
from geoenv1065 import ROOT
sys.path.append(str(ROOT/"paper/verified"))
from maps import capture
HERE=Path(__file__).resolve()
TARGET=ROOT/"results/program/1152"
ARMS=("Min","One","Coin")
MODELS=("o37","gr8","olmo7","olmo13","phi14","ms24","o332")
def digest(raw):return hashlib.sha256(raw).hexdigest()
def store(path,z):
    raw=json.dumps(z,allow_nan=False,separators=(",",":"),sort_keys=True).encode()
    with path.open("xb") as out:out.write(raw)
    return digest(raw)
def main():
    assert __debug__
    pins={}
    def load(p,claim=None,source=True):
        key=str(p.relative_to(ROOT));b=p.read_bytes()
        h=digest(b)
        if claim is not None:assert h==claim
        assert pins.setdefault(key,h)==h
        if source:return json.loads(b)
    for p in (HERE,ROOT/"notes/1152_pre.md",ROOT/"paper/verified/maps.py",Path(m.__file__),Path(d.__file__)):
        load(p,source=False)
    data=load(d.OUT,"91e77a7810b6e62699035fbb36ecb59297d62f5836140ae4ebb49e3c6a63b7ef")
    assert d.pins()==data["pins"]
    server=m.WMS()
    assert server.build==data["server"]
    source=load(ROOT/"results/program/1106/seven.json")
    assert tuple(source["students"])==MODELS and source["crossings"]==dict(Min=0,One=1,Coin=103)
    items=data["task"]["Dual"];assert len(items)==200
    images=[];keys={};calls=[];values={};outcomes=[]
    def image(ref,profile,box,display):
        assert m.request(profile,box,*display)==ref["parameters"]
        k=ref["png"]
        if k not in keys:
            png=capture(server,profile,box,display,ref)
            assert digest(png)==k and len(png)==ref["bytes"]
            frame=Image.open(io.BytesIO(png))
            assert list(frame.size)==ref["dimensions"]==display[:2]
            raw=frame.convert("RGB").tobytes()
            assert digest(raw)==ref["pixels"]
            keys[k]=len(images)
            images.append(base64.b64encode(png).decode("ascii"))
        return keys[k]
    # The old and target images have identical RGB content on both clients.
    examples=[]
    for x in items:
        refs=data["refs"][x["key"]];palette=[]
        for w in (0,1):
            for mode in ("old","new"):
                row=refs[str(w)+mode]
                assert row[0]["pixels"]==row[1]["pixels"] and row[0]["foreground"]>0
                palette.append(image(row[0],0,d.area(x,w),x[mode]))
        examples.append(dict(area=x["area"],edit=x["edit"],user=x["user"],old=x["old"],new=x["new"],images=palette))
    print("reference",len(images),flush=True)
    seq=d.sequence(data["task"],"Dual")
    assert len(seq)==1600
    for name in MODELS:
        histories=[]
        for arm in ARMS:
            rec=source["checks"][name]["arms"][arm]
            folder=ROOT/"results/program"/str(rec["archive"])/name/"106601"/rec["arm"]
            def known(p):return load(p,source["pins"][str(p.relative_to(ROOT))])
            proof=known(folder/"checked.json")
            tab=known(folder/"summary.json")
            assert proof["summary"]==pins[str((folder/"summary.json").relative_to(ROOT))]
            assert proof["cpu"]==rec["cpu"] and proof["gpu"]==rec["gpu"]
            (path,h),=tab["executed"].items()
            assert path.startswith("runs/cx") and Path(path).name=="executed_"+proof["cpu"]+".json"
            ledger=known(ROOT/path)
            assert pins[path]==h
            block=tab["panels"]["Dual"]
            valid=0;out=[]
            for i,((x,w,c,p),t) in enumerate(zip(seq,block["transactions"],strict=True)):
                r,u=divmod(i,8);a=block["grades"]
                def score(k):return bool(a[k][r][u])
                assert score("valid")==bool(t) and bool(t)!=score("parse_fail")
                if not t:
                    assert not any(score(k) for k in ("pixel","copy","other_pixel","nonempty"))
                    out.append(-1)
                    continue
                valid+=1
                ref=ledger[t];args=ref["parameters"]
                box=json.loads("["+args["BBOX"]+"]")
                display=[int(args[k]) for k in ("WIDTH","HEIGHT")]+[args["BGCOLOR"]]
                payload=dict(zip(d.FLAGS,display+[box],strict=True))
                assert d.valid(payload) and t==d.hx([c,payload])
                assert score("copy")==(tuple(box)==m.encode(d.area(x,w),p))
                assert score("nonempty")==bool(ref["foreground"])
                for world,key in ((w,"pixel"),(1-w,"other_pixel")):
                    other=data["refs"][x["key"]][str(world)+"new"][c]
                    assert score(key)==all(other[k]==ref[k] for k in ("pixels","dimensions"))
                code=[image(ref,c,box,display),box,*display]
                if t not in values:
                    values[t]=len(calls);calls.append(code)
                assert calls[values[t]]==code
                out.append(values[t])
            assert valid==np.asarray(a["valid"]).sum()
            histories.append(out)
        outcomes.append(histories)
        print(name,len(images),len(calls),flush=True)
    # Each re-rendering of an exact opposite or target matches the displayed reference.
    for histories in outcomes:
        for row in histories:
            assert len(row)==1600
    bundle=dict(schema=1,examples=examples,calls=calls,trials=outcomes,images=images,models=list(MODELS),arms=list(ARMS))
    path=TARGET/"images.json"
    h=store(path,bundle)
    z=dict(job=os.environ["SLURM_JOB_ID"],pins=pins,examples=len(examples),images=len(images),calls=len(calls),
        trials=7*3*1600,valid=sum(v!=-1 for history in outcomes for row in history for v in row),images_hash=h)
    print("done",store(TARGET/"render.json",z),z["valid"],flush=True)
if __name__=="__main__":main()
