"""Regenerate exactly three WMS PNGs and compare their bytes to the stored experiment receipts."""
import os,json,hashlib
from pathlib import Path
import map1065 as m
import atlas1066 as d
from geoenv1065 import ROOT
F=Path(__file__).resolve().parent
OUT=F/"figures"/"native"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def capture(service,profile,box,settings,ref):
    args=m.request(profile,box,*settings)
    assert args==ref["parameters"]
    rc=service.base.clone()
    ms=service.ms
    query=ms.OWSRequest()
    for key,v in args.items():query.setParameter(key,v)
    assert query.NumParams==len(args)
    ms.msIO_installStdoutToBuffer()
    try:
        status=rc.OWSDispatch(query)
        typ=ms.msIO_stripStdoutBufferContentType()
        png=bytes(ms.msIO_getStdoutBufferBytes())
    finally:ms.msIO_resetHandlers()
    assert status==ms.MS_SUCCESS and typ=="image/png"
    assert hashlib.sha256(png).hexdigest()==ref["png"]
    return png
def main():
    data=read(d.OUT)
    assert sha(d.OUT)=="91e77a7810b6e62699035fbb36ecb59297d62f5836140ae4ebb49e3c6a63b7ef"
    server=m.WMS()
    assert data["server"]==server.build and d.pins()==data["pins"]
    x=data["task"]["Dual"][0]
    assert x["area"]==[8,36,10,38] and x["edit"]=="width" and x["new"][:2]==[256,128]
    i=2
    assert d.sequence(data["task"],"Dual")[i]==(x,0,1,0)
    refs=data["refs"][x["key"]]
    pins={}
    def pin(path):
        pins[str(path.relative_to(ROOT))]=sha(path)
        return read(path)
    digests={}
    for label,study,arm,answer in (("copied",1095,"G_olmo7","1new"),("converted",1106,"G_One","0new")):
        path=ROOT/"results/program"/str(study)/"o37"/"106601"/arm
        proof=pin(path/"checked.json")
        assert proof["summary"]==sha(path/"summary.json")
        s=pin(path/"summary.json")
        tab=s["panels"]["Dual"]
        a=tab["transactions"][i]
        assert tab["grades"]["pixel"][0][i]==int(label=="converted")
        assert tab["grades"]["other_pixel"][0][i]==int(label=="copied")
        p,h=next(iter(s["executed"].items()))
        assert sha(ROOT/p)==h and pin(ROOT/p)[a]==refs[answer][1]
        digests[label]=dict(gpu=proof["gpu"],cpu=proof["cpu"],transaction=a)
    OUT.mkdir(exist_ok=True)
    for label,key,prof,stage in (("previous","0old",0,"old"),("copied","1new",1,"new"),("converted","0new",1,"new")):
        ref=refs[key][prof]
        box=m.encode(d.area(x,int(key[0])),prof)
        png=capture(server,prof,box,x[stage],ref)
        path=OUT/(label+".png")
        if path.exists():assert path.read_bytes()==png
        else:
            with path.open("xb") as f:f.write(png)
        pins[str(path.relative_to(ROOT))]=sha(path)
        digests.setdefault(label,{}).update(parameters=ref["parameters"],pixels=ref["pixels"],png=ref["png"],foreground=ref["foreground"])
        print(label,ref["parameters"]["BBOX"],ref["foreground"],ref["png"])
    pins.update({str(p.resolve().relative_to(ROOT)):sha(p) for p in [d.OUT,Path(__file__).resolve(),Path(m.__file__),Path(d.__file__)]})
    with (OUT/"evidence.json").open("x") as f:
        json.dump(dict(job=os.environ["SLURM_JOB_ID"],item=x,receipts=digests,pins=pins),f,indent=2,sort_keys=True)
if __name__=="__main__":main()
