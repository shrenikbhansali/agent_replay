"""Check pinned evidence from this manuscript without walking other studies.

This is an integrity check on the data manifest, pinned files and linked job receipts.
It neither runs a model nor evaluates additional examples. Use a CPU node for reading adapters.
"""
from pathlib import Path
from collections import Counter
import json,sys,os,hashlib,re

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
INDEX=HERE/"figures/data_hashes.json"
STUDIES=set(map(str,[942,943,1000,1030,1058,1059,1060,1062,1065,1066,1067,1069,1071,1089,
                      1092,1094,1095,1096,1099,*range(1100,1153)]))
def scope(key):
    x=Path(key)
    assert not x.is_absolute() and ".." not in x.parts and len(x.parts)>=2
    top,sub=x.parts[:2]
    if top=="results":
        assert sub=="program" and x.parts[2] in STUDIES and (x.suffix==".json" or key in (
            "results/program/1152/outcomes.npz","results/program/1152/paired.npz")),key
    elif top=="runs":
        assert sub.split("_")[0][2:] in STUDIES and sub.startswith("cx"),key
        assert x.suffix in (".json",".safetensors"),key
    elif top=="external":assert sub in ("cx_geo","cx_rivers","cx_report"),key
    elif top=="paper":assert sub=="verified",key
    else:assert top in ("notes","env","jobs","src"),key
    return ROOT/x
def digest(file):
    h=hashlib.sha256();n=0
    with file.open("rb") as stream:
        while b:=stream.read(2**22):
            h.update(b);n+=len(b)
    return h.hexdigest(),n
def main(tag):
    assert sys.flags.optimize==0
    assert re.fullmatch("[a-zA-Z0-9_-]+",tag)
    data=INDEX.read_bytes()
    book=json.loads(data)
    assert book["root"]=="research" and book["schema"]==1
    files={};sizes={};reports={};receipts={};failed=[]
    def register(k,h):
        scope(k)
        assert re.fullmatch("[a-f0-9]{64}",h),k
        assert files.setdefault(k,h)==h,"different pins for "+k
    for namespace in ("data","generated"):
        for k,h in book[namespace].items():register(k,h)
    for path,h in book["data"].items():
        if not path.endswith(".json") or not path.startswith(("results/","paper/verified/figures/native/")):continue
        blob=scope(path).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==h,path
        z=json.loads(blob)
        if not isinstance(z,dict):continue
        if isinstance(z.get("pins"),dict):
            reports[path]={"job":z.get("job"),"n":len(z["pins"])}
            for k,pin in z["pins"].items():register(k,pin)
    print("checking",len(files),"distinct paths across",len(reports),"indexed evidence records",flush=True)
    for i,(k,h) in enumerate(sorted(files.items())):
        f=scope(k)
        if not f.is_file():
            failed.append([k,"missing"]);continue
        value,size=digest(f);sizes[k]=size
        if h!=value:failed.append([k,h,value])
        if i%1000==999:print(i+1,"paths",round(sum(sizes.values())/1e9,3),"GB",flush=True)
        if k.endswith("/checked.json"):
            rec=json.loads(f.read_bytes())
            if "summary" in rec and isinstance(rec["summary"],str):
                sibling=k[:-len("checked.json")]+"summary.json"
                if sibling in files:assert rec["summary"]==files[sibling],k
            if rec.get("gpu") and rec.get("cpu"):
                receipts[k]={name:str(rec[name]) for name in ("gpu","cpu")}
    assert INDEX.read_bytes()==data,"rebuild occurred during audit"
    if failed:
        print("integrity failures",len(failed),failed[:12],flush=True)
        raise ValueError("inputs differ from manifest")
    summary=dict(manifest_sha256=hashlib.sha256(data).hexdigest(),data=len(book["data"]),
         generated=len(book["generated"]),distinct=len(files),bytes=sum(sizes.values()),
         checked_by_directory=dict(Counter(k.split("/")[0] for k in files)),
         adapters=sum(k.endswith("adapter.safetensors") for k in files),
         paired_job_receipts=len(receipts),unique_gpu_jobs=len({r["gpu"] for r in receipts.values()}),
         unique_cpu_jobs=len({r["cpu"] for r in receipts.values()}))
    print(json.dumps(summary,sort_keys=True),flush=True)
    if tag=="check":return
    out=HERE/"evidence"/(tag+".json")
    out.parent.mkdir(exist_ok=True)
    with out.open("x") as h:
        json.dump(dict(job=os.environ["SLURM_JOB_ID"],audit=digest(Path(__file__))[0],
                summary=summary,reports=reports,receipts=receipts,hashes=files),h,
                sort_keys=True,indent=1)
        h.write("\n")
    print(out,digest(out)[0])
if __name__=="__main__":main(sys.argv[1] if len(sys.argv)>1 else "check")
