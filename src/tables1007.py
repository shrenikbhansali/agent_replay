"""Pin four non-executable lookup tables from the same MultiWOZ commit as Study 980."""
from pathlib import Path
import json,hashlib
import fetch980 as a
ROOT=a.ROOT
BASE=ROOT/"external/cx_lookup"
DOC=ROOT/"notes/1007_pre.md"
DOMAINS=("train","restaurant","hotel","attraction")
FILES=[k+"_db.json" for k in DOMAINS]
MANIFEST=BASE/"manifest.json"
def verify():
    d=json.loads(MANIFEST.read_bytes())
    assert d["commit"]==a.REV and d["doc"]==a.sha(DOC) and d["loader"]==a.sha(Path(__file__))
    assert set(d["sources"])==set(FILES)
    assert a.sha(a.BASE/"LICENSE")==d["license"]
    for k,z in d["sources"].items():
        assert a.sha(BASE/k)==z["sha256"]
    return d
def run():
    BASE.mkdir(exist_ok=True)
    assert not MANIFEST.exists()
    data=json.loads(a.fetch(f"https://api.github.com/repos/{a.PROJ}/git/trees/{a.REV}?recursive=1"))
    assert data["sha"]==a.REV and not data["truncated"]
    entries={z["path"]:z for z in data["tree"]}
    d=dict(commit=a.REV,doc=a.sha(DOC),loader=a.sha(Path(__file__)),license=a.sha(a.BASE/"LICENSE"),sources={})
    for k in FILES:
        key="db/"+k;t=entries[key]
        assert t["type"]=="blob" and 1000<=t["size"]<2_000_000
        url=f"https://raw.githubusercontent.com/{a.PROJ}/{a.REV}/{key}"
        dest=BASE/k
        b=dest.read_bytes() if dest.exists() else a.fetch(url)
        assert len(b)==t["size"]
        assert hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()==t["sha"]
        data=json.loads(b)
        assert isinstance(data,list) and all(isinstance(x,dict) for x in data)
        if not dest.exists():
            with dest.open("xb") as f:f.write(b)
        d["sources"][k]=dict(url=url,blob=t["sha"],bytes=len(b),rows=len(data),sha256=a.sha(dest))
        print(k,len(data),sorted(set.intersection(*[set(x) for x in data])))
    with MANIFEST.open("x") as f:json.dump(d,f,sort_keys=True,indent=2)
    assert verify()==d
if __name__=="__main__":run()
