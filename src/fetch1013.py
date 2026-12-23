"""Public TicketTalk training TSVs and source documentation only."""
from pathlib import Path
import hashlib,subprocess,json,time
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"external/cx_tickets";DOC=ROOT/"notes/1013_pre.md"
REV="d92cb6af3005f1dc09c39e75e7daf4a04905e00b"
PROJ="google-research-datasets/Taskmaster"
PREFIX="TM-3-2020/"
SHARDS=[f"splits/train/train-{j}.tsv" for j in ["a"+chr(97+i) for i in range(26)]+["ba","bb","bc"]]
NAMES=["README.md","splits/train/README.md","ontology/apis.json",*SHARDS]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fetch(url):
    return subprocess.check_output(["curl","--proto","=https","--fail","--silent","--show-error","--location",
               "--max-time","85","--retry","3","--retry-delay","2",url])
def files():
    d=json.loads((BASE/"pinned.json").read_bytes())
    assert set(d["files"])==set(NAMES) and d["commit"]==REV and d["protocol"]==sha(DOC) and d["source"]==sha(Path(__file__))
    for k,v in d["files"].items():
        assert sha(BASE/k)==v["sha256"]
    return d
def run():
    BASE.mkdir(exist_ok=True)
    assert not (BASE/"pinned.json").exists()
    tree=json.loads(fetch(f"https://api.github.com/repos/{PROJ}/git/trees/{REV}?recursive=1"))
    assert not tree["truncated"] and tree["sha"]==REV
    urls={t["path"]:t for t in tree["tree"]}
    meta={}
    for key in NAMES:
        path=PREFIX+key
        t=urls[path];assert 100<t["size"]<30_000_000 and t["type"]=="blob"
        dest=BASE/key;dest.parent.mkdir(parents=True,exist_ok=True)
        url=f"https://raw.githubusercontent.com/{PROJ}/{REV}/{path}"
        v=dest.read_bytes() if dest.exists() else fetch(url)
        assert len(v)==t["size"] and hashlib.sha1(f"blob {len(v)}\0".encode()+v).hexdigest()==t["sha"]
        if not dest.exists():
            with dest.open("xb") as f:f.write(v)
        meta[key]=dict(path=path,blob=t["sha"],bytes=len(v),sha256=sha(dest),url=url)
        print(key,len(v),sha(dest)[:12],flush=True)
    d=dict(files=meta,repository=PROJ,commit=REV,protocol=sha(DOC),source=sha(Path(__file__)))
    with (BASE/"pinned.json").open("x") as f:json.dump(d,f,sort_keys=True,indent=2)
    assert files()==d
if __name__=="__main__":run()

