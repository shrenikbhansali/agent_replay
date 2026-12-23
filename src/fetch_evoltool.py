"""Fetch only pinned EvolTool retail training and simulator resources as data.
Does not run upstream code or install anything. No test or dev tasks are read.
"""
from pathlib import Path
import hashlib,io,json,tarfile,urllib.request
REV="82da932882d4a7bad35ddbda25f60b62ff54cbed"
REPO="evoltool-benchmark-project/EvolTool"
ROOT=Path(__file__).resolve().parents[1]/"external"/"cx_evoltool"
P="tau_bench/envs/retail/"
ALLOW=["CITATION.cff","LICENSE","README.md","docs/SCENARIOS.md","docs/UPSTREAM.md","tau_bench/envs/tool.py",
       P+"tasks_train.py",P+"wiki.md",P+"rules.py",P+"env.py"]
def eligible(path):
    if ".." in path or path.startswith("/") or not path.isascii():return False
    return path in ALLOW or (path.startswith(P+"tools/") and path.endswith(".py")) or (
        path.startswith(P+"data/") and path.endswith(".json"))
def get(url):
    req=urllib.request.Request(url,headers={"User-Agent":"research-data-fetch"})
    with urllib.request.urlopen(req,timeout=45) as f:
        return f.read(20_000_000)
def digest(raw):
    return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
def download():
    index=json.loads(get(f"https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1"))
    assert index["sha"]==REV and not index["truncated"]
    wanted={x["path"]:x["sha"] for x in index["tree"] if x["type"]=="blob" and eligible(x["path"])}
    assert all(x in wanted for x in ALLOW)
    data=get(f"https://codeload.github.com/{REPO}/tar.gz/{REV}")
    ROOT.mkdir(parents=True,exist_ok=True)
    seen=set()
    with tarfile.open(fileobj=io.BytesIO(data),mode="r:gz") as tar:
        for f in tar:
            name=f.name.partition("/")[2]
            if name not in wanted:continue
            assert f.isfile() and f.size<4_000_000 and name not in seen
            raw=tar.extractfile(f).read()
            assert digest(raw)==wanted[name]
            path=ROOT/name
            path.parent.mkdir(parents=True,exist_ok=True)
            if not path.is_file():
                with path.open("xb") as h:h.write(raw)
            assert path.read_bytes()==raw
            seen.add(name)
    assert seen==set(wanted)
    pins=dict(repo=REPO,rev=REV,files=wanted)
    p=ROOT/"pinned.json"
    if not p.exists():
        with p.open("x") as h:json.dump(pins,h,sort_keys=True,indent=2)
    assert json.loads(p.read_bytes())==pins
    print("saved",len(wanted),"blobs",hashlib.sha256(p.read_bytes()).hexdigest())
if __name__=="__main__":download()
