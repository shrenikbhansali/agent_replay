"""Pin one public vector layer and install an isolated, local MapServer implementation."""
import hashlib,json,os,subprocess,sys,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/"notes/1065_pre.md"
DATA=ROOT/"external/cx_geo"
HOME=ROOT/".cache/cx_mapserver"
ENV=HOME/"env"
REV="ca96624a56bd078437bca8184e78163e5039ad19"
REPO="nvkelso/natural-earth-vector"
LAYER="geojson/ne_10m_populated_places_simple.geojson"
LOCAL=DATA/"places.geojson"
MM="micromamba-2.10.0-1.tar.bz2"
MMSHA="ac4e93e4e20c41525042e7c789efc6a3a615a954dfed52afebe83ddafe4199ad"
SERVER="mapserver-8.6.7-py311h6913f99_0.conda"
SERVERSHA="2ea26949952f6617f06155fbe7ce534365a855e9900c8f6704e89c80947ece98"
def sha(d):return hashlib.sha256(d.read_bytes()).hexdigest()
def fetch(url):
    return subprocess.check_output(["curl","--proto","=https","-fsSL","--max-time","90","--retry","2",url])
def save(path,data):
    if path.exists():assert path.read_bytes()==data
    else:
        with path.open("xb") as f:f.write(data)
def obj(d):return (json.dumps(d,sort_keys=True,indent=1)+"\n").encode()
def bootstrap():
    DATA.mkdir(exist_ok=True);HOME.mkdir(exist_ok=True)
    raw="https://raw.githubusercontent.com/"+REPO+"/"+REV+"/"+LAYER
    meta=json.loads(fetch("https://api.github.com/repos/"+REPO+"/git/trees/"+REV+"?recursive=1"))
    assert meta["sha"]==REV and not meta["truncated"]
    file=next(t for t in meta["tree"] if t["path"]==LAYER)
    assert file["type"]=="blob" and 1000000<file["size"]<30000000
    values=fetch(raw)
    assert len(values)==file["size"] and hashlib.sha1(f"blob {len(values)}\0".encode()+values).hexdigest()==file["sha"]
    save(LOCAL,values)
    txt=json.loads(values)
    assert txt["type"]=="FeatureCollection" and all(t["geometry"]["type"]=="Point" for t in txt["features"])
    d=dict(repo=REPO,commit=REV,path=LAYER,url=raw,sha256=sha(LOCAL),git_object=file["sha"],
           features=len(txt["features"]),bytes=len(values),protocol=sha(DOC),script=sha(Path(__file__)))
    save(DATA/"pinned.json",obj(d))
    print("layer",d,flush=True)
    url="https://conda.anaconda.org/conda-forge/linux-64/"+MM
    blob=fetch(url)
    assert len(blob)==7349399 and hashlib.sha256(blob).hexdigest()==MMSHA
    save(HOME/MM,blob)
    with tarfile.open(HOME/MM,"r:bz2") as pack:
        member=pack.getmember("bin/micromamba")
        assert member.isfile() and member.size<100_000_000
        save(HOME/"micromamba",pack.extractfile(member).read())
    (HOME/"micromamba").chmod(0o700)
    save(HOME/"bootstrap.json",obj(dict(url=url,sha256=sha(HOME/MM),executable=sha(HOME/"micromamba"))))
    print("bootstrap",sha(HOME/"micromamba"),flush=True)
def install():
    assert json.loads((HOME/"bootstrap.json").read_bytes())["executable"]==sha(HOME/"micromamba") and sha(HOME/MM)==MMSHA
    assert not ENV.exists()
    root=HOME/"root";loc=HOME/"local";loc.mkdir(exist_ok=True)
    environ={k:v for k,v in os.environ.items() if k not in ("PYTHONPATH","PYTHONHOME","LD_LIBRARY_PATH","CONDA_PREFIX")}
    environ.update(HOME=str(loc),MAMBA_ROOT_PREFIX=str(root),XDG_CACHE_HOME=str(loc/"cache"),
            XDG_CONFIG_HOME=str(loc/"config"),PYTHONDONTWRITEBYTECODE="1",MAMBA_NO_BANNER="1",
            MAMBA_DOWNLOAD_THREADS="3",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    cmd=[str(HOME/"micromamba"),"--no-rc","create","--override-channels","-c","conda-forge","-y","-p",str(ENV),
         "python=3.11","mapserver=8.6.7=py311h6913f99_0","pillow","numpy"]
    print("isolated",cmd,flush=True)
    subprocess.run(cmd,env=environ,check=True,timeout=1100)
    seal()
def seal():
    packages=[]
    for p in sorted((ENV/"conda-meta").glob("*.json")):
        t=json.loads(p.read_bytes())
        assert t["url"].startswith("https://conda.anaconda.org/conda-forge/") and t["sha256"]
        packages.append({k:t[k] for k in ("name","url","sha256","version","build")})
    assert len(packages)>5 and any(o["sha256"]==SERVERSHA and o["url"].endswith(SERVER) for o in packages)
    save(DATA/"conda.json",obj(packages))
    save(DATA/"explicit.txt",("@EXPLICIT\n"+"".join(x["url"]+"#"+x["sha256"]+"\n" for x in packages)).encode())
    subprocess.run([str(ENV/"bin/python"),"-I","-B","-c",
             "import mapscript,numpy,PIL;print(mapscript.msGetVersion(),numpy.__version__,PIL.__version__)"],check=True)
if __name__=="__main__":{"bootstrap":bootstrap,"install":install,"seal":seal}[sys.argv[1]]()

