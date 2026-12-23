"""Pin a new public vector layer and convert it to a local, indexed line layer."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
from collections import Counter
from geoenv1065 import ROOT,ENV,REPO,REV,fetch,obj,save,sha
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1130_pre.md"
DATA=ROOT/"external/cx_rivers"
LAYER="geojson/ne_10m_rivers_lake_centerlines.geojson"
FILE=DATA/"rivers.geojson"
PIN=DATA/"pinned.json"
SHAPE=DATA/"rivers.shp"
FILES=DATA/"layer.json"
def verified():
    rec=json.loads(PIN.read_bytes())
    assert rec["sha256"]==sha(FILE) and rec["protocol"]==sha(DOC) and rec["script"]==sha(HERE)
    assert rec["repo"]==REPO and rec["commit"]==REV and rec["path"]==LAYER
    return rec
def download():
    DATA.mkdir(exist_ok=True)
    url="https://raw.githubusercontent.com/"+REPO+"/"+REV+"/"+LAYER
    tree=json.loads(fetch("https://api.github.com/repos/"+REPO+"/git/trees/"+REV+"?recursive=1"))
    assert tree["sha"]==REV and not tree["truncated"]
    entry=next(t for t in tree["tree"] if t["path"]==LAYER)
    assert entry["type"]=="blob" and 1000000<entry["size"]<60000000
    raw=fetch(url)
    assert len(raw)==entry["size"] and hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==entry["sha"]
    save(FILE,raw)
    record=dict(repo=REPO,commit=REV,path=LAYER,url=url,sha256=sha(FILE),git_object=entry["sha"],
                bytes=len(raw),protocol=sha(DOC),script=sha(HERE))
    save(PIN,obj(record))
    print(verified(),flush=True)
def convert():
    verified()
    items=json.loads(FILE.read_bytes())["features"]
    print("types",Counter(x["geometry"]["type"] for x in items),flush=True)
    keys=[x["properties"]["ne_id"] for x in items]
    print("ids",len(keys),len(set(keys)),keys[:2],flush=True)
    if not SHAPE.exists():
        subprocess.run([str(ENV/"bin/ogr2ogr"),"-f","ESRI Shapefile","-nln","rivers","-select","ne_id",
                "-lco","SPATIAL_INDEX=YES",str(SHAPE),str(FILE)],check=True)
    assets=[x for x in sorted(DATA.glob("rivers.*")) if x!=FILE]
    assert {".shp",".shx",".dbf",".prj"}<={x.suffix for x in assets}
    save(FILES,obj({x.name:sha(x) for x in assets}))
    print("shapes",sha(FILES),flush=True)
if __name__=="__main__":{"download":download,"convert":convert}[sys.argv[1]]()
