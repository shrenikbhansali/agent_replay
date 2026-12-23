"""Load the fixed 1,455-feature export, with canonical zero-based GeoJSON ids."""
import json,subprocess
from water1130 import FILE,SHAPE,DATA,FILES,ENV,sha,obj,save,verified
def features():
    verified()
    items=json.loads(FILE.read_bytes())["features"]
    assert len(items)==1455 and all(x["geometry"]["type"]=="MultiLineString" for x in items)
    return items
def convert():
    items=features()
    if not SHAPE.exists():
        subprocess.run([str(ENV/"bin/ogr2ogr"),"-f","ESRI Shapefile","-nln","rivers","-select","rivernum",
                "-lco","SPATIAL_INDEX=YES",str(SHAPE),str(FILE)],check=True)
    assets=[x for x in sorted(DATA.glob("rivers.*")) if x!=FILE]
    assert {".shp",".shx",".dbf",".prj"}<={x.suffix for x in assets}
    count=subprocess.check_output([str(ENV/"bin/ogrinfo"),"-so",str(SHAPE),"rivers"],text=True)
    assert "Feature Count: "+str(len(items))+"\n" in count and "Geometry: Line String" in count
    save(FILES,obj({x.name:sha(x) for x in assets}))
    print("shapes",len(items),sha(FILES),flush=True)
if __name__=="__main__":convert()
