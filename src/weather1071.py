"""Small immutable GHCN-Daily station subset for local convention-change tasks."""
import calendar,hashlib,subprocess,itertools,collections,sys,json,os,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/"notes/1071_pre.md"
HERE=Path(__file__).resolve()
DATA=ROOT/"external/cx_report"
DEFAULT="https://www.ncei.noaa.gov/pub/data/ghcn/daily/"
STN="USW00013874"
DLY=DATA/(STN+".dly")
REF=DATA/"source.json"
TABLE=DATA/"weather.json"
def dump(x):return json.dumps(x,allow_nan=False,sort_keys=True,separators=(",",":"))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def hx(x):return hashlib.sha256(dump(x).encode()).hexdigest()
def save(f,body):
    if f.exists():assert f.read_bytes()==body
    else:
        with f.open("xb") as h:h.write(body)
def obj(f,x):return save(f,(dump(x)+"\n").encode())
def load(f):return json.loads(f.read_bytes())
def pins(fs):return {str(p.relative_to(ROOT)):sha(p) for p in fs}
def fetch():
    DATA.mkdir(parents=True,exist_ok=True)
    def retrieve(s):
        return subprocess.check_output(["curl","--proto","=https","--tlsv1.2","-fsSL","--max-time","90","--retry","2",
                                        "--max-filesize","10000000",DEFAULT+s])
    ver="ghcnd-version.txt"
    metadata=retrieve(ver)
    if b"GHCN Daily" not in metadata:raise ValueError(metadata[:200])
    data={ver:metadata,"readme.txt":retrieve("readme.txt"),"all/"+DLY.name:retrieve("all/"+DLY.name)}
    assert metadata==retrieve(ver)
    assert data["all/"+DLY.name].startswith(STN.encode()) and len(data["all/"+DLY.name])>1000000
    for k,v in data.items():save(DATA/Path(k).name,v)
    record=dict(source=DEFAULT,station=STN,files={k:sha(DATA/Path(k).name) for k in data},protocol=sha(DOC),
          version=metadata.decode("ascii").strip(),date="2026-12-22",loader=sha(HERE),doi="10.7289/V5D21VHZ")
    obj(REF,record)
    print(record,flush=True)
def verify():
    rec=load(REF)
    assert rec["protocol"]==sha(DOC) and rec["loader"]==sha(HERE)
    for k,v in rec["files"].items():assert sha(DATA/Path(k).name)==v
    return {**pins([REF,DOC,HERE]),**pins([DATA/Path(k).name for k in rec["files"]])}
def parse():
    src=verify()
    bydate=collections.defaultdict(dict);monthset=set();summ=collections.Counter()
    for line in DLY.read_text(encoding="ascii").splitlines():
        assert len(line)==269 and line[:11]==STN
        field=line[17:21]
        if field not in ("TMAX","TMIN"):continue
        year,month=int(line[11:15]),int(line[15:17])
        assert (year,month,field) not in monthset
        monthset.add((year,month,field))
        total=calendar.monthrange(year,month)[1]
        for day in range(1,32):
            j=21+(day-1)*8;token=line[j:j+8]
            value=int(token[:5]);flag=token[6]
            if day>total:
                assert value==-9999
                continue
            if value==-9999 or flag!=" ":
                summ[field+"_flagged_or_absent"]+=1
                continue
            date=datetime.date(year,month,day).isoformat()
            assert field not in bydate[date]
            bydate[date][field]=value
    daily=[]
    for key,m in sorted(bydate.items()):
        if len(m)!=2:continue
        assert -700<m["TMIN"]<=m["TMAX"]<700
        if key[:4]>"2025":continue
        daily.append([key,m["TMIN"],m["TMAX"]])
        summ[key[:3]+"0s"]+=1
    assert len(daily)>15000
    doc=dict(pins=src,rows=daily,months=len(monthset),census=summ)
    obj(TABLE,doc);print(len(daily),daily[0],daily[-1],summ,sha(TABLE),flush=True)
def checked():
    doc=load(TABLE);assert doc["pins"]==verify()
    dates={date:(low,high) for date,low,high in doc["rows"]}
    assert len(dates)==len(doc["rows"]) and list(dates)==sorted(dates)
    # Second extraction by grouping the 248 data characters, including the marker positions.
    accum=collections.defaultdict(dict)
    for raw in DLY.read_bytes().splitlines():
        k=raw[17:21].decode()
        if k not in ("TMAX","TMIN"):continue
        month=raw[11:17].decode()
        for day,b in enumerate(zip(*[iter(raw[21:])]*8),1):
            val=int(bytes(b[:5]));qc=b[-2]
            if val==-9999 or qc!=32:continue
            y=month[:4]+"-"+month[4:]+f"-{day:02d}"
            assert datetime.date.fromisoformat(y).isoformat()==y
            if month[:4]<="2025":accum[y][k]=val
    actual={k:(t["TMIN"],t["TMAX"]) for k,t in accum.items() if len(t)==2}
    assert actual==dates
    return doc["rows"]
if __name__=="__main__":
    if sys.argv[1]=="fetch":fetch()
    elif sys.argv[1]=="parse":parse();print("checked",len(checked()),flush=True)
    else:raise ValueError()
