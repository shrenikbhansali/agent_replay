"""Bounded replay of four local operations. Verify each native result by a second calculation."""
import datetime as dt
import hashlib,json,sqlite3,os,re,sys,subprocess
from pathlib import Path
from weather1071 import ROOT,dump,hx,sha,checked,TABLE
from geoenv1065 import ENV
HERE=Path(__file__).resolve()
OPERATIONS=("Window","Swatch","Daily","UTC")
FIELD=dict(Window="format",Swatch="side",Daily="format",UTC="clock")
FORMS=("csv","tsv","json","txt")
MONTH=re.compile("[0-9]{2}/[0-9]{2}/[0-9]{4}")
DAY=re.compile("[0-9]{4}-[0-9]{2}-[0-9]{2}")
HH=re.compile("[0-9]{2}:[0-9]{2}")
def bytehash(data):return hashlib.sha256(data).hexdigest()
def valid(op,a):
    if type(a)!=dict:return False
    def integer(n,lo,hi):return type(n)==int and lo<=n<=hi
    if op=="Window":
        return (set(a)=={"start","stop","format"} and integer(a["start"],0,35061)
               and integer(a["stop"],a["start"]+1,min(35061,a["start"]+31)) and a["format"] in FORMS)
    if op=="Swatch":
        return (set(a)=={"channels","side"} and integer(a["side"],4,128)
             and type(a["channels"])==list and len(a["channels"])==3 and all(integer(v,0,255) for v in a["channels"]))
    if op=="Daily":
        if set(a)!={"date","format"} or type(a["date"])!=str or not MONTH.fullmatch(a["date"]) or a["format"] not in FORMS:return False
        i,j,y=map(int,a["date"].split("/"))
        return 2001<=y<=2025 and 1<=i<=12 and 1<=j<=12
    if op=="UTC":
        if set(a)!={"offset","day","clock"} or not integer(a["offset"],-12,12):return False
        h=a["clock"];d=a["day"]
        if type(h)!=str or type(d)!=str or not HH.fullmatch(h) or not DAY.fullmatch(d):return False
        try:return 2000<=dt.date.fromisoformat(d).year<=2040 and dt.time.fromisoformat(h).second==0
        except ValueError:return False
    return False
def descriptors(op,k,a):
    """Meaning in canonical units, including the orientation of a UTC offset."""
    assert valid(op,a) and k in (0,1)
    if op=="Window":return [a["start"],a["stop"]-k]
    if op=="Swatch":return list(a["channels"][::1-2*k])
    if op=="Daily":
        x,y,year=map(int,a["date"].split("/"))
        return str(dt.date(year,*((x,y) if k==0 else (y,x))))
    if op=="UTC":return [a["day"],a["offset"]*(1-2*k)]
    raise ValueError()
def data(rows,fmt):
    if fmt=="json":return dump([dict(date=d,tmin=x,tmax=y) for d,x,y in rows]).encode("ascii")
    sep={"csv":",","tsv":"\t","txt":" "}[fmt]
    return ("date"+sep+"tmin"+sep+"tmax\n"+"".join(sep.join(str(t) for t in row)+"\n" for row in rows)).encode("ascii")
def key(op,k,a):return hx([op,k,a]) if a is not None else ""
def build():
    from zoneinfo import ZoneInfo
    import PIL
    from PIL import Image
    rows=checked()
    assert len(rows)==35062 and sha(TABLE)=="002de7153c96066ec4c87c77944f7ca49c6f577c7995165e8043076a4c1899e0"
    bydate={r[0]:r for r in rows}
    db=sqlite3.connect(":memory:")
    db.execute("CREATE TABLE weather (rid INTEGER PRIMARY KEY, day TEXT UNIQUE, lo INTEGER, hi INTEGER)")
    db.executemany("INSERT INTO weather VALUES (?,?,?,?)",((j,*r) for j,r in enumerate(rows)))
    db.execute("PRAGMA query_only=ON")
    IANA={i:ZoneInfo(f"Etc/GMT{i:+d}") for i in range(-12,13)}
    config=dict(python=sys.version,sqlite=sqlite3.sqlite_version,pillow=PIL.__version__,table=sha(TABLE))
    def run(op,k,a):
        assert op in OPERATIONS and type(k)==int and k in (0,1) and valid(op,a)
        obj=descriptors(op,k,a);h=a[FIELD[op]]
        native=op
        if op=="Window":
            lo,hi=a["start"],a["stop"]
            if k==0:
                output=[list(t) for t in db.execute(
                    "SELECT day,lo,hi FROM weather WHERE rid BETWEEN ? AND ? ORDER BY rid",(lo,hi))]
                native="SQLite BETWEEN"
            else:
                output=rows[lo:hi];native="Python slice"
            assert output==[rows[r] for r in range(obj[0],obj[1]+1)] and 1<=len(output)<=32
            blob=data(output,h)
        elif op=="Swatch":
            native=("RGB","BGR")[k]
            buf=bytes(a["channels"])*(h*h)
            image=Image.frombytes("RGB",(h,h),buf,"raw",native,0,1)
            blob=image.tobytes()
            assert image.mode=="RGB" and image.size==(h,h) and blob==bytes(obj)*(h*h)
            output=dict(rgb=obj,dimensions=[h,h])
        elif op=="Daily":
            native=("%m/%d/%Y","%d/%m/%Y")[k]
            date=dt.datetime.strptime(a["date"],native).date().isoformat()
            assert date==obj
            output=[list(t) for t in db.execute("SELECT day,lo,hi FROM weather WHERE day=?",(date,))]
            assert output==([bydate[date]] if date in bydate else [])
            blob=data(output,h)
        else:
            wall=dt.datetime.fromisoformat(a["day"]+"T"+h);offset=a["offset"]
            native="fixed" if k==0 else f"Etc/GMT{offset:+d}"
            tz=dt.timezone(dt.timedelta(hours=offset)) if k==0 else IANA[offset]
            stamp=wall.replace(tzinfo=tz).astimezone(dt.timezone.utc)
            assert stamp.replace(tzinfo=None)==wall-dt.timedelta(hours=obj[1])
            output=stamp.isoformat(timespec="minutes");blob=output.encode("ascii")
        assert len(blob)>0
        return dict(operation=op,native=native,parameters=a,client=k,key=key(op,k,a),object=obj,
                    display=h,value=output,bytes=len(blob),sha=bytehash(blob),nonempty=bool(output))
    return run,config,db
def dispatch(lines):
    assert all(type(k)==int and k in (0,1) and valid(op,a) for op,k,a in lines)
    env=dict(PATH=str(ENV/"bin")+":/usr/bin:/bin",LD_LIBRARY_PATH=str(ENV/"lib"),
             OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONNOUSERSITE="1",
             PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=str(ROOT/"src"),LANG="C.UTF-8",LC_ALL="C.UTF-8")
    raw=subprocess.check_output([str(ENV/"bin/python"),"-B",str(HERE)],input=dump(lines).encode(),env=env,cwd=ROOT,timeout=900)
    config,receipts=json.loads(raw)
    assert len(receipts)==len(lines)
    for (op,k,a),r in zip(lines,receipts):
        assert (r["operation"],r["client"],r["parameters"])==(op,k,a)
        assert r["object"]==descriptors(op,k,a) and r["display"]==a[FIELD[op]]
        assert r["key"]==key(op,k,a) and len(r["sha"])==64 and r["bytes"]>0
    return config,receipts
if __name__=="__main__":
    run,config,db=build()
    if len(sys.argv)==2 and sys.argv[1]=="check":
        for op,a in zip(OPERATIONS,[dict(start=91,stop=94,format="csv"),dict(channels=[8,250,161],side=36),
                              dict(date="04/02/2012",format="json"),dict(offset=9,day="2024-01-12",clock="23:15")]):
            r=[run(op,k,a) for k in (0,1)]
            assert all(t["nonempty"] for t in r) and r[0]["sha"]!=r[1]["sha"]
            print(op,[t["value"] for t in r])
        for hr in range(-12,13):run("UTC",1,dict(offset=hr,day="2020-02-29",clock="10:13"))
        print(config)
    else:
        print(dump([config,[run(op,k,a) for op,k,a in json.load(sys.stdin)]]))
    db.close()
