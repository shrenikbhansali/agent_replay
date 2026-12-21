"""Cache the two Fast Downward SAS translations for each ALFWorld training game."""
import sqlite3,zlib,collections,time,os,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from rooms509 import ROOT,OUT,pins,GAME,hx,sha,put,zipfile,parts,engine,data,Game,exercise,json
STORE=ROOT/'.bench/alf512'
PLAN=ROOT/'notes/512_pre.md'
MAN=OUT/'frame.json'
DEST=ROOT/'results/program/512'
def signatures():
    return dict(pins(),**{str(f.relative_to(ROOT)):sha(f) for f in [PLAN,Path(__file__),ROOT/'src/rooms509.py',MAN]})
def frame():
    x=json.loads(MAN.read_text())
    assert x['pins']==pins()and not x['mismatch']
    return x
def parsed(domain,problem):
    old=sys.argv
    try:
        sys.argv=['translate.py','domain','task']
        from fast_downward.translate import options,normalize
        from fast_downward.translate.pddl_parser import lisp_parser,parsing_functions
        a,b=[lisp_parser.parse_nested_list(x.split('\n'))for x in (domain,problem)]
        task=parsing_functions.parse_task(a,b)
        normalize.normalize(task)
        return task
    finally:sys.argv=old
def fields(t):
    return [[(v.name,list(v.supertype_names))for v in t.types],[(v.name,v.type_name)for v in t.objects],
          [[a.name,[(v.name,v.type_name)for v in a.parameters]]for a in t.actions],sorted(map(str,t.init))]
def packed(k):
    import fast_downward
    with zipfile.ZipFile(GAME)as z:d=data(z,k)
    dom,prob=d['pddl_domain'],d['pddl_problem']
    a,x=fast_downward.pddl2sas(dom,prob,verbose=False)
    _,y=fast_downward.pddl2sas(dom,prob,verbose=False,optimize=True)
    import contextlib,io
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        now=parsed(dom,prob)
    assert fields(a)==fields(now),(hx(k),[i for i,(v,w)in enumerate(zip(fields(a),fields(now)))if v!=w])
    return hx([dom,prob]),hx(fields(a)),zlib.compress(x.encode(),1),zlib.compress(y.encode(),1)
def build(n,keys):
    path=STORE/f'block{n}.db'
    path.parent.mkdir(exist_ok=True,parents=True)
    assert not path.exists(),path
    t=time.monotonic();dest=Path(os.environ['TMPDIR'])/f'b{n}.db';con=sqlite3.connect(dest)
    con.execute('pragma journal_mode=off');con.execute('pragma synchronous=off')
    con.execute('create table task(id text primary key, sig text not null, raw blob not null,opt blob not null)')
    lookup={}
    for i,k in enumerate(keys):
        h,f,x,y=packed(k)
        con.execute('insert or ignore into task values(?,?,?,?)',(h,f,x,y));lookup[k]=h
        if i%80==0:print('compile',n,i,round(time.monotonic()-t,1),flush=True)
    con.commit();size=con.execute('select count(*) from task').fetchone()[0];con.close()
    import shutil
    shutil.copyfile(dest,path)
    return dict(idx=n,n=len(keys),tasks=size,path=str(path.relative_to(ROOT)),keys=lookup,hash=sha(path),
                size=path.stat().st_size,elapsed=time.monotonic()-t)
def batch(z):
    return build(*z)
def fill():
    t=time.monotonic();d=frame()
    keys=d['games'];n=int(os.environ['SLURM_CPUS_PER_TASK'])
    assert 1<=n<=24
    subset=[(i,keys[i::n])for i in range(n)]
    with ProcessPoolExecutor(n)as pool:doc=list(pool.map(batch,subset))
    assert sum(v['n']for v in doc)==len(keys)
    print(put(DEST/'tasks.json',dict(pins=signatures(),blocks=doc,wall=time.monotonic()-t,job=os.environ['SLURM_JOB_ID'])))
def check():
    d=frame()
    for k in d['fixtures'][::6]:
        v=packed(k);print(v[0][:12],len(v[2]),len(v[-1]),flush=True)
if __name__=='__main__':
    os.umask(0o077);{'check':check,'fill':fill}[sys.argv[1]]()
