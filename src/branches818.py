"""Generate the reachable contexts for two demos. Keep archive calibration separate from assessment."""
import sqlite3,os,sys,time
import world817 as exp
import serve813 as ref
from world817 import ROOT,Path,hx,sha,put,load,orig,old,gen,t,panel,bank
from serve813 import study,config,POLICIES,controls,base
OUT=ROOT/'results/program/818'
SETS=('archive','evaluation')
def loc(m):return OUT/(m+'.json')
def pins(m):
    sig=study.pins(m)
    for f,v in exp.pins()['files'].items():assert sig['files'].setdefault(f,v)==v
    for f in (Path(__file__),Path(exp.__file__),Path(ref.__file__),exp.OUT/'sealed.json',exp.OUT/'leaves.json',study.loc(m)):
        sig['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    return sig
def form(p):return 'L'if p.startswith('L')else'R'
def messages(part,v):
    assert part in SETS and v in ('R','L')
    mem,ask=bank.available();idx,proof,stamp=exp.read()
    q={k:x['q']for k,x in mem.items()}if part=='archive'else ask
    names=old.state(3)[0]if v=='L'else[]
    msgs={};routes={}
    for k,u in sorted(q.items()):
        selections=[[]]+[x['keys']for x in idx[k]];view={}
        for j,keys in enumerate(selections):
            assert k not in keys
            demos=[mem[h]for h in keys]
            assert all(bank.normal(r['q'])!=bank.normal(u)for r in demos)
            s=old.message(u,names if j else[],demos);h=hx(s)
            assert msgs.setdefault(h,s)==s
            view[str(j)]=h
        routes[k]=view
    assert len(msgs)==len(q)+proof['stats'][part]['leaves']
    return msgs,routes
def verify(m):
    sig=pins(m);tic=time.monotonic()
    tr=panel.FixedSize(t.tokenizer(m))
    costs={};widths={}
    for part in SETS:
        costs[part]={}
        for v in ('R','L'):
            msgs,paths=messages(part,v)
            for k,s in msgs.items():
                if k not in widths:widths[k]=len(gen.prepare(tr,s))
            z=study.summary(msgs,paths,widths)
            assert z['maxin']+160<=3950
            costs[part][v]=z
            print(m,part,v,z['distinct'],z['inputs'],z['maxin'],round(time.monotonic()-tic,2),flush=True)
    tr.check()
    assert sig==pins(m)
    print('verified',put(loc(m),dict(job=os.environ['SLURM_JOB_ID'],pins=sig,stats=costs,source=exp.read()[2])))
if __name__=='__main__':
    os.umask(0o077)
    for m in sys.argv[1:]:verify(m)
