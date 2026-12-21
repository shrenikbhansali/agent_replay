"""External fixed demonstrations for offline rehearsal. Run, seal, reload, reconstruct."""
import sqlite3,contextlib,sys,os,time,collections
import read536 as verified
import timeline547 as frame
from read536 import core,ROOT,Path,hx,sha,load
from record531 import put,json,transition,stats
OUT=ROOT/'results/program/548'
NOTE=ROOT/'notes/548_pre.md'
def pins(d):
    paths=[NOTE,Path(__file__),frame.DOC,frame.FILE,ROOT/'src/timeline547.py',ROOT/'src/read536.py',ROOT/'src/record531.py']
    return dict(base=core.pins(d,'fixed'),study={str(t.relative_to(ROOT)):sha(t)for t in paths})
@contextlib.contextmanager
def live(d,keys):
    assert d in frame.SHAPE and len(set(keys))==len(keys)
    if d=='grid':
        with core.grid.world()as stack:
            yield core.Session(d,stack,None)
    elif d=='home':
        with core.home.pool(3,keys)as w:yield core.Session(d,w,None)
    else:
        targets=core.shop.goals('development')
        assert set(keys)<=set(targets)
        with core.shop.shop()as w:yield core.Session(d,w,{k:targets[k]for k in keys})
class Collect:
    def __init__(self,keys):
        self.keys=keys
        self.records=[dict(case=hx(k),goal=None,steps=[])for k in keys]
    def __call__(self,i,q,past,x,cmd,y,part):
        r=self.records[i]
        if not r['steps']:r['goal']=q
        assert r['goal']==q and len(past)==len(r['steps'])
        if part.get('memory543',{}).get('applied'):role='memory'
        elif part['rule']is not None:role='procedure'
        elif part['reader']is not None:role='model'
        else:role='external'
        r['steps'].append(transition(x['obs'],x['menu'],cmd,role,part['legal']))
    def finalize(self,paths,goals=None):
        assert len(paths)==len(self.records)
        for i,(r,x)in enumerate(zip(self.records,paths)):
            if not r['steps']:
                assert not x['win']
                if goals is not None:r['goal']=goals[i]
            assert x['case']==r['case']and len(r['steps'])==len(x['path'])
            if r['goal']is not None:assert hx(r['goal'])==x['mission']
            for old,step in zip(r['steps'],x['path']):
                assert old['cmd']==step['cmd']and old['legal']==step['legal']
            r.update(score=x['score'],approved=x['win'])
        return self.records
def finished(d,env,n,count,ended):
    if d!='shop':return
    u=env.w.summary
    assert u['n']==n and u['actions']==count and u.get('settled',0)==ended
def folder(d,mode,panel):
    assert mode=='T'or mode=='X'and d=='shop'
    assert panel in ('I','probe')
    return OUT/panel/d/mode
def log(d,mode='T',panel='I'):
    tic=time.monotonic();verified.prepare();job=os.environ['SLURM_JOB_ID']
    flags=pins(d);keys=frame.requests(d,panel)
    path=folder(d,mode,panel);path.mkdir(exist_ok=False,parents=True)
    traces=path/'paths.jsonl';public=path/'history.jsonl'
    count=ended=0
    with live(d,keys)as env,traces.open('x')as dst:
        for offset,block in core.slices(keys,d):
            paths=core.batch(env,block,mode,[],None,None,None)
            for k,x in zip(block,paths):
                assert x['case']==hx(k)
                count+=len(x['path']);ended+=x['end']
                print(json.dumps(x,separators=(',',':'),allow_nan=False),file=dst)
            dst.flush()
            print('played',d,mode,offset,len(block),count,round(time.monotonic()-tic,1),flush=True)
    finished(d,env,len(keys),count,ended)
    seal=put(path/'sealed.json',dict(job=job,pins=flags,order=hx(keys),n=len(keys),decisions=count,ended=ended,
                                    trace=sha(traces),seconds=time.monotonic()-tic))
    print('sealed',seal,flush=True)
    doc=load(path/'sealed.json')
    assert doc['pins']==pins(d) and doc['order']==hx(keys)and doc['trace']==sha(traces)
    account=[];total=done=0
    with live(d,keys)as env,traces.open()as src,public.open('x')as output:
        for offset,block in core.slices(keys,d):
            hold=[json.loads(next(src))for _ in block];audit=Collect(block)
            rebuilt=core.batch(env,block,mode,[],None,None,None,audit)
            assert hx(hold)==hx(rebuilt)
            for r,x in zip(audit.finalize(rebuilt),rebuilt):
                print(json.dumps(r,separators=(',',':'),allow_nan=False),file=output)
                account.append(r);total+=len(r['steps']);done+=x['end']
            print('checked',d,mode,offset,len(block),total,round(time.monotonic()-tic,1),flush=True)
        assert not src.read().strip()
    assert total==count and done==ended and len(account)==len(keys)
    finished(d,env,len(keys),total,done)
    summary=stats(account)
    print('total',d,mode,len(account),summary['success']['n'],round(sum(r['score']for r in account)/len(account),5),count,flush=True)
    print('done',put(path/'verified.json',dict(job=job,seal=seal,summary=summary,public=sha(public),seconds=time.monotonic()-tic)))
def history(d,mode='T',panel='I'):
    verified.prepare()
    path=folder(d,mode,panel);doc=load(path/'verified.json');cert=path/'sealed.json'
    assert doc['seal']==sha(cert)
    lock=load(cert)
    assert lock['pins']==pins(d)and lock['trace']==sha(path/'paths.jsonl')
    assert doc['public']==sha(path/'history.jsonl')
    rows=list(map(json.loads,(path/'history.jsonl').read_text().splitlines()))
    assert [r['case']for r in rows]==list(map(hx,frame.requests(d,panel)))
    assert doc['summary']==stats(rows)
    return rows
if __name__=='__main__':
    os.umask(0o077);log(*sys.argv[1:]);history(*sys.argv[1:])
