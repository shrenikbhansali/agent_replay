"""Restore only the deterministic SAS text in the simulator from checked training-only artifacts."""
from cache512 import *
import io,contextlib,statistics,resource
TASKS=DEST/'tasks.json'
PROOF=DEST/'verified.json'
def spec():
    report=json.loads(TASKS.read_text())
    assert report['pins']==signatures()
    assert set(frame()['games'])=={k for v in report['blocks']for k in v['keys']}
    for v in report['blocks']:
        assert sha(ROOT/v['path'])==v['hash'] and v['n']==len(v['keys'])
    return report
def verified():
    receipt=json.loads(PROOF.read_text())
    assert receipt['source']==sha(Path(__file__))and receipt['tasks']==sha(TASKS)
    assert len(receipt['checks'])==48 and all(d['equal']for d in receipt['checks'])
    return spec()
@contextlib.contextmanager
def restore(report):
    import fast_downward
    cache={};lookup={x:v['path']for v in report['blocks']for x in v['keys'].values()}
    before=fast_downward.pddl2sas;meter=collections.Counter()
    def cached(domain,problem,verbose=False,optimize=False):
        st=time.perf_counter()
        ident=hx([domain,problem])
        fn=lookup[ident]
        if fn not in cache:cache[fn]=sqlite3.connect('file:'+str(ROOT/fn)+'?mode=ro&immutable=1',uri=True)
        row=cache[fn].execute('select sig,raw,opt from task where id=?',(ident,)).fetchone()
        assert row is not None
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            t=parsed(domain,problem)
        assert hx(fields(t))==row[0]
        payload=zlib.decompress(row[1+int(optimize)]).decode()
        meter['calls']+=1;meter['time']+=time.perf_counter()-st
        return t,payload
    fast_downward.pddl2sas=cached
    try:yield meter
    finally:
        fast_downward.pddl2sas=before
        for x in cache.values():x.close()
def verify():
    t=time.perf_counter();p=spec();d=frame();records=[]
    e=engine()
    with restore(p)as stats,zipfile.ZipFile(GAME)as z:
        for k,expected in zip(d['fixtures'],d['validation']):
            assert expected['path']==hx(k)
            row=data(z,k)
            now=time.perf_counter();game=Game(e,row);intro=time.perf_counter()-now
            steps=[game.initial];now=time.perf_counter()
            for j in range(12):
                if not game.done:steps.append(exercise(game,j))
            dt=time.perf_counter()-now
            hit=hx(steps)==expected['trace']and game.done==expected['end']
            records.append(dict(path=hx(k),n=len(steps)-1,equal=hit,setup=intro,steps=dt))
            if len(records)%8==0:print('verified',len(records),round(time.perf_counter()-t,2),stats,flush=True)
            assert hit,hx(k)
    assert len(records)==48 and stats['calls']>=96
    print('median',*[statistics.median(z[a]for z in records)for a in ('setup','steps')])
    print(put(PROOF,dict(tasks=sha(TASKS),source=sha(Path(__file__)),checks=records,
              wall=time.perf_counter()-t,job=os.environ['SLURM_JOB_ID'],meter=stats,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
if __name__=='__main__':
    os.umask(0o077);verify()
