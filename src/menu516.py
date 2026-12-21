"""Reuse the exact name of an ALFWorld destination for the same navigation action."""
from restore512 import *
from concurrent.futures import ProcessPoolExecutor
CACHE=ROOT/'results/program/516'
PLAN=ROOT/'notes/516_pre.md'
RECORD=CACHE/'render.json'
NAV='go to [{r.name | receptacleatlocation(r:receptacle, lend:location)}]'
@contextlib.contextmanager
def memo():
    from textworld.envs.pddl.textgen import ContextSensitiveGrammar as C
    original=C.derive
    stats=collections.Counter()
    def derive(self,start,context=None):
        if start==NAV and context is not None:
            key=next((v.name for k,v in context['mapping'].items()if k.name=='lend'),None)
            binding=next((v.name for k,v in context['mapping'].items()if k.name=='r'),None)
            if key is not None:
                info=context['entity_infos']
                reps=tuple((f.arguments[0].name,info[f.arguments[0].name].name)for f in context['facts']
                     if f.name=='receptacleatlocation'and f.arguments[1].name==key)
                if len(reps)==1 and (binding is None or binding==reps[0][0]):
                    if not hasattr(self,'_dest516'):self._dest516={}
                    tag=(key,binding,reps)
                    if tag not in self._dest516:
                        self._dest516[tag]=original(self,start,context)
                        stats['miss']+=1
                    else:stats['hit']+=1
                    return self._dest516[tag]
            stats['fallback']+=1
        return original(self,start,context)if context is not None else original(self,start)
    C.derive=derive
    try:yield stats
    finally:C.derive=original
def files():
    return [Path(__file__),PLAN,PROOF,TASKS,MAN,ROOT/'src/restore512.py']
def fixed():
    return {str(f.relative_to(ROOT)):sha(f)for f in files()}
def ready():
    meta=json.loads(RECORD.read_text())
    assert meta['pins']==fixed() and len(meta['items'])==72 and all(q['ok']for q in meta['items'])
    return verified(),set(v['path']for v in meta['items'])
def tests():
    x=frame()
    keep=[k for k in x['games']if k not in x['fixtures']]
    return [(k,v['trace'],12)for k,v in zip(x['fixtures'],x['validation'])]+[(k,None,50)for k in keep[:24]]
def alternative(game,j):
    obs,commands=game.state
    if j%5==0:prefer=[v for v in commands if v.startswith('go to ')]
    else:prefer=[c for c in commands if not c.startswith(('go to ','examine ','look','inventory','help'))]
    action=min(prefer or commands,key=lambda a:hx(['516',game.mission,j,a]))
    return action,game.step(action)
def play(env,row,size):
    start=time.perf_counter();g=Game(env,row)
    t=time.perf_counter();tr=[g.initial]
    for j in range(size):
        if g.done:break
        tr.append((exercise if size==12 else alternative)(g,j))
    end=time.perf_counter()
    return hx(tr),dict(setup=t-start,n=len(tr)-1,steps=end-t)
def group(args):
    n,meta,tests=args
    e=engine();records=[]
    with restore(meta),zipfile.ZipFile(GAME)as z:
        for k,orig,size in tests:
            row=data(z,k);ref=None
            if not orig:orig,ref=play(e,row,size)
            with memo()as counts:
                trial,time1=play(e,row,size)
            if not records:print(n,size,counts,time1,flush=True)
            assert orig==trial,(n,hx(k))
            records.append(dict(path=k,ok=orig==trial,n=size,trace=orig,reference=ref,fast=time1,stat=counts))
    return records
def main():
    start=time.monotonic();rep=verified()
    game=tests();n=int(os.environ['SLURM_CPUS_PER_TASK'])
    with ProcessPoolExecutor(n)as pool:doc=sum(pool.map(group,[(i,rep,game[i::n])for i in range(n)]),[])
    assert len(doc)==72
    c=sum((collections.Counter(v['stat'])for v in doc),collections.Counter())
    print(c,round(time.monotonic()-start,2))
    assert c['hit']>1000
    for size in (12,50):
        for cond in ['fast','reference']:
            sel=[r[cond]for r in doc if r['n']==size and r[cond]]
            if sel:print(size,cond,len(sel),statistics.median(r['steps']for r in sel),statistics.median(r['setup']for r in sel))
    print(put(RECORD,dict(pins=fixed(),job=os.environ['SLURM_JOB_ID'],items=doc,wall=time.monotonic()-start,stat=c)))
if __name__=='__main__':os.umask(0o077);main()
