"""Closed evaluator for actual text-game dispatch choices. The learner has separate modules."""
from native435 import ROOT,sha,ghash,write,read,PUB,BOOT,bootstrap,CAP,SEED
from boot435 import index,reset,inputs,VAULT
from observe436 import exposures
from program436 import pool,busy
from lesson_native import Agent,execute,Halt,ti
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import json,time,os,sys,traceback
D=ROOT/'results/program/477';SECRET=VAULT/'dispatch477'
MACROS=('put','clean','cool','heat','two','light')
def sources():
    return {p.name:sha(p)for p in [Path(__file__),PUB,BOOT,ROOT/'notes/477_pre.md']+
        [ROOT/'src'/(n+'.py')for n in ('boot435','native435','observe436','program436','skill_search','lesson_native','skill_rooms')]}
def label(log):
    names=Counter(c.split()[0]for c,r,w in log)
    assert names['take'] in (1,2)
    uses=[s for s in ('clean','cool','heat','use') if names[s]]
    assert len(uses)<=1 and (not uses or names['take']==1)
    if uses:return 'light'if uses[0]=='use'else uses[0]
    return 'two'if names['take']==2 else 'put'
class BoundAgent(Agent):
    def order(self,target):
        # If the wrong macro needs an object where the actual goal supplies a location,
        # terminate exactly at the point where the invalid second argument is consumed.
        if target not in ti:raise Halt('unbound object')
        return super().order(target)
def override(world,initial,k):
    def call(c):return world.step(c),world.done
    actor=BoundAgent(initial,call,DENSITY,SEED,CAP)
    assert k in MACROS
    # Replace every field that controls which macro executes. The unchanged task supplies only the 
    # object, destination, place list and tie-breaking hash.
    actor.times=2 if k=='two'else 1
    actor.lamp=k=='light'
    actor.verb=k if k in ('clean','cool','heat')else None
    z=actor.solve()
    assert world.done==z['win']and len(world.log)==z['commands']<=CAP and z['type']==k
    return z
def digest(x):
    return ghash(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')))
def one(a):
    u,path,d,initial=a
    try:
        res={}
        for k in MACROS:
            world=reset(path,d,initial)
            z=override(world,initial,k)
            res[k]=[int(z['win']),len(world.log),z['result'],digest([world.log,z])]
        y=reset(path,d,initial)
        v=execute(y,initial,DENSITY,SEED,CAP)
        assert digest([y.log,v])==res[v['type']][-1]
        return u,dict(result=res,key=v['type'])
    except Exception:return u,dict(error=traceback.format_exc())
def selected(q,part,id_,n):
    if part=='unit':
        assert id_==0 and n==1
        return sorted(q['trial'],key=lambda u:ghash('477|unit|'+u))[:24]
    assert part=='dev' and 0<=id_<n
    return q['dev'][id_::n]
def run(part,id_,n):
    global DENSITY
    os.umask(0o077)
    q,a=bootstrap()
    assert all(label(v['log'])==v['status']['type']for v in a.values())
    t=time.monotonic()
    DENSITY=busy(pool(exposures(q,a)))
    ids=selected(q,part,id_,n)
    assert len(ids)<=72
    print('dispatch',part,id_,n,len(ids),flush=True)
    out={}
    with ProcessPoolExecutor(max_workers=4) as pool0:
        for u,r in pool0.map(one,inputs(q,ids)):
            if 'error'in r:
                write(SECRET/('failure_'+os.environ['SLURM_JOB_ID']+'.json'),dict(id=u,detail=r))
                raise AssertionError('private dispatch failure')
            out[u]=r
            if len(out)%12==0:print('running',len(out),round(time.monotonic()-t,2),flush=True)
    assert set(ids)==set(out)
    for u in ids:out[u]['group']=ghash('477|group|'+str(index_cached(q)[u]['scene']))
    job=os.environ['SLURM_JOB_ID']
    key=write(SECRET/(job+'.json'),dict(sources=sources(),ids=ids,part=part,i=id_,n=n,choices=out))
    z=dict(job=job,digest=key,part=part,i=id_,n=n,requests=len(ids),runs=7*len(ids),wall=time.monotonic()-t)
    if part=='unit':
        z['procedures']=dict(Counter(v['status']['type']for v in a.values()))
        z['checks']=len(out)
    print('ready',write(D/(job+'.json'),z),z)
def index_cached(q):
    if not hasattr(index_cached,'x'):index_cached.x=index()
    return index_cached.x
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
