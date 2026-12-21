"""Simulate a complete ALFWorld task. The learner gets no room information beyond the observation."""
from native435 import ROOT,HERE,PUB,BOOT,SEED,CAP,Task,sha,ghash,read,write,files,marks,requests,bootstrap,prior
from skill_search import rows
from skill_rooms import DATA,games,Play
from lesson_native import execute
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json,time,os,random,sys,traceback
VAULT=ROOT/'.bench'/'native435'
INDEX=VAULT/'registry.json'
def manifest():
    z=rows();assert len(z)==3485
    scenes=sorted(set(str(row['scene'])for row in z),key=lambda s:ghash('435|scene|'+s))
    assert len(scenes)==108,len(scenes)
    part={s:'boot'if i<18 else 'trial'if i<86 else 'dev'for i,s in enumerate(scenes)}
    pub=dict(boot=[],trial=[],dev=[],files=marks(),cap=CAP,seed=SEED)
    books={};text={}
    for i,v in enumerate(z):
        u=ghash(f'435|{i}')
        scene=str(v['scene'])
        books[u]=dict(scene=scene,episode=v['episode'],index=i)
        text[u]=v['initial'];Task.parse(text[u])
        pub[part[scene]].append(u)
    pub['text']={k:text[k]for k in pub['boot']+pub['trial']+pub['dev']}
    sig=write(PUB,pub)
    write(INDEX,dict(records=books,public=sig,src=sha(ROOT/'src'/'boot435.py'),
        games=sha(DATA/'game.zip'),env=sha(ROOT/'env'/'skills7791188.sha256')))
    print('parts',[(key,len(pub[key]))for key in ('boot','trial','dev')],sig,flush=True)
def index():
    m=read(INDEX)
    assert m['public']==sha(PUB)and m['src']==sha(ROOT/'src'/'boot435.py')
    assert sha(ROOT/'env'/'skills7791188.sha256')==m['env']
    return m['records']
def reset(path,d,initial):
    random.seed(int(ghash(path+'stage227')[:8],16))
    world=Play()
    assert world.load(d)==initial and not world.done
    return world
def play(path,d,initial,arm,z,order=None):
    env=reset(path,d,initial)
    a=execute(env,initial,z,SEED,cap=CAP,order=order)
    assert int(a['commands'])==len(env.log)<=CAP
    return dict(agent=arm,log=env.log,status=a)
def do_boot(args):
    u,path,d,initial=args
    try:return u,play(path,d,initial,'old',OLD)
    except Exception:return u,dict(error=traceback.format_exc())
def inputs(q,ids):
    table=index()
    refs={table[u]['index']:u for u in ids}
    assert len(refs)==len(ids)
    for i,(path,d)in enumerate(games('train')):
        if i in refs:
            u=refs[i]
            assert table[u]['episode']==ghash(path)
            yield u,path,d,q['text'][u]
def run():
    global OLD
    t=time.monotonic()
    manifest()
    q=requests()
    OLD=prior('olmo7');out={};errors=0
    with ProcessPoolExecutor(max_workers=int(os.environ['SLURM_CPUS_PER_TASK']))as ex:
        for u,v in ex.map(do_boot,inputs(q,q['boot'])):
            out[u]=v
            if 'error'in v:
                errors+=1
                if errors<=2:print('error',u,v['error'][-600:],flush=True)
            if len(out)%48==0:print('running',len(out),errors,round(time.monotonic()-t,2),flush=True)
            if errors>=6:raise AssertionError('multiple environment errors')
    assert list(out)==q['boot']and errors==0
    wins={u:v for u,v in out.items()if v['status']['win']}
    attempts=write(VAULT/'boot.json',out)
    public=write(BOOT,dict(public=sha(PUB),files=marks(),wins=wins))
    assert len(bootstrap()[1])==len(wins)
    print('complete',len(out),len(wins),sum(len(v['log'])for v in out.values()),
        Counter(v['status']['result']for v in out.values()),attempts,public,flush=True)
if __name__=='__main__':
    os.umask(0o077);run()

