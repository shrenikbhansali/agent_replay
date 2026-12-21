"""319. Fixed, audited exploratory actions. No fitting. Only training examples produce feedback."""
from inspect_cards import Tour,strip_trace,code,OUT,ROOT,read,write,sha
from shop_pool import lists
from shop_queries import FOLDER
from collections import Counter
from pathlib import Path
import sys,time,os
def path(pool,kind):return OUT/f'read319_{pool}_{kind}.json'
def files():return code()+[ROOT/'src'/p for p in ('shop_pool.py','inspect_collect.py','shop_trials.py')]+[ROOT/'notes/319_training_pre.md']
def source(pool):
    q=read(lists());ids=q['ids'][pool]
    assert len(ids)==q['n']==len(set(ids))==3000
    assert q['source']==sha(ROOT/'src/shop_pool.py')and q['note']==sha(ROOT/'notes/309_family_pre.md')
    return ids
def generate(pool):
    from shop_trials import simulator
    w=Tour('train')
    tic=time.monotonic()
    ids=source(pool);cards={}
    for u in ids:
        L=min(len(w.menu(u)),4)
        cards[u]=[w.trace(u,list(range(i+1)),i)for i in range(L)] if L else [w.trace(u,[],None)]
    assert not path(pool,'actions').exists()
    act=write(path(pool,'actions'),cards)
    outcomes={}
    with simulator()as verify:
        for j in range(0,len(ids),64):
            keys=ids[j:j+64];log=[(u,strip_trace(h))for u in keys for h in cards[u]]
            res=iter(verify(log))
            for u in keys:outcomes[u]=[float(next(res))for _ in cards[u]]
            assert next(res,None) is None
    fb=write(path(pool,'rewards'),outcomes)
    hist=Counter(min(4,len(w.menu(u)))for u in ids)
    m=dict(code={p.name:sha(p)for p in files()},vis=w.sigs,stream=sha(lists()),actors=act,rewards=fb,n=len(ids),
        actions=sum(len(o)for t in cards.values()for o in t),attempts=sum(len(v)for v in outcomes.values()),sizes=hist,
        exact=sum(sum(r==1. for r in row)for row in outcomes.values()),possible=sum(max(v)==1. for v in outcomes.values()),
        first=sum(v[0]==1. for v in outcomes.values()),distinct=sum(max(v)>min(v)for v in outcomes.values()),
        job=os.environ['SLURM_JOB_ID'],seconds=time.monotonic()-tic)
    print('collection',pool,write(path(pool,'collected'),m),{k:v for k,v in m.items()if k not in ['code','vis']},flush=True)
def load(w,pool):
    keys=source(pool);m=read(path(pool,'collected'))
    assert m['stream']==sha(lists())and w.sigs==m['vis']and w.split=='train'
    assert all(sha(p)==m['code'][p.name]for p in files())
    assert m['actors']==sha(path(pool,'actions')) and m['rewards']==sha(path(pool,'rewards'))
    a=read(path(pool,'actions'));z=read(path(pool,'rewards'))
    assert list(a)==list(z)==keys
    return a,z,m
def grade(pools):
    from inspect_replay import Engine
    e=Engine()
    try:
        e.start_reward()
        w=Tour('train');goal=e.goals('train')
        for pool in pools:
            tic=time.monotonic();a,z,m=load(w,pool);n=0
            for i,u in enumerate(a):
                assert goal[u]['instruction_text']==w.b.tasks[u]['instruction']
                size=min(4,len(w.menu(u)))
                assert len(z[u])==len(a[u])==max(1,size)
                for j,h in enumerate(a[u]):
                    p,opts,order=e.trace(w,u,h)
                    if size:
                        assert order==[v.k for v in w.menu(u)[:j+1]] and p['asin']==order[-1]
                    else:assert not order and p is None
                    val=e.g.get_reward(p,goal[u],p['price'],opts)if p else 0.
                    assert val==z[u][j]
                    n+=1
                if (i+1)%500==0:print('checked',pool,i+1,n,round(time.monotonic()-tic,2),flush=True)
            assert n==m['attempts']
            print('verified',pool,n,write(path(pool,'checked'),dict(pool=pool,source=sha(path(pool,'collected')),
              replay=sha(ROOT/'src'/'inspect_replay.py'),goals=e.info['split']['train']['private'],actions=n,job=os.environ['SLURM_JOB_ID'])),flush=True)
    finally:e.close()
if __name__=='__main__':
    if sys.argv[1]=='check':grade(sys.argv[2:])
    else:
        for pool in sys.argv[1:]:generate(pool)
