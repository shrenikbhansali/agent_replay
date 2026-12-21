"""310. Collect state-matched branch outcomes from complete interactions. No hidden reward fields."""
from shop_action import Decision,Browser,plain,MODES,METHODS,ROOT,OUT,ingredients,read,write,sha
from shop_pool import lists
from pathlib import Path
from dataclasses import dataclass
from collections import Counter
from contextlib import contextmanager
import json,subprocess,sys,hashlib,functools
import numpy as np
def codes():
    return ingredients()+[ROOT/'src'/(k+'.py')for k in ('shop_pool','shop_trials')]+[ROOT/'notes'/p for p in ('309_family_pre.md','310_forks_pre.md')]
def split(w,pool,size):
    f=read(lists())
    assert w.split=='train' and set(f['ids'])=={'A','B'}
    assert f['source']==sha(ROOT/'src/shop_pool.py')and f['note']==sha(ROOT/'notes'/'309_family_pre.md')
    assert 0<size<=f['n']and size%4==0
    ids=f['ids'][pool][:size]
    assert len(ids)==len(set(ids))==size and all(u in w.tasks for u in ids)
    return [ids[i:i+size//4]for i in range(0,size,size//4)]
@contextmanager
def simulator():
    """Isolated, training-only verifier. Rpc payload consists only of public actions and terminal rewards."""
    with subprocess.Popen([sys.executable,str(ROOT/'src'/'shop_backend.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
           bufsize=1,encoding='utf-8')as p:
        assert p.stdout.readline().strip()=='ok'
        sent=0
        def verify(records):
            nonlocal sent
            p.stdin.write(json.dumps(records,separators=(',',':'))+'\n')
            z=json.loads(p.stdout.readline())
            assert len(z)==len(records)and all(0.<=x<=1. for x in z)
            sent+=len(z)
            return z
        try:
            yield verify
        finally:
            if p.poll() is None:
                p.stdin.write('null\n')
                n=p.stdout.readline()
                assert int(n)==sent
            assert p.wait(timeout=20)==0

def lex(task):
    def score(ds):
        if ds and ds[0].kind=='search':
            opt=plain('keywords',requests=task.tasks)(ds)
            return [np.array([float(j==i)+.2*x for j,x in enumerate(d.naive)])for d,i in zip(ds,opt)]
        return [d.naive for d in ds]
    return score

def offset(u,kind,size,seed):
    return int(hashlib.sha256(f'310|{seed}|{kind}|{u}'.encode()).hexdigest(),16)%size
def schedule(ds,score):
    if not ds:return []
    values=score(ds)
    assert len(ds)==len(values) and all(d.kind==ds[0].kind for d in ds)
    order=[]
    for d,raw in zip(ds,values):
        assert len(d.ids)==len(raw)and np.isfinite(raw).all()
        order.append(np.argsort(-np.asarray(raw),kind='stable').tolist())
    return order
def propose(w,ids,score,seed):
    """Obtain search choices, then results, then option observations. Feedback-free."""
    ds=[w.query(u)for u in ids]
    requests=[];homes={};menus={u:{}for u in ids}
    for d,order in zip(ds,schedule(ds,score)):
        u=d.uid;menus[u]['search']=(d,order)
        # The alternative search is a uniform draw among distinct rival strings.
        touch=order[:1]
        if len(order)>1:touch.append(order[1+offset(u,'query',len(order)-1,seed)])
        for j,k in enumerate(touch):
            arm='query' if j else 'main'
            name=d.ids[k]
            homes[u,arm]=[name]
            if (page:=w.result(u,name)) is not None:requests.append(((u,arm),page))
    inspect=[]
    for ((u,arm),d),order in zip(requests,schedule([d for k,d in requests],score)):
        mode=homes[u,arm][0]
        keys=[(arm,order[0])]
        if arm=='main':
            menus[u]['open']=(d,order)
            if len(order)>1:keys.append(('second',order[1]))
            if len(order)>2:keys.append(('random',order[2+offset(u,'row',len(order)-2,seed)]))
        for label,j in keys:
            k=d.ids[j]
            homes[u,label]=[mode,k]
            inspect.extend([((u,label),turn)for turn in w.inspect(u,mode,k)])
    choices={u:[]for u in ids};cache={}
    for ((u,label),d),order in zip(inspect,schedule([d for ua,d in inspect],score)):
        if d.key in cache:assert cache[d.key]==order
        cache[d.key]=order
        if label=='main'and len(order)>1:choices[u].append((len(homes[u,label]),d,order))
        homes[u,label].append(d.ids[order[0]])
    for u,c in choices.items():
        if not c:continue
        j,d,order=c[offset(u,'option',len(c),seed)]
        menus[u]['select']=(d,order,j)
        chosen=homes[u,'main'].copy()
        chosen[j]=d.ids[order[1]]
        homes[u,'option']=chosen
    traces={u:{a:w.execute(u,homes[u,a])for a in ('main','query','second','random','option')if(u,a)in homes}for u in ids}
    return traces,menus
def play(traces,verify):
    order=[(u,a)for u,b in traces.items()for a in b]
    z=verify([(u,traces[u][a])for u,a in order])
    assert len(z)==len(order)
    scores={u:{}for u in traces}
    for (u,a),val in zip(order,z):
        scores[u][a]=val
    return scores

@dataclass
class Lesson:
    d:Decision
    yes:int
    rejected:tuple
    high:float
    low:tuple
    def __post_init__(self):
        assert self.yes not in self.rejected and self.rejected and len(self.low)==len(self.rejected)
        assert max(self.low)<self.high and self.high<=1. and min(self.low)>=0.
        assert len(set(self.rejected))==len(self.rejected)
    def pack(self):return (self.d.key,self.yes,self.rejected,self.high,self.low)
def teach(traces,menus,rewards,only=False):
    archive=[]
    for u,r in rewards.items():
        assert list(r)==list(traces[u])
        for mode in MODES:
            if mode not in menus[u]:continue
            d,order,*ptr=menus[u][mode]
            if mode=='search':
                keys={a:d.ids.index(t[0][1])for a,t in traces[u].items()if a in ('main','query')}
            elif mode=='open':
                keys={a:d.ids.index(t[1][1])for a,t in traces[u].items()if a in ('main','second','random')}
            else:
                assert mode=='select'and len(ptr)==1
                keys={a:d.ids.index(t[ptr[0]][2])for a,t in traces[u].items()if a in ('main','option')}
            assert keys['main']==order[0] and len(set(keys.values()))==len(keys)
            winner=max(keys,key=r.__getitem__)
            if only and r[winner]!=1.:continue
            lose=[a for a in keys if r[a]<r[winner]]
            if not lose:continue
            archive.append(Lesson(d,keys[winner],tuple(keys[a]for a in lose),r[winner],tuple(r[a]for a in lose)))
    return archive
def progress(traces,rewards,lessons):
    n=len(traces)
    detail=dict(n=n,calls=sum(map(len,traces.values())),actions=sum(len(t)for b in traces.values()for t in b.values()),
          success=sum(int(r['main']==1.)for r in rewards.values()),
          best=sum(int(max(r.values())==1.)for r in rewards.values()),reward=sum(r['main']for r in rewards.values())/n)
    for k in MODES:
        rows=[b for b in lessons if b.d.kind==k]
        detail[k]=(len(rows),sum(b.high==1. for b in rows),sum(len(b.rejected)for b in rows))
    return detail

if __name__=='__main__':
    import time
    init=time.monotonic()
    w=Browser('train')
    with simulator()as verify:
        for pool in 'AB':
            for i,ids in enumerate(split(w,pool,1200)):
                action,menus=propose(w,ids,lex(w),310)
                rewards=play(action,verify)
                lessons=teach(action,menus,rewards)
                print('acquired',pool,i,progress(action,rewards,lessons),round(time.monotonic()-init,2),flush=True)
